"""Frozen FD003 training-engine adaptation check; no official test scoring."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fabstack import cmapss

PROTOCOL = Path("docs/FD003_ADAPTATION_PROTOCOL.md")
PROTOCOL_SHA256 = "c08ba5f6355204e7bf48a6b0adf98632f65ca8abd94a745774c89c21dcb43349"
RESULT = Path("evidence/cmapss_fd003_adaptation_first.json")
SPLIT_SEED = 41
BOOTSTRAP_DRAWS = 2000
FRACTIONS_PER_ENGINE = 4


def guard() -> None:
    if not PROTOCOL.is_file() or hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() != PROTOCOL_SHA256:
        raise RuntimeError("Frozen FD003 adaptation protocol changed")
    if RESULT.exists():
        raise RuntimeError(f"First scored evidence already exists: {RESULT}")


def split_ids() -> tuple[list[int], list[int]]:
    order = np.random.default_rng(SPLIT_SEED).permutation(np.arange(1, 101))
    training = sorted(order[:80].tolist())
    held_out = sorted(order[80:].tolist())
    if set(training) & set(held_out) or set(training) | set(held_out) != set(range(1, 101)):
        raise ValueError("FD003 engine split is not complete and disjoint")
    return training, held_out


def paired_engine_bootstrap(actual: np.ndarray, transfer: np.ndarray, adapted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    transfer = np.asarray(transfer, dtype=float)
    adapted = np.asarray(adapted, dtype=float)
    if actual.ndim != 1 or len(actual) != 80 or transfer.shape != actual.shape or adapted.shape != actual.shape:
        raise ValueError("Expected 80 aligned endpoint predictions")
    if not all(np.isfinite(array).all() for array in (actual, transfer, adapted)):
        raise ValueError("Non-finite endpoint prediction")

    def delta(indices: np.ndarray) -> float:
        return float(
            np.sqrt(np.mean((adapted[indices] - actual[indices]) ** 2))
            - np.sqrt(np.mean((transfer[indices] - actual[indices]) ** 2))
        )

    rng = np.random.default_rng(SPLIT_SEED)
    draws = np.empty(BOOTSTRAP_DRAWS)
    endpoint_offsets = np.arange(FRACTIONS_PER_ENGINE)
    for draw in range(BOOTSTRAP_DRAWS):
        engines = rng.integers(0, 20, 20)
        indices = (engines[:, None] * FRACTIONS_PER_ENGINE + endpoint_offsets).ravel()
        draws[draw] = delta(indices)
    low, high = np.quantile(draws, [0.025, 0.975])
    reading = "better" if high < 0 else "worse" if low > 0 else "inconclusive"
    return {
        "statistic": "adapted minus transfer RMSE in cycles",
        "point": delta(np.arange(80)),
        "interval_95": [float(low), float(high)],
        "reading": reading,
        "method": "2000 paired bootstrap resamples of 20 engines, four endpoints kept together; seed 41",
    }


def slice_scores(actual: np.ndarray, predicted: np.ndarray) -> dict:
    bands = {
        "rul_0_to_30": actual <= 30,
        "rul_31_to_80": (actual > 30) & (actual <= 80),
        "rul_above_80": actual > 80,
        "life_90_percent_endpoint": np.arange(len(actual)) % FRACTIONS_PER_ENGINE == 3,
    }
    return {name: cmapss.score(actual[mask], predicted[mask]) for name, mask in bands.items() if mask.any()}


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def run() -> dict:
    guard()
    import sklearn
    import xgboost

    fd001_train, fd001_official_test, fd001_labels = cmapss.load_subset("FD001")
    fd003_train, fd003_official_test, fd003_labels = cmapss.load_subset("FD003")
    del fd001_official_test, fd001_labels, fd003_official_test, fd003_labels
    training_ids, held_out_ids = split_ids()
    train_mask = fd003_train["unit"].isin(training_ids).to_numpy()
    if set(fd003_train.loc[train_mask, "unit"]) != set(training_ids):
        raise ValueError("FD003 adaptation training IDs do not match split")
    endpoints = cmapss.validation_indices(fd003_train, held_out_ids)
    if len(endpoints) != 80 or set(fd003_train.loc[endpoints, "unit"]) != set(held_out_ids):
        raise ValueError("FD003 held-out endpoint alignment failed")
    if set(fd003_train.loc[endpoints, "unit"]) & set(fd003_train.loc[train_mask, "unit"]):
        raise ValueError("Held-out engine entered adaptation training")

    fd001_features = cmapss.causal_features(fd001_train)
    fd003_features = cmapss.causal_features(fd003_train)
    fd001_target = np.minimum(cmapss.targets(fd001_train), cmapss.RUL_CAP)
    fd003_raw_target = cmapss.targets(fd003_train)
    fd003_target = np.minimum(fd003_raw_target, cmapss.RUL_CAP)
    actual = fd003_raw_target[endpoints]

    transfer = cmapss.candidates()["xgboost"].fit(fd001_features, fd001_target)
    adapted = cmapss.candidates()["xgboost"].fit(
        fd003_features.loc[train_mask], fd003_target[train_mask]
    )
    transfer_pred = cmapss.bounded_prediction(transfer, fd003_features.iloc[endpoints])
    adapted_pred = cmapss.bounded_prediction(adapted, fd003_features.iloc[endpoints])
    transfer_scores = cmapss.score(actual, transfer_pred)
    adapted_scores = cmapss.score(actual, adapted_pred)
    comparison = paired_engine_bootstrap(actual, transfer_pred, adapted_pred)
    return {
        "run_date_utc": datetime.now(UTC).isoformat(),
        "protocol": str(PROTOCOL),
        "protocol_commit": git("log", "-1", "--format=%H", "--", str(PROTOCOL)),
        "protocol_sha256": PROTOCOL_SHA256,
        "code_commit_at_run": git("rev-parse", "HEAD"),
        "uncommitted_tracked_changes_at_run": bool(git("status", "--short", "--untracked-files=no")),
        "source": "NASA PCoE C-MAPSS simulated turbofans; FD001/FD003 training trajectories",
        "archive_sha256": cmapss.SHA256,
        "versions": {
            "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__,
        },
        "split_seed": SPLIT_SEED,
        "training_engine_ids": training_ids,
        "held_out_engine_ids": held_out_ids,
        "fd001_training_rows": len(fd001_train),
        "fd003_adaptation_training_rows": int(train_mask.sum()),
        "fd003_held_out_engines": len(held_out_ids),
        "held_out_endpoints": len(endpoints),
        "training_target_cap": cmapss.RUL_CAP,
        "prediction_bounds": [0, cmapss.RUL_CAP],
        "transfer_fd001_trained": {**transfer_scores, "slices": slice_scores(actual, transfer_pred)},
        "adapted_fd003_trained": {**adapted_scores, "slices": slice_scores(actual, adapted_pred)},
        "paired_comparison": comparison,
        "scope": "exploratory same-simulator internal FD003 train-engine holdout; no official test rescored, no physical fleet or fab validation",
    }


def main() -> None:
    result = run()
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "transfer_rmse": result["transfer_fd001_trained"]["rmse"],
        "adapted_rmse": result["adapted_fd003_trained"]["rmse"],
        "comparison": result["paired_comparison"],
    }, indent=2))


if __name__ == "__main__":
    main()
