"""Split, frozen-input and engine-level comparison checks for the new study."""

import hashlib

import numpy as np
import pytest

from fabstack import cmapss_fd003_adaptation as study


def test_split_is_complete_disjoint_and_stable():
    training, held_out = study.split_ids()
    assert (len(training), len(held_out)) == (80, 20)
    assert set(training).isdisjoint(held_out)
    assert set(training) | set(held_out) == set(range(1, 101))
    assert (training, held_out) == study.split_ids()


def test_bootstrap_keeps_four_endpoints_per_engine_and_reads_direction():
    actual = np.repeat(np.arange(20, dtype=float), 4)
    transfer = actual + 2
    adapted = actual + 1
    better = study.paired_engine_bootstrap(actual, transfer, adapted)
    assert better["reading"] == "better"
    assert better["point"] == pytest.approx(-1)
    assert better["interval_95"] == pytest.approx([-1, -1])
    worse = study.paired_engine_bootstrap(actual, adapted, transfer)
    assert worse["reading"] == "worse"
    assert worse["point"] == pytest.approx(1)
    with pytest.raises(ValueError, match="80 aligned"):
        study.paired_engine_bootstrap(actual[:-1], transfer[:-1], adapted[:-1])


def test_guard_rejects_protocol_drift_and_existing_first_score(tmp_path, monkeypatch):
    protocol = tmp_path / "protocol.md"
    protocol.write_text("frozen")
    result = tmp_path / "first.json"
    monkeypatch.setattr(study, "PROTOCOL", protocol)
    monkeypatch.setattr(study, "PROTOCOL_SHA256", hashlib.sha256(protocol.read_bytes()).hexdigest())
    monkeypatch.setattr(study, "RESULT", result)
    study.guard()
    protocol.write_text("changed")
    with pytest.raises(RuntimeError, match="protocol changed"):
        study.guard()
    protocol.write_text("frozen")
    result.write_text("already scored")
    with pytest.raises(RuntimeError, match="already exists"):
        study.guard()
