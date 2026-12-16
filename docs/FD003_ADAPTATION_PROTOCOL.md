# FD003 internal adaptation check — frozen before scoring

Chosen on 16 December 2026 by the project author after seeing the earlier FD001-trained model's official FD003, FD004 and FD002 outcomes. The official test labels for those subsets have already been used; they do not enter this check. The question is narrower: on previously unfitted **FD003 training engines**, how does a fixed XGBoost model fitted to FD003 compare with the same fixed model fitted to FD001? This is exploratory within one simulator. It cannot isolate a fault mode, prove real-world adaptation, or restore an untouched official test.

This file is committed alone before the checker, any fit or any scored output. After scoring, preserve it byte-for-byte; disclose a deviation next to the result.

## Data and split

- Use only the pinned NASA archive verified by `fabstack.cmapss.ensure_archive` (SHA-256 `c9c5dec12a945a82e8bb4446589d7fb3cc057b5e5d81fa1a12e25ee9912ad3b2`). Load the checked FD001 and FD003 tables. Discard both official test tables and their RUL labels unread by the model and scorer; `load_subset` may parse them for shape and alignment validation only. Do not read FD002 or FD004.
- From FD003's 100 run-to-failure training engine IDs, use `np.random.default_rng(41).permutation(np.arange(1, 101))`: the first 80 IDs sorted are adaptation training, the remaining 20 IDs sorted are the held-out evaluation engines. No cycle from a held-out engine may fit the adapted model or any preprocessing. FD001 transfer training uses all 100 FD001 training engines.
- Training targets are remaining cycles to each engine's final observed cycle, capped at 125. Both models receive the existing 109 `causal_features` columns (current and past cycles of the same engine), the unchanged `cmapss.candidates()["xgboost"]` settings (240 trees, depth 3, learning rate 0.05, subsample/column sample 0.8, seed 7), and predictions clipped to [0, 125]. No hyperparameter search or threshold selection is allowed.
- On each held-out FD003 engine, score four pseudo-truncated endpoints at 50%, 65%, 80% and 90% of its complete life using `cmapss.validation_indices`. This gives 80 endpoint predictions from 20 distinct engines. Truth is the uncapped number of later cycles in that same training trajectory. These are authored censoring points, not official test endpoints or physical failure-onset labels.

## Measurements and reading rule

- Save the archive hash, frozen protocol hash/commit, code commit, package versions, exact split IDs, row and endpoint counts, both aggregate model scores (`cmapss.score`: RMSE, MAE, mean predicted-minus-actual bias, NASA asymmetric score total and mean), and 0–30, 31–80 and above-80 true-RUL slice scores. Also report the 90%-life endpoint slice. Do not publish raw cycle rows or per-engine predictions.
- Compare **adapted minus transfer RMSE** using 2,000 paired bootstrap resamples of the 20 held-out **engines**, generator seed 41. Each sampled engine contributes all four endpoints together to both models. The point estimate uses all 80 endpoints. The 95% percentile interval is the 2.5th and 97.5th quantiles. Call the adapted model `better` only if the interval's upper bound is below zero, `worse` only if its lower bound is above zero, otherwise `inconclusive`. The slice scores are descriptive; no slice is a separate pass criterion.
- Report a failed/invalid execution if the archive hash, table checks, frozen protocol hash, split disjointness, endpoint count/alignment, finite predictions, or evidence write fails. Never rerun after seeing the first scored result to select a new split or model. A reproduction must be labelled as such.

## Scope

The split, model and question were chosen after prior FD003 official-test errors were known. The holdout comes from the same simulated source as its adaptation training, and four endpoints on one engine are correlated. The two models also have different source subsets and engine counts, so an observed difference cannot identify a physical fault mode or a unique causal reason. No fab, aircraft fleet, maintenance action, onset detector or prospective decision is evaluated. Run without Docker using the project's existing Python environment and the workspace CPU lock.
