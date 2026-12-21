# Usage-pool captain fix (Bugs 1/6/7) — diff summary

Deliverables in `kaggle\for_solution\`:
- `run_exp_fixed.py` — fixed copy of `scripts/run_exp.py` (original untouched;
  run it next to the existing `scripts/eb.py`, which is unchanged).
- `run_exp_fixed.diff` — unified diff vs the original (line endings normalised).
- `multiplier_3dp.patch` — **flagged, not applied**: rounds decision multipliers
  to 3 dp in `solution/src/pipeline.py` validate() and in the blend snippet, so
  solution/notebook/final CSV all apply identical 3-dp multipliers (the notebook
  reproduction of `uploads_10am/6_blend_lgb_nn2.csv` required exactly this).
  `solution\` was NOT edited by Muse; apply manually if adopted.
- `README_FIXED.md` — this file.

## The fix (usage pool, exact spec)

Captain/usage features (`cap_bat_*`, `cap_bowl_*`), per role:
- Player **with** fit-season history (as batter for `cap_bat_*`, as bowler for
  `cap_bowl_*`): captain means from **fit-season rows only**.
- Player **without** fit-season history: captain means from **only the
  one-ball-per-match rows of the new season** — validation season (one random
  innings, then one random ball per match, pool seed 1) for validation;
  `test.csv` (already one ball per match) for the final model.
- No mixing and no pool weights: the old Bug-1 proportion mismatch
  (~0.6% test-like rows in the validation pool vs ~10.5% in the final pool)
  cannot occur, because known players never see new-season rows and cold
  players see only new-season one-per-match rows in both contexts.
- **Bug 6**: lockbox matches are excluded from the validation pool sample
  (pool = 862 one-per-match rows from 2025-minus-lockbox, not 1,150).
- **Bug 7**: mock test uses seed 2, one ball per non-lockbox 2025 match,
  row-disjoint from the pool sample (seed 1); overlapping matches are
  resampled from their remaining balls. Mock n = 862, overlap = 0 (asserted).
- Lockbox probabilities are no longer predicted/saved by default;
  `--lockbox-predict` must be passed explicitly (final confirmation only).
- Feature-cache key changed (`usage1_seed1`) so stale captain features from
  the old pool can never be reused.
- Submission labels use multipliers rounded to 3 dp; val/test/mock/lockbox
  probability files are saved with matching `*_ids.npy`.
- `eb.py` unchanged (its fit+apply player profiles now simply consume the
  fixed captain features). Model params, target encodings, innings weights,
  class weights and early stopping are unchanged from `d3_eb`
  (`--cap-mirror --eb`).

## Known residual (honest note)

Cold-player captain coverage still differs by sample size: a cold test player
always appears in the test pool (own row at minimum, usually many matches),
while a cold validation player appears in the 862-row pool sample only if
sampled (cap_bat NaN rate on 2025-minus-lockbox val rows: 3.4% fixed vs
1.8% old pool incl. lockbox sample; test NaN 0% both). Source composition is
matched; cold-player pool depth is not, and cannot be without more
validation-season matches. The test-vs-mock mix gate is the check on whether
this still matters.
