# ML Super Over: solution

> **FINAL SUBMISSION = `outputs/final_submission.csv`** (file 9, public 0.4387): d3_eb LightGBM with the **eb2 cold-start prior** (player priors learned from `players.csv` career stats, so debutants are no longer treated as average players), 3 seeds, blended 0.5/0.5 with the NN2 ensemble, per-class multipliers (3 dp, `outputs/final_submission.json`).
>
> **Reproduce file 9:** put the competition CSVs in `data/`, then
> `python scripts/make_file9.py --flags "--eb2" --out outputs/final_submission.csv --runs-dir runs_repro`
> It trains the 3 LightGBM seeds (`scripts/run_exp_fx.py --final --eb --eb2 --cap-mirror`, deterministic) and blends them with the saved NN2 test/val probabilities in `kaggle/nn2_ens_*.npy`. Those NN2 probabilities are produced by `notebooks/kaggle/repro_final_d3eb_nn2.ipynb` (Kaggle T4, pinned versions in `requirements.txt`).
> **Also included: file 12** (`outputs/file12_nnunk_trans.csv`, public 0.4381): file 9 plus a fixed NN for unseen players (trained UNK embedding + entity dropout + debut flags) and density-matched transductive bowler/batter rates from the test rows' `this_over` tokens. Validation vs file 9: +0.0010 (2025) / +0.0055 (2024). Reproduced exactly (0 / 30,000 mismatches, run twice) by `notebooks/kaggle/repro_file12_nnunk_trans.ipynb` on a Kaggle T4.
> Previous best (file 7, public 0.4382) is kept as `outputs/file7_d3eb_nn2.csv`.

| Model | 2025 val | 2024 val | public |
|---|---|---|---|
| v1 LightGBM | ~0.408 | | 0.4254 |
| baseline, innings weights | 0.4190 | | 0.4305 |
| blend2 (LGB + NN2) | 0.4259 | 0.4192 | 0.4323 |
| file 7: d3_eb + NN2 | 0.4305 | 0.4255 | 0.4382 |
| **file 9: d3_eb + eb2 prior + NN2** | **+0.0039 vs file 7** | **+0.0049** | **0.4387** |
| file 12: file 9 + UNK NN + thinned transductive | +0.0010 vs file 9 | +0.0055 | 0.4381 |

---|---|---|
| v1 LightGBM | ~0.408 | | 0.4254 |
| baseline, innings weights | 0.4190 | | 0.4305 |
| blend2 (LGB + NN2) | 0.4259 | 0.4192 | 0.4323 |
| **final: d3_eb + NN2** | **0.4305** | **0.4255** | **0.4382** |

`extras/` holds the fixed d3_eb experiment code and patches used by the final notebook (see `README_FIXED.md`, `README_NN.md`).

---


Predicts the outcome of every death-over ball (overs 16-20) in simulated T20 matches: `dot`, `single`, `double`, `four`, `six`, `wicket`, `extra`. Scored by macro-F1.

## Reproduce
```bash
pip install -r requirements.txt
# put train.csv, test.csv, players.csv, venues.csv in data/
python -m src.pipeline          # validation (~1 min), then final model (~3 min) -> outputs/submission.csv
```
Or open `notebooks/02_reproduce_submission.ipynb` and run all cells. All seeds are fixed and LightGBM runs in deterministic mode, so the output file is identical on every run.

## Approach
1. **Match the test sampling.** The test set takes one random innings per match, then one random ball (the situation mix matches exactly; see `notebooks/01_data_analysis.ipynb`). Every training and validation ball is weighted by 1 / (balls in its match-innings).
2. **Validate like the test.** Train on 2022-24 and score 2025, which, like 2026, contains players never seen before. A fixed 25% of 2025 matches (`src/lockbox_matches.txt`) is never used for tuning.
3. **Features** (`src/features.py`):
   - match situation: required and current rate, wickets in hand, balls left, the striker's innings so far;
   - the over so far (`this_over`, `prev_ball`);
   - venue (boundary size, altitude, dew) and player profiles (role, hand, bowling style, age, experience, career stats).
   - Tried and not used: current-season form from running scores (`season_form`). Its apparent gain came from player-count features that do not transfer to the test season (which has ~25x more matches), and without them it did not improve validation.
4. **Player history** (`src/encoding.py`): out-of-fold per-class outcome rates at the death for batter, bowler, batter x pace/spin, bowler x batting hand and bowler x field plan. Unseen players get missing values, so the model falls back to career stats.
5. **Model**: LightGBM multiclass, class weights 1/sqrt(frequency) times the innings weights, early stopping on 2025; the final model is retrained on 2022-25 with 1.1x the best iteration count, averaged over 3 seeds.
6. **Decision rule**: macro-F1 rewards calling rare classes more often than argmax does, so one probability multiplier per class is tuned on 2025 validation (`src/metrics.py`).

## Layout
```
src/config.py      paths, labels, parameters, seeds
src/data.py        loading, innings weights, class weights
src/features.py    situation, over, venue, player and season-form features
src/encoding.py    out-of-fold target encoding of player history
src/metrics.py     weighted macro-F1, multiplier tuning, paired match bootstrap
src/pipeline.py    validate() and predict()
notebooks/01_data_analysis.ipynb        key findings, including the test sampling
notebooks/02_reproduce_submission.ipynb runs the pipeline end to end
```

## Results (2025 validation, lockbox excluded, innings-weighted macro-F1)
Only the provided competition data is used.
