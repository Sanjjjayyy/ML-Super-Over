# NN arm for solution/ — integration

Files here (copy manually; nothing in `solution/` was edited by Muse):
- `nn.py` → copy to `solution/src/nn.py`
- `pipeline_blend_patch.py` → copy its `blend()` function into `solution/src/pipeline.py`
  (imports it needs are listed at the top of that file), then change the
  `__main__` block to:

```python
if __name__ == "__main__":
    result = validate()
    predict(result)
    blend(result)
```

## What it does
- Features: `src.features.build()` (base only — **no `season_form`**: its count
  features are 3–8× larger on the 2026 test season and do not transfer) plus
  `src.encoding.add_target_encodings`. Embeddings for batter/bowler/non-striker/
  venue/bowl_style/field_plan/prev_ball/pitch; numerics standardised with
  missing-value flags; 3×256 MLP, dropout 0.2.
- Sample weight = innings weight × 1/√class-freq. 5 seeds (1–5), early stopping
  (patience 5, max 60 epochs) on validation innings-weighted macro-F1; final
  model retrains each seed on 2022–25 for its best epoch count.
- Blend is fixed **0.5 LightGBM + 0.5 NN** (weight not tuned on validation).
  Multipliers are tuned on the blended validation probs. The blend submission
  is written only if (a) transfer check passes — mean predicted probability
  per class on test within 2pp of innings-weighted validation — and
  (b) paired match-bootstrap wins vs LightGBM ≥ 95%. Otherwise the LightGBM
  submission is left untouched.
- Every probability file is saved with a companion `*_ids.npy` (row ids in the
  same order) so blends with other models can be aligned safely.

## Reproducibility
- NN: fixed seeds, `torch.use_deterministic_algorithms(True)`,
  `cudnn.deterministic=True`, `cudnn.benchmark=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
  no DataLoader workers (seeded permutation, batch 1024).
- LightGBM: `config.LGB_PARAMS` already pins `num_threads=2, deterministic=True,
  force_col_wise=True`. Keep those; thread count changes histogram summation
  order and can move best_iteration/score.
- Pin library versions (kernel-verified, see `kaggle/repro.txt`):
  lightgbm==4.6.0, numpy==2.1.3, pandas==2.3.3, scikit-learn==1.6.1, torch==2.11.0 (kernel, Tesla T4, python 3.13.16).
- If the PC score differs from the kernel, compare
  `pip show lightgbm numpy pandas scikit-learn torch` on the PC against the
  pinned versions above — that is the remaining suspect once threads are pinned.

## Results (Kaggle, private)
- 2025 fold (job4): LGB 0.4205, NN ens 0.4237, blend 0.4259 (+0.0054, wins 100%), transfer PASS.
- 2024 fold (job5): LGB 0.4127, NN ens 0.4184, blend 0.4192 (+0.0065, CI [+0.0044,+0.0087], wins 100%). Both folds pass.
- Determinism (job5): NN run twice, test raw + blend label agreement 100.0000%, max|dP|=0.
- LGB repro (job5): num_threads 2, 4 and repeat all give 0.4205@107, identical probs — thread count is NOT the cause of PC 0.4190@100; library version (or an older config) is. Pin versions above.
