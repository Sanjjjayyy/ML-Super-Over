"""Blend step for src/pipeline.py — copy blend() into pipeline.py (see README_NN.md).

Do not import this file from pipeline.py; it is a patch snippet so the exact
diff is reviewable. It assumes pipeline.py already imports json, numpy as np,
pandas as pd, config as C, load/lockbox_ids, tune_multipliers, macro_f1, and
that src/nn.py (for_solution/nn.py) has been copied to src/nn.py.
"""
import json

import numpy as np
import pandas as pd

from . import config as C
from .data import innings_weights, load, lockbox_ids
from .metrics import macro_f1, paired_bootstrap, tune_multipliers
from .nn import make_splits, run_ensemble, save_probs, transfer_check

BLEND_LGB_WEIGHT = 0.5  # fixed 0.5/0.5; do not tune on validation (overfits)


def blend(result=None):
    """Train NN ensemble, blend 0.5/0.5 with LightGBM, write submission.

    Requires outputs/validation_probs.npy + validation.json from validate()
    and outputs/test_probs.npy from predict(). Saves nn/blend probs with
    *_ids.npy, checks transfer (test mean prob within 2pp of weighted val
    per class) and the paired bootstrap vs LightGBM (keep only wins >= 95%).
    If either check fails, the LightGBM submission is left untouched.
    """
    result = result or json.loads((C.OUT_DIR / "validation.json").read_text())
    train, test, players, venues = load()
    splits = make_splits(train, test, players, venues, C.FIT_SEASONS, C.VAL_SEASON)
    vals, nn_val, tests, nn_test, eps = run_ensemble(splits)

    lgb_val = np.load(C.OUT_DIR / "validation_probs.npy")
    lgb_test = np.load(C.OUT_DIR / "test_probs.npy")
    assert len(lgb_val) == len(nn_val) and len(lgb_test) == len(nn_test) == len(test)

    for seed, P in zip((1, 2, 3, 4, 5), vals):
        save_probs(C.OUT_DIR, f"nn_s{seed}_val", P, splits["val"]["ids"])
    save_probs(C.OUT_DIR, "nn_ens_val", nn_val, splits["val"]["ids"])

    vm, tm, rows, transfer_ok = transfer_check(nn_val, splits["val"]["w"], nn_test)
    print("\n".join(rows))
    print(f"transfer check pass: {transfer_ok}; nn epochs {eps}")

    yv, wv = splits["val"]["y"], splits["val"]["w"]
    blend_val = BLEND_LGB_WEIGHT * lgb_val + (1 - BLEND_LGB_WEIGHT) * nn_val
    mult, score = tune_multipliers(blend_val, yv, wv)
    lgb_mult = np.array(result["multipliers"])
    gain, ci, wins = paired_bootstrap(
        yv, (lgb_val * lgb_mult).argmax(1), (blend_val * mult).argmax(1),
        wv, splits["val"]["match"], n=500, seed=0)
    print(f"blend val tuned {score:.4f}; gain vs lgb {gain:+.4f} "
          f"CI [{ci[0]:+.4f}, {ci[1]:+.4f}] wins {wins:.0%}")
    save_probs(C.OUT_DIR, "blend_val", blend_val / blend_val.sum(1, keepdims=True),
               splits["val"]["ids"])

    if not (transfer_ok and wins >= 0.95):
        print("blend NOT kept (transfer or wins<95%); LightGBM submission untouched")
        return None

    for seed, P in zip((1, 2, 3, 4, 5), tests):
        save_probs(C.OUT_DIR, f"nn_s{seed}_test", P, splits["test"]["ids"])
    save_probs(C.OUT_DIR, "nn_ens_test", nn_test, splits["test"]["ids"])
    blend_test = BLEND_LGB_WEIGHT * lgb_test + (1 - BLEND_LGB_WEIGHT) * nn_test
    blend_test = blend_test / blend_test.sum(1, keepdims=True)
    save_probs(C.OUT_DIR, "blend_test", blend_test, splits["test"]["ids"])

    pred = (blend_test * mult).argmax(1)
    sub = pd.DataFrame({"id": test.id, "label": [C.LABELS[i] for i in pred]})
    assert len(sub) == len(test) == 30000 and (sub.id.values == test.id.values).all()
    assert sub.label.isin(C.LABELS).all() and sub.label.notna().all()
    sub.to_csv(C.OUT_DIR / "submission.csv", index=False)
    mix = (sub.label.value_counts(normalize=True).reindex(C.LABELS) * 100).round(1).to_dict()
    print(f"blend submission written; predicted mix %: {mix}")
    return sub
