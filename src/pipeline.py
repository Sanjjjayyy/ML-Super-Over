"""End-to-end pipeline.

validate(): train on 2022-24, score 2025 (lockbox matches removed), tune the decision multipliers,
            record the best iteration. Saves outputs/validation.json and validation probabilities.
predict():  retrain on all of 2022-25 with the validated settings, average seeds, apply multipliers,
            write outputs/submission.csv and run format checks.
blend():    final model "blend2": NN ensemble (src/nn.py, 5 seeds) blended 0.5/0.5 with LightGBM, 3-dp multipliers
            tuned on the blended validation probs; overwrites outputs/submission.csv if the transfer check and the
            paired bootstrap (wins >= 95%) pass.

Run from the repo root:  python -m src.pipeline
"""
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as C
from .data import class_weights, innings_weights, load, lockbox_ids
from .encoding import add_target_encodings
from .features import build, set_categories
from .metrics import macro_f1, paired_bootstrap, tune_multipliers
from .nn import make_splits, run_ensemble, save_probs, transfer_check

BLEND_LGB_WEIGHT = 0.5  # fixed 0.5/0.5; do not tune on validation (overfits)


def _train(X, y, w, rounds, seed, valid=None):
    params = dict(C.LGB_PARAMS, seed=seed)
    callbacks = [lgb.early_stopping(C.EARLY_STOPPING, verbose=False)] if valid else []
    return lgb.train(params, lgb.Dataset(X, y, weight=w), rounds,
                     valid_sets=[lgb.Dataset(valid[0], valid[1], weight=valid[2])] if valid else None, callbacks=callbacks)


def validate():
    t0 = time.time()
    train, _, players, venues = load()
    train = train[~train.match_id.isin(lockbox_ids())].reset_index(drop=True)
    train["w"] = innings_weights(train)
    X = build(train, players, venues)
    fit = train.season.isin(C.FIT_SEASONS).values
    val = (train.season == C.VAL_SEASON).values
    Xf, Xv = add_target_encodings(X[fit], train[fit], X[val], train[val])
    Xf, Xv = set_categories([Xf, Xv], [X])
    cw = class_weights(train.y[fit].values)
    yf, yv = train.y[fit].values, train.y[val].values
    wf, wv = cw[yf] * train.w[fit].values, cw[yv] * train.w[val].values
    model = _train(Xf, yf, wf, C.MAX_ROUNDS, C.SEEDS[0], valid=(Xv, yv, wv))
    Pv = model.predict(Xv, num_iteration=model.best_iteration)
    mult, _ = tune_multipliers(Pv, yv, train.w[val].values)
    mult = np.round(mult, 3)  # 3dp everywhere: identical to notebook blend protocol
    score = macro_f1(yv, (Pv * mult).argmax(1), train.w[val].values)[0]
    result = dict(best_iteration=int(model.best_iteration), multipliers=mult.round(4).tolist(),
                  val_macro_f1_tuned=round(float(score), 4),
                  val_macro_f1_argmax=round(float(macro_f1(yv, Pv.argmax(1), train.w[val].values)[0]), 4),
                  per_class_f1=dict(zip(C.LABELS, np.round(macro_f1(yv, (Pv * mult).argmax(1), train.w[val].values)[1], 4).tolist())))
    C.OUT_DIR.mkdir(exist_ok=True)
    np.save(C.OUT_DIR / "validation_probs.npy", Pv)
    (C.OUT_DIR / "validation.json").write_text(json.dumps(result, indent=2))
    print(f"validation done in {time.time() - t0:.0f}s:", json.dumps(result))
    return result


def predict(result=None):
    t0 = time.time()
    result = result or json.loads((C.OUT_DIR / "validation.json").read_text())
    train, test, players, venues = load()
    train["w"] = innings_weights(train)
    Xtr, Xte = build(train, players, venues), build(test, players, venues)
    Xa, Xt = add_target_encodings(Xtr, train, Xte, test)
    Xa, Xt = set_categories([Xa, Xt], [Xtr, Xte])
    y = train.y.values
    w = class_weights(y)[y] * train.w.values
    rounds = int(round(result["best_iteration"] * C.ITER_MULTIPLIER))
    P = np.mean([_train(Xa, y, w, rounds, s).predict(Xt) for s in C.SEEDS], axis=0)
    pred = (P * np.array(result["multipliers"])).argmax(1)
    sub = pd.DataFrame({"id": test.id, "label": [C.LABELS[i] for i in pred]})
    # format checks
    assert len(sub) == len(test) == 30000, "row count"
    assert (sub.id.values == test.id.values).all(), "id order"
    assert sub.label.isin(C.LABELS).all() and sub.label.notna().all(), "labels"
    np.save(C.OUT_DIR / "test_probs.npy", P)
    sub.to_csv(C.OUT_DIR / "submission.csv", index=False)
    mix = (sub.label.value_counts(normalize=True).reindex(C.LABELS) * 100).round(1).to_dict()
    print(f"submission written in {time.time() - t0:.0f}s ({rounds} rounds x {len(C.SEEDS)} seeds); predicted mix %: {mix}")
    return sub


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
    mult, _ = tune_multipliers(blend_val, yv, wv)
    mult = np.round(mult, 3)  # 3dp everywhere: identical to notebook blend protocol
    score = macro_f1(yv, (blend_val * mult).argmax(1), wv)[0]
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


if __name__ == "__main__":
    result = validate()
    predict(result)
    blend(result)
