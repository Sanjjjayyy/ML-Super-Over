"""Neural-net arm for ML Super Over: embeddings + MLP on solution base features.

Features come from src.features.build() (base only, NO season_form: its count
features do not transfer to the 2026 test season) plus src.encoding target
encodings. Sample weight = innings weight x 1/sqrt(class freq). Five seeds,
early stopping on the validation season's innings-weighted macro-F1, then each
seed is retrained on all seasons for the same number of epochs.

Deterministic: fixed seeds, torch.use_deterministic_algorithms(True),
cudnn.deterministic=True, cudnn.benchmark=False, single-process data order
(no DataLoader workers; batches are sliced from a seeded permutation).

Every probability file is saved together with its row ids (*_ids.npy) so
blends with other models can be aligned safely.
"""
import os
import random

import numpy as np
import pandas as pd

from . import config as C
from .data import class_weights, innings_weights, load, lockbox_ids
from .encoding import add_target_encodings
from .features import CATEGORICAL, build
from .metrics import macro_f1

SEEDS = (1, 2, 3, 4, 5)
HIDDEN = 256
DROPOUT = 0.2
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH = 1024
MAX_EPOCHS = 60
PATIENCE = 5
EMB_COLS = ["batter_id", "bowler_id", "non_striker_id", "venue_id",
            "bowl_style", "field_plan", "prev_ball", "pitch"]


def set_deterministic(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)


def _emb_series(name, X, d):
    if name in d.columns and name not in ("bowl_style", "prev_ball"):
        return d[name].astype(str)
    return X[name].astype(str)


def make_splits(train, test, players, venues, fit_seasons, val_season):
    """Return dict of splits with numeric matrix, embedding codes, y, w, ids.

    fit/val: lockbox matches removed, fit_seasons -> val_season.
    final/test: all train seasons -> test (test.csv row order).
    """
    tr = train[~train.match_id.isin(lockbox_ids())].reset_index(drop=True)
    tr["w"] = innings_weights(tr)
    X = build(tr, players, venues)
    fit_m = tr.season.isin(fit_seasons).values
    val_m = (tr.season == val_season).values
    Xf, Xv = add_target_encodings(X[fit_m], tr[fit_m], X[val_m], tr[val_m])

    train = train.copy()
    train["w"] = innings_weights(train)
    Xtr, Xte = build(train, players, venues), build(test, players, venues)
    Xa, Xt = add_target_encodings(Xtr, train, Xte, test)

    splits = {"fit": (Xf, tr[fit_m]), "val": (Xv, tr[val_m]),
              "final": (Xa, train), "test": (Xt, test)}
    emb_cats = {c: sorted(set().union(*[set(_emb_series(c, s[0], s[1]))
                                         for s in splits.values()]))
                for c in EMB_COLS}
    cat_lists = {c: sorted(set().union(*[set(s[0][c].astype(str))
                                          for s in splits.values()]))
                 for c in CATEGORICAL}
    cols = list(Xf.columns)
    assert all(list(s[0].columns) == cols for s in splits.values())
    assert not any(c.startswith("f_") for c in cols), "season-form feature leaked"
    out = {}
    for name, (Xd, d) in splits.items():
        Xn = Xd.copy()
        for c in CATEGORICAL:
            Xn[c] = pd.Categorical(Xd[c].astype(str),
                                   categories=cat_lists[c]).codes.astype(float)
        emb = np.column_stack([
            pd.Categorical(_emb_series(c, Xd, d), categories=emb_cats[c]).codes + 1
            for c in EMB_COLS]).astype(np.int64)
        out[name] = dict(
            X=Xn.values.astype(np.float64), emb=emb,
            y=d.y.values.astype(np.int64) if "y" in d else np.full(len(d), -1, np.int64),
            w=d.w.values.astype(np.float64) if "w" in d else np.ones(len(d)),
            ids=d.id.values, match=d.match_id.values if "match_id" in d else None)
    out["emb_sizes"] = [len(emb_cats[c]) + 1 for c in EMB_COLS]
    out["num_idx"] = [i for i, c in enumerate(cols) if c not in CATEGORICAL]
    out["cols"] = cols
    return out


def train_nn(fit, pred, seed, emb_sizes, num_idx, epochs=None):
    """Train one seed; early-stop on pred if epochs is None. Returns (probs, best_epoch)."""
    import torch
    import torch.nn as nn
    set_deterministic(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xf_ = fit["X"][:, num_idx]
    Xp_ = pred["X"][:, num_idx]
    mu, sd = np.nanmean(Xf_, 0), np.nanstd(Xf_, 0)
    sd[sd == 0] = 1

    def prep(A):
        M = np.isnan(A).astype(np.float32)
        return np.hstack([np.nan_to_num((A - mu) / sd).astype(np.float32), M])

    Xf_, Xp_ = prep(Xf_), prep(Xp_)
    cw = class_weights(fit["y"])
    sw = (fit["w"] * cw[fit["y"]]).astype(np.float32)
    sw *= len(sw) / sw.sum()
    dims = [min(32, max(4, int(round(s ** 0.5)))) for s in emb_sizes]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.ModuleList(
                [nn.Embedding(s, d, padding_idx=0) for s, d in zip(emb_sizes, dims)])
            inp = Xf_.shape[1] + sum(dims)
            self.body = nn.Sequential(
                nn.Linear(inp, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
                nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
                nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
                nn.Linear(HIDDEN, 7))

        def forward(self, x, e):
            return self.body(torch.cat(
                [x] + [m(e[:, i]) for i, m in enumerate(self.emb)], 1))

    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs or MAX_EPOCHS)
    T = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=dev)  # noqa: E731
    xf, ef, yf, wf = T(Xf_), T(fit["emb"], torch.int64), T(fit["y"], torch.int64), T(sw)
    xp, ep = T(Xp_), T(pred["emb"], torch.int64)

    def predict():
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(xp), 8192):
                out.append(torch.softmax(net(xp[i:i + 8192], ep[i:i + 8192]), 1).cpu().numpy())
        return np.vstack(out)

    max_ep = epochs or MAX_EPOCHS
    best, best_ep, bad, best_state = -1, 0, 0, None
    rng = np.random.default_rng(seed)
    for ep_i in range(1, max_ep + 1):
        net.train()
        idx = rng.permutation(len(xf))
        for i in range(0, len(idx), BATCH):
            b = T(idx[i:i + BATCH], torch.int64)
            loss = (nn.functional.cross_entropy(net(xf[b], ef[b]), yf[b],
                                                reduction="none") * wf[b]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if epochs is None:
            P = predict()
            s = macro_f1(pred["y"], P.argmax(1), pred["w"])[0]
            if s > best:
                best, best_ep, bad = s, ep_i, 0
                best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if best_state:
        net.load_state_dict(best_state)
    return predict(), max(best_ep, 1)


def run_ensemble(splits, seeds=SEEDS):
    """Val ensemble (early-stopped) + final/test ensemble (same epochs per seed)."""
    vals, eps = [], []
    for seed in seeds:
        P, ep = train_nn(splits["fit"], splits["val"], seed,
                         splits["emb_sizes"], splits["num_idx"])
        vals.append(P)
        eps.append(ep)
    tests = []
    for seed, ep in zip(seeds, eps):
        P, _ = train_nn(splits["final"], splits["test"], seed,
                        splits["emb_sizes"], splits["num_idx"], epochs=ep)
        tests.append(P)
    return vals, np.mean(vals, 0), tests, np.mean(tests, 0), eps


def transfer_check(nn_val, val_w, nn_test, tol=0.02):
    """Mean predicted prob per class: innings-weighted val vs test, within tol."""
    vm = (nn_val * val_w[:, None]).sum(0) / val_w.sum()
    tm = nn_test.mean(0)
    rows = [f"{c:8s} val_w {vm[i] * 100:6.2f}%  test {tm[i] * 100:6.2f}%  "
            f"diff {(tm[i] - vm[i]) * 100:+6.2f}pp" for i, c in enumerate(C.LABELS)]
    return vm, tm, rows, bool(np.all(np.abs(tm - vm) <= tol))


def save_probs(out_dir, name, probs, ids):
    assert len(probs) == len(ids), (name, len(probs), len(ids))
    np.save(out_dir / f"{name}.npy", probs)
    np.save(out_dir / f"{name}_ids.npy", np.asarray(ids))


def main():
    train, test, players, venues = load()
    splits = make_splits(train, test, players, venues, C.FIT_SEASONS, C.VAL_SEASON)
    vals, nn_val, tests, nn_test, eps = run_ensemble(splits)
    vm, tm, rows, ok = transfer_check(nn_val, splits["val"]["w"], nn_test)
    print("\n".join(rows))
    print(f"transfer check pass (all within 2pp): {ok}; epochs {eps}")
    C.OUT_DIR.mkdir(exist_ok=True)
    for seed, P in zip(SEEDS, vals):
        save_probs(C.OUT_DIR, f"nn_s{seed}_val", P, splits["val"]["ids"])
    save_probs(C.OUT_DIR, "nn_ens_val", nn_val, splits["val"]["ids"])
    if ok:
        for seed, P in zip(SEEDS, tests):
            save_probs(C.OUT_DIR, f"nn_s{seed}_test", P, splits["test"]["ids"])
        save_probs(C.OUT_DIR, "nn_ens_test", nn_test, splits["test"]["ids"])
    else:
        print("test probs WITHHELD: transfer check failed")
    return nn_val, nn_test, eps, ok


if __name__ == "__main__":
    main()
