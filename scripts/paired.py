"""PLAN.md protocol: paired match-bootstrap test of candidate arm B against baseline arm A.

Each arm = one or more runs (seeds); probabilities are averaged within the arm. Both arms are scored on the SAME
validation balls (lockbox matches always excluded). Per-class multipliers are cross-fitted: tuned on one half of the
matches and applied to the other half (the split-half method), so every ball gets an honest prediction.
Then whole matches are resampled 500 times; for each resample the match-weighted macro-F1 difference B - A is computed.

  python scripts/paired.py --a e0_seed1,e0_seed2,e0_seed3 --b d1_captain_v1p [--fold 2025] [--name label]
Appends a row to paired_tests.csv.
"""
import argparse, csv, json, os, time, numpy as np, pandas as pd

L = ['dot', 'single', 'double', 'four', 'six', 'wicket', 'extra']


def macro_f1_cm(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1); pr = tp / np.maximum(cm.sum(-2), 1e-9); rc = tp / np.maximum(cm.sum(-1), 1e-9)
    f = np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0)
    return f.mean(-1), f


def conf(y, p, w, k=7):
    cm = np.zeros((k, k)); np.add.at(cm, (y, p), w); return cm


def tune(P, y, w, iters=3):
    mult = np.ones(7); grid = np.exp(np.linspace(np.log(0.2), np.log(8), 41))
    best = macro_f1_cm(conf(y, (P * mult).argmax(1), w))[0]
    for _ in range(iters):
        for c in range(7):
            for g in grid:
                m2 = mult.copy(); m2[c] = g; f = macro_f1_cm(conf(y, (P * m2).argmax(1), w))[0]
                if f > best: best, mult = f, m2
    return mult


_TR = {}
WEIGHT = 'innings'   # scoring weight: 1/(balls in match-innings) (test = random innings, then ball); 'match' = legacy


def train(data='data'):
    if WEIGHT not in _TR:
        tr = pd.read_csv(f'{data}/train.csv', usecols=['match_id', 'innings', 'season', 'batter_id', 'bowler_id', 'label'])
        tr['y'] = tr.label.map({c: i for i, c in enumerate(L)})
        g = ['match_id', 'innings'] if WEIGHT == 'innings' else ['match_id']
        tr['w_match'] = 1.0 / tr.groupby(g).match_id.transform('count'); tr['w_match'] *= len(tr) / tr.w_match.sum()
        _TR[WEIGHT] = tr
    return _TR[WEIGHT]


def load_arm(ids, fold, runs='runs'):
    """Average val probs over the arm's runs; returns {train row index: prob row}-aligned arrays."""
    tr = train(); Ps, rows = [], None
    for i in ids:
        P = np.load(f'{runs}/{i}/val_probs.npy'); rp = f'{runs}/{i}/val_rows.npy'
        # runs made before the lockbox existed scored all 2025 rows, in train order
        r = np.load(rp) if os.path.exists(rp) else np.flatnonzero((tr.season == fold).values)
        assert len(r) == len(P), i
        s = pd.DataFrame(P, index=r); Ps.append(s); rows = set(r) if rows is None else rows & set(r)
    rows = np.array(sorted(rows))
    return rows, np.mean([s.loc[rows].values for s in Ps], axis=0)


def rate_match(P, shares, w=None, iters=400):
    """Decision rule 'rate matching': multipliers that make the predicted class shares on P equal `shares` (no labels)."""
    w = np.ones(len(P)) if w is None else w; m = np.ones(P.shape[1])
    for _ in range(iters):
        sh = np.bincount((P * m).argmax(1), weights=w, minlength=P.shape[1]) / w.sum()
        m *= (np.maximum(shares, 1e-6) / np.maximum(sh, 1e-6)) ** 0.25
    return m


def pred_shares(P, mult, w):
    return np.bincount((P * mult).argmax(1), weights=w, minlength=P.shape[1]) / w.sum()


def crossfit_pred(P, y, w, mids, seed=0):
    um = np.unique(mids); half = set(np.random.default_rng(seed).choice(um, len(um) // 2, replace=False))
    h = np.array([m in half for m in mids]); pred = np.zeros(len(y), int)
    for H in (h, ~h):
        mu = tune(P[H], y[H], w[H]); pred[~H] = (P[~H] * mu).argmax(1)
    return pred


def paired_test(a_ids, b_ids, fold=2025, n_boot=500, seed=1):
    tr = train(); lock = set(open('lockbox_matches.txt').read().split())
    ra, Pa = load_arm(a_ids, fold); rb, Pb = load_arm(b_ids, fold)
    rows = np.intersect1d(ra, rb)
    keep = ~tr.match_id.iloc[rows].isin(lock).values; rows = rows[keep]
    Pa = pd.DataFrame(Pa, index=ra).loc[rows].values; Pb = pd.DataFrame(Pb, index=rb).loc[rows].values
    d = tr.iloc[rows]; y, w, mids = d.y.values, d.w_match.values, d.match_id.values
    pa, pb = crossfit_pred(Pa, y, w, mids), crossfit_pred(Pb, y, w, mids)
    fit = tr.season < fold
    cold = (~d.batter_id.isin(set(tr.batter_id[fit])) | ~d.bowler_id.isin(set(tr.bowler_id[fit]))).values
    # per-match confusion matrices -> fast bootstrap over matches
    um, inv = np.unique(mids, return_inverse=True)
    CA = np.zeros((len(um), 7, 7)); CB = np.zeros((len(um), 7, 7))
    np.add.at(CA, (inv, y, pa), w); np.add.at(CB, (inv, y, pb), w)
    fa, fpa = macro_f1_cm(CA.sum(0)); fb, fpb = macro_f1_cm(CB.sum(0))
    rng = np.random.default_rng(seed); diffs = np.empty(n_boot)
    for i in range(n_boot):
        cnt = np.bincount(rng.integers(0, len(um), len(um)), minlength=len(um)).astype(float)
        diffs[i] = macro_f1_cm(np.tensordot(cnt, CB, 1))[0] - macro_f1_cm(np.tensordot(cnt, CA, 1))[0]
    ca = macro_f1_cm(conf(y[cold], pa[cold], w[cold]))[0]; cb = macro_f1_cm(conf(y[cold], pb[cold], w[cold]))[0]
    return dict(fold=fold, n_rows=len(rows), n_matches=len(um), f1_a=fa, f1_b=fb, gain=fb - fa,
                boot_mean=diffs.mean(), ci_lo=np.percentile(diffs, 2.5), ci_hi=np.percentile(diffs, 97.5),
                p_b_wins=(diffs > 0).mean(), cold_a=ca, cold_b=cb, cold_gain=cb - ca,
                per_class_gain=dict(zip(L, np.round(fpb - fpa, 4))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True); ap.add_argument('--b', required=True)
    ap.add_argument('--fold', type=int, default=2025); ap.add_argument('--name', default='')
    A = ap.parse_args()
    r = paired_test(A.a.split(','), A.b.split(','), A.fold)
    print(f"[{A.name or A.b}] fold {r['fold']} ({r['n_matches']} matches): A {r['f1_a']:.4f}  B {r['f1_b']:.4f}  "
          f"gain {r['gain']:+.4f}  95% CI [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  B wins {r['p_b_wins']:.1%}  "
          f"| cold gain {r['cold_gain']:+.4f}")
    print('   per-class gain:', r['per_class_gain'])
    new = not os.path.exists('paired_tests.csv')
    with open('paired_tests.csv', 'a', newline='') as f:
        wr = csv.writer(f)
        if new: wr.writerow(['time', 'name', 'fold', 'arm_a', 'arm_b', 'f1_a', 'f1_b', 'gain', 'ci_lo', 'ci_hi', 'p_b_wins', 'cold_gain'])
        wr.writerow([time.strftime('%Y-%m-%d %H:%M'), A.name, r['fold'], A.a, A.b] +
                    [f"{r[k]:.4f}" for k in ['f1_a', 'f1_b', 'gain', 'ci_lo', 'ci_hi', 'p_b_wins', 'cold_gain']])
