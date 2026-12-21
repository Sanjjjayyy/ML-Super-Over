"""Weighted macro-F1, per-class decision multipliers and a paired match-bootstrap test."""
import numpy as np


def macro_f1(y, pred, w=None, k=7):
    w = np.ones(len(y)) if w is None else w
    cm = np.zeros((k, k))
    np.add.at(cm, (y, pred), w)
    tp = np.diag(cm)
    precision = tp / np.maximum(cm.sum(0), 1e-9)
    recall = tp / np.maximum(cm.sum(1), 1e-9)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0)
    return f1.mean(), f1


def tune_multipliers(P, y, w, passes=3):
    """Macro-F1 rewards predicting rare classes more often than argmax does. Coordinate search for one
    probability multiplier per class that maximises weighted macro-F1."""
    mult = np.ones(P.shape[1])
    grid = np.exp(np.linspace(np.log(0.2), np.log(8), 41))
    best = macro_f1(y, (P * mult).argmax(1), w)[0]
    for _ in range(passes):
        for c in range(P.shape[1]):
            for g in grid:
                trial = mult.copy()
                trial[c] = g
                score = macro_f1(y, (P * trial).argmax(1), w)[0]
                if score > best:
                    best, mult = score, trial
    return mult, best


def paired_bootstrap(y, pred_a, pred_b, w, match_ids, n=500, seed=0):
    """Resample whole matches; return mean gain of B over A, 95% interval, and share of resamples B wins."""
    codes = np.unique(match_ids, return_inverse=True)[1]
    nm = codes.max() + 1

    def per_match_cm(pred):
        cm = np.zeros((nm, 7, 7))
        np.add.at(cm, (codes, y, pred), w)
        return cm

    def f1(cm):
        tp = np.diagonal(cm, axis1=-2, axis2=-1)
        p = tp / np.maximum(cm.sum(-2), 1e-9)
        r = tp / np.maximum(cm.sum(-1), 1e-9)
        return np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0).mean(-1)

    ca, cb = per_match_cm(pred_a), per_match_cm(pred_b)
    rng = np.random.default_rng(seed)
    diffs = np.array([f1(cb[s].sum(0)) - f1(ca[s].sum(0)) for s in (rng.integers(0, nm, nm) for _ in range(n))])
    return f1(cb.sum(0)) - f1(ca.sum(0)), np.percentile(diffs, [2.5, 97.5]), (diffs > 0).mean()
