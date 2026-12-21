"""Out-of-fold target encoding of player history (per-class outcome rates at the death).

Fit rows get encodings from other folds (grouped by match) so a ball never sees its own label.
Apply rows (validation / test) get encodings fitted on all fit rows. Unseen players get NaN,
so the model falls back to career stats and season form.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .config import LABELS, TE_FOLDS, TE_SMOOTHING


def _keys(d, X):
    return {
        "bat": d.batter_id,
        "bowl": d.bowler_id,
        "bat_x_type": d.batter_id + "|" + X.bowl_type.astype(str),
        "bowl_x_hand": d.bowler_id + "|" + X.bat_hand.astype(str),
        "bowl_x_field": d.bowler_id + "|" + d.field_plan,
    }


def _fit(keys, y, prior, m=TE_SMOOTHING):
    onehot = pd.DataFrame(np.eye(7)[y], index=keys.values)
    sums = onehot.groupby(level=0).sum()
    counts = onehot.sum(1).groupby(level=0).sum()
    rates = (sums.values + m * prior) / (counts.values[:, None] + m)
    return pd.DataFrame(rates, index=sums.index), counts


def _apply(table, counts, keys):
    return table.reindex(keys.values).values, counts.reindex(keys.values).fillna(0).values


def add_target_encodings(X_fit, d_fit, X_apply, d_apply):
    y = d_fit.y.values
    prior = np.bincount(y, minlength=7) / len(y)
    k_fit, k_apply = _keys(d_fit, X_fit), _keys(d_apply, X_apply)
    X_fit, X_apply = X_fit.copy(), X_apply.copy()
    for name in k_fit:
        enc = np.full((len(d_fit), 7), np.nan)
        cnt = np.zeros(len(d_fit))
        for a, b in GroupKFold(TE_FOLDS).split(d_fit, groups=d_fit.match_id):
            table, counts = _fit(k_fit[name].iloc[a], y[a], prior)
            enc[b], cnt[b] = _apply(table, counts, k_fit[name].iloc[b])
        table, counts = _fit(k_fit[name], y, prior)
        enc_apply, cnt_apply = _apply(table, counts, k_apply[name])
        X_fit[f"te_{name}_n"], X_apply[f"te_{name}_n"] = cnt, cnt_apply
        for j, c in enumerate(LABELS):
            X_fit[f"te_{name}_{c}"], X_apply[f"te_{name}_{c}"] = enc[:, j], enc_apply[:, j]
    return X_fit, X_apply
