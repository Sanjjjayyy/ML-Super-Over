"""PLAN_DEEP.md D3: empirical-Bayes shrinkage toward a predicted, player-specific prior.

Current encodings shrink every batter/bowler toward the league average, and unseen players get NaN.
Here a small ridge model maps a player's label-free profile (career stats, role, hand/style, age, experience and,
when present, D1 captain's-view features) to his death-over outcome rates. Its prediction is the prior:
    enc = (class counts + m * prior_player) / (n + m)      unseen players -> prior_player (no NaN)
The prior model is fitted only on players' fit-row rates (weight = balls), out-of-fold by match for fit rows,
so no row's own label reaches its own encoding. Replaces te_bat_* and te_bowl_* class columns.
"""
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

L = ['dot', 'single', 'double', 'four', 'six', 'wicket', 'extra']
SPEC = {'bat': ('batter_id', ['bat_csr', 'bat_cavg', 'bat_age', 'bat_exp'], ['bat_role', 'bat_hand'], 'cap_bat_'),
        'bowl': ('bowler_id', ['bowl_cecon', 'bowl_cbsr', 'bowl_age', 'bowl_exp'], ['bowl_role', 'bowl_style'], 'cap_bowl_')}
MIN_BALLS = 30   # players with fewer fit balls do not train the prior model


def profiles(Xs, ds, who):
    """One label-free feature row per player, from every row the player appears in (fit + apply)."""
    idc, num, cat, cp = SPEC[who]
    X = pd.concat([X.assign(_id=d[idc].values) for X, d in zip(Xs, ds)])
    num = num + [c for c in X.columns if c.startswith(cp)]
    g = X.groupby('_id')
    F = g[num].mean()
    for c in cat:
        F = F.join(pd.get_dummies(g[c].first().astype(str), prefix=c).astype(float))
    for c in num:
        F[c + '_na'] = F[c].isna().astype(float); F[c] = F[c].fillna(F[c].median())
    return (F - F.mean()) / F.std().replace(0, 1)


def fit_prior(F, keys, y, alpha=10.0):
    oh = pd.DataFrame(np.eye(7)[y], index=keys.values)
    s = oh.groupby(level=0).sum(); n = s.sum(1)
    ok = n[n >= MIN_BALLS].index
    rates = s.loc[ok].div(n[ok], axis=0)
    mdl = Ridge(alpha=alpha).fit(F.loc[ok].values, rates.values, sample_weight=n[ok].values)
    pr = np.clip(mdl.predict(F.values), 1e-3, None); pr /= pr.sum(1, keepdims=True)
    return pd.DataFrame(pr, index=F.index), s, n


def enc(prior, s, n, keys, m):
    pk = prior.reindex(keys.values).values
    sk = s.reindex(keys.values).fillna(0).values; nk = n.reindex(keys.values).fillna(0).values
    return (sk + m * pk) / (nk[:, None] + m)


def add_eb(Xfit, dfit, Xapps, dapps, m=40, log=print):
    y = dfit.y.values; folds = list(GroupKFold(5).split(Xfit, groups=dfit.match_id.values))
    Xfit = Xfit.copy(); Xapps = [X.copy() for X in Xapps]
    for who, (idc, *_rest) in SPEC.items():
        F = profiles([Xfit] + Xapps, [dfit] + list(dapps), who)
        k = dfit[idc]; e = np.zeros((len(y), 7))
        for a, b in folds:
            prior, s, n = fit_prior(F, k.iloc[a], y[a]); e[b] = enc(prior, s, n, k.iloc[b], m)
        prior, s, n = fit_prior(F, k, y)
        # how well the prior alone predicts players' rates (fit rows, players with >= MIN_BALLS)
        r = pd.DataFrame(np.eye(7)[y], index=k.values).groupby(level=0).mean(); nn = k.value_counts()
        ok = nn[nn >= MIN_BALLS].index
        err_p = np.average(((prior.loc[ok] - r.loc[ok]) ** 2).sum(1), weights=nn[ok])
        err_g = np.average(((r.loc[ok] - np.bincount(y, minlength=7) / len(y)) ** 2).sum(1), weights=nn[ok])
        log(f'  [D3] {who}: prior model in-sample sq.err {err_p:.5f} vs global prior {err_g:.5f} ({len(ok)} players)')
        for j, c in enumerate(L): Xfit[f'te_{who}_{c}'] = e[:, j]
        for X, d in zip(Xapps, dapps):
            ea = enc(prior, s, n, d[idc], m)
            for j, c in enumerate(L): X[f'te_{who}_{c}'] = ea[:, j]
    return Xfit, Xapps
