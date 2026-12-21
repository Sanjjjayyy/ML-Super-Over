"""Cold-start prior v2 (21 Dec): the EB prior of d3_eb, rebuilt from players.csv attributes only.

Per role (batter, bowler) a ridge model maps players.csv attributes (career_economy, career_bowl_sr, career_strike_rate,
career_bat_avg, bowl_style, role, born, debut_season, bat_hand) to each player's shrunk death-over class rates
((counts + 40 x global) / (balls + 40)), trained on players with >= 200 fit-season balls, weighted by balls.
Its prediction replaces the global mean as the prior of every player encoding, seen and unseen:
  te_bat_*, te_bat_x_type_*  -> batter prior;  te_bowl_*, te_bowl_x_hand_*, te_bowl_x_field_*  -> bowler prior
  enc = (class counts of the key + m x prior of the player) / (balls of the key + m)
Out-of-fold by match (5 folds) for fit rows. Count columns te_*_n are left as they are (unchanged from d3_eb).
Extra features: eb2_bowl_prior_extra, its product with prev wide, and with prev wide x dew.
No captain features in the prior (they drift between 2025 and test).
"""
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

L = ['dot', 'single', 'double', 'four', 'six', 'wicket', 'extra']
MIN_BALLS, SHRINK, ALPHA = 200, 40, 10.0
KEYS = {'bat': [('bat', lambda d, X: d.batter_id), ('bat_x_type', lambda d, X: d.batter_id + '|' + X.bowl_type)],
        'bowl': [('bowl', lambda d, X: d.bowler_id), ('bowl_x_hand', lambda d, X: d.bowler_id + '|' + X.bat_hand.astype(str)),
                 ('bowl_x_field', lambda d, X: d.bowler_id + '|' + d.field_plan)]}
IDC = {'bat': 'batter_id', 'bowl': 'bowler_id'}


def attributes(pl):
    num = ['career_economy', 'career_bowl_sr', 'career_strike_rate', 'career_bat_avg', 'born', 'debut_season']
    F = pl[[c for c in num if c in pl.columns]].astype(float).copy()
    for c in list(F.columns):
        F[c + '_na'] = F[c].isna().astype(float); F[c] = F[c].fillna(F[c].median())
    for c in ['bowl_style', 'role', 'bat_hand']:
        if c in pl.columns: F = F.join(pd.get_dummies(pl[c].astype(str), prefix=c).astype(float))
    return (F - F.mean()) / F.std().replace(0, 1)


def fit_prior(F, pid, y, glob):
    oh = pd.DataFrame(np.eye(7)[y], index=pid.values); s = oh.groupby(level=0).sum(); n = s.sum(1)
    ok = n[(n >= MIN_BALLS) & n.index.isin(F.index)].index
    rates = (s.loc[ok].values + SHRINK * glob) / (n[ok].values[:, None] + SHRINK)
    mdl = Ridge(alpha=ALPHA).fit(F.loc[ok].values, rates, sample_weight=n[ok].values)
    pr = np.clip(mdl.predict(F.values), 1e-3, None); pr /= pr.sum(1, keepdims=True)
    return pd.DataFrame(pr, index=F.index)


def enc(prior, pid_fit, key_fit, y, pid_app, key_app, glob, m):
    oh = pd.DataFrame(np.eye(7)[y], index=key_fit.values); s = oh.groupby(level=0).sum(); n = s.sum(1)
    pk = prior.reindex(pid_app.values).values; pk = np.where(np.isnan(pk), glob, pk)
    sk = s.reindex(key_app.values).fillna(0).values; nk = n.reindex(key_app.values).fillna(0).values
    return (sk + m * pk) / (nk[:, None] + m)


def add_eb2(Xfit, dfit, Xapps, dapps, pl, m=40, log=print, expand=False, inseason=False, lock=frozenset()):
    y = dfit.y.values; glob = np.bincount(y, minlength=7) / len(y)
    folds = list(GroupKFold(5).split(Xfit, groups=dfit.match_id.values))
    if expand:   # time-respecting: season S rows from seasons < S; first season: prior fitted OOF by match, counts zero
        ss = dfit.season.values; S0 = ss.min(); b0 = np.where(ss == S0)[0]
        folds = [(b0[fa], b0[fb]) for fa, fb in GroupKFold(5).split(b0, groups=dfit.match_id.values[b0])] + \
                [(np.where(ss < S)[0], np.where(ss == S)[0]) for S in np.unique(ss) if S > S0]
        first = {i for i in range(5)}
    F = attributes(pl); Xfit = Xfit.copy(); Xapps = [X.copy() for X in Xapps]
    for who, keys in KEYS.items():
        pid = dfit[IDC[who]]
        oof = {name: np.zeros((len(y), 7)) for name, _ in keys}
        for fi, (a, b) in enumerate(folds):
            pr = fit_prior(F, pid.iloc[a], y[a], glob)
            for name, kf in keys:
                k = kf(dfit, Xfit)
                oof[name][b] = enc(pr, pid.iloc[a], k.iloc[a], y[a], pid.iloc[b], k.iloc[b], glob, m)
                if expand and fi in first:   # first season: no history -> prior only
                    pk = pr.reindex(pid.iloc[b].values).values; oof[name][b] = np.where(np.isnan(pk), glob, pk)
        pr = fit_prior(F, pid, y, glob)
        log(f'  [EB2] {who}: prior from players.csv, {int((pd.Series(1, index=pid.values).groupby(level=0).sum() >= MIN_BALLS).sum())} players >= {MIN_BALLS} balls')
        for name, kf in keys:
            for j, c in enumerate(L): Xfit[f'te_{name}_{c}'] = oof[name][:, j]
            k = kf(dfit, Xfit)
            for X, d in zip(Xapps, dapps):
                e = enc(pr, pid, k, y, d[IDC[who]], kf(d, X), glob, m)
                for j, c in enumerate(L): X[f'te_{name}_{c}'] = e[:, j]
        if who == 'bowl':
            for X, d, P in [(Xfit, dfit, None)] + [(X, d, pr) for X, d in zip(Xapps, dapps)]:
                if P is None:   # fit rows: out-of-fold prior
                    pe = np.zeros(len(d))
                    for a, b in folds: pe[b] = fit_prior(F, pid.iloc[a], y[a], glob).reindex(d.bowler_id.iloc[b].values)[6].fillna(glob[6]).values
                else:
                    pe = P.reindex(d.bowler_id.values)[6].fillna(glob[6]).values
                pw = d.prev_ball.isin(['wd', 'nb']).astype(float).values
                X['eb2_bowl_prior_extra'] = pe; X['eb2_prior_extra_x_wide'] = pe * pw; X['eb2_prior_extra_x_wide_x_dew'] = pe * pw * d.dew.values
            if inseason:
                Xfit = add_inseason(Xfit, dfit, pr, glob, lock, log, ' fit')
                Xapps = [add_inseason(X, d, pr, glob, lock, log, ' apply') for X, d in zip(Xapps, dapps)]
    return Xfit, Xapps


# ---- lever 1b (FINDING_INSEASON): bowler same-season class rates, shrunk to the eb2 bowler prior (k = 50 balls). Rates only.
TOK = {'.': 0, '1': 1, '2': 2, '3': 2, '4': 3, '6': 4, 'W': 5, 'wd': 6, 'nb': 6}
K_INS = 50


def _loo_rates(bowler, match, C, d_bowler, d_match, prior, glob):
    """C: per pool row class counts (n x 7). Leave-own-match-out totals per bowler for rows (d_bowler, d_match)."""
    df = pd.DataFrame(C, columns=range(7)); df['p'] = bowler; df['m'] = match
    tot = df.groupby('p')[list(range(7))].sum(); per = df.groupby(['p', 'm'])[list(range(7))].sum()
    T = tot.reindex(d_bowler).fillna(0).values
    O = per.reindex(pd.MultiIndex.from_arrays([d_bowler, d_match])).fillna(0).values
    S = T - O; n = S.sum(1, keepdims=True)
    pk = prior.reindex(d_bowler).values; pk = np.where(np.isnan(pk), glob, pk)
    return (S + K_INS * pk) / (n + K_INS), n[:, 0], tot.sum(1)


def add_inseason(X, d, prior, glob, lock=frozenset(), log=print, tag=''):
    """Labels (train/val rows; pool = all non-lockbox matches of the row's season) or, when d has no labels (test),
    this_over tokens of all other test rows (each test row is its own match)."""
    X = X.copy(); R = np.zeros((len(d), 7)); meds = {}
    if 'y' in d.columns:
        for S in np.unique(d.season.values):
            b = np.where(d.season.values == S)[0]; ds = d.iloc[b]; pool = ~ds.match_id.isin(lock).values
            C = np.eye(7)[ds.y.values[pool]]
            R[b], n, tot = _loo_rates(ds.bowler_id.values[pool], ds.match_id.values[pool], C, ds.bowler_id.values, ds.match_id.values, prior, glob)
            meds[int(S)] = int(tot.median())
    else:
        C = np.zeros((len(d), 7))
        for i, s in enumerate(d.this_over.fillna('').values):
            for t in s.split():
                if t in TOK: C[i, TOK[t]] += 1
        R, n, tot = _loo_rates(d.bowler_id.values, d.id.values, C, d.bowler_id.values, d.id.values, prior, glob)
        meds['test'] = int(tot.median())
    log(f'  [INS]{tag} median pool balls per bowler: {meds}')
    for j, c in enumerate(L): X[f'ins_bowl_{c}'] = R[:, j]
    return X
