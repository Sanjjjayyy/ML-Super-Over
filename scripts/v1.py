"""ML Super Over v1: real-data pipeline.
Validation: train 2022-24 -> validate 2025 (players new in 2025 act like 2026 debutants).
Final: retrain on 2022-25 with the validated iteration count and multipliers -> predict test.
"""
import sys, json, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
D, OUT, TAG = sys.argv[1], sys.argv[2], sys.argv[3]
L = ['dot','single','double','four','six','wicket','extra']; IDX = {c:i for i,c in enumerate(L)}
t0 = time.time()
tr = pd.read_csv(f'{D}/train.csv'); te = pd.read_csv(f'{D}/test.csv')
pl = pd.read_csv(f'{D}/players.csv').set_index('player_id'); ve = pd.read_csv(f'{D}/venues.csv').set_index('venue_id')
tr['y'] = tr.label.map(IDX)
# test samples one ball per match -> weight train balls by 1/(balls in match)
tr['w_match'] = 1.0 / tr.groupby('match_id').id.transform('count')
tr['w_match'] *= len(tr) / tr.w_match.sum()

def pace_spin(s):
    s = str(s)
    return 'spin' if 'spin' in s else ('none' if s in ('none','nan') else 'pace')

TOK = {'.':'dot','1':'one','2':'two','3':'two','4':'four','6':'six','W':'wkt','wd':'wd','nb':'wd'}
def base(d):
    X = pd.DataFrame(index=d.index)
    for c in ['season','innings','over','ball','delivery','score','wickets','balls_remaining','batter_runs','batter_balls',
              'non_striker_runs','non_striker_balls','bowler_balls','bowler_runs','bowler_wickets','fielders_out','dew',
              'temperature_c','humidity']:
        X[c] = d[c]
    X['need'] = d.target - d.score
    X['rrr'] = X.need * 6 / d.balls_remaining.clip(lower=1)
    X['crr'] = d.score * 6 / (120 - d.balls_remaining).clip(lower=1)
    X['rrr_minus_crr'] = X.rrr - X.crr
    X['need_per_ball'] = X.need / d.balls_remaining.clip(lower=1)
    X['wk_in_hand'] = 10 - d.wickets
    X['bat_sr_today'] = 100 * d.batter_runs / d.batter_balls.replace(0, np.nan)
    X['ns_sr_today'] = 100 * d.non_striker_runs / d.non_striker_balls.replace(0, np.nan)
    X['bowl_econ_today'] = 6 * d.bowler_runs / d.bowler_balls.replace(0, np.nan)
    X['bowler_last_over'] = (d.bowler_balls >= 18).astype(int)
    X['extra_ball'] = (d.delivery > d.ball).astype(int)  # re-bowled ball(s) already this over
    # this over so far
    toks = d.this_over.fillna('').str.split()
    for t in ['dot','one','two','four','six','wkt','wd']:
        X[f'ov_{t}'] = toks.map(lambda z, t=t: sum(TOK.get(x,'?') == t for x in z))
    rmap = {'.':0,'1':1,'2':2,'3':3,'4':4,'6':6,'W':0,'wd':1,'nb':1}
    X['ov_runs'] = toks.map(lambda z: sum(rmap.get(x,0) for x in z))
    X['ov_bdry'] = X.ov_four + X.ov_six
    X['prev2'] = toks.map(lambda z: z[-2] if len(z) >= 2 else 'NA')
    X['prev_ball'] = d.prev_ball.fillna('START')
    # venue
    for c in ['boundary_m','altitude_m','dew_prone']:
        X['v_'+c] = ve[c].reindex(d.venue_id).values
    # players
    for who, col in [('bat','batter_id'),('ns','non_striker_id'),('bowl','bowler_id')]:
        P = pl.reindex(d[col])
        X[f'{who}_role'] = P.role.values; X[f'{who}_age'] = d.season.values - P.born.values
        X[f'{who}_exp'] = d.season.values - P.debut_season.values
        if who != 'bowl':
            X[f'{who}_hand'] = P.bat_hand.values
            X[f'{who}_csr'] = P.career_strike_rate.values; X[f'{who}_cavg'] = P.career_bat_avg.values
        else:
            X['bowl_style'] = P.bowl_style.values
            X['bowl_cecon'] = P.career_economy.values; X['bowl_cbsr'] = P.career_bowl_sr.values
    X['bowl_type'] = X.bowl_style.map(pace_spin)
    X['hand_x_type'] = X.bat_hand.astype(str) + '_' + X.bowl_type
    for c in ['pitch','field_plan','league']:
        X[c] = d[c].values
    return X

CATS = ['prev_ball','prev2','pitch','field_plan','league','bat_role','ns_role','bowl_role','bat_hand','ns_hand',
        'bowl_style','bowl_type','hand_x_type']

# ---- target encoding (death-over history), unseen -> NaN so the model falls back to career stats
def te_keys(d, X):
    return {'bat': d.batter_id, 'bowl': d.bowler_id,
            'bat_x_type': d.batter_id + '|' + X.bowl_type,
            'bowl_x_hand': d.bowler_id + '|' + X.bat_hand.astype(str),
            'bowl_x_field': d.bowler_id + '|' + d.field_plan}
def te_fit(k, y, w, prior, m=40):
    oh = pd.DataFrame(np.eye(7)[y] * w[:, None], index=k.values)
    s = oh.groupby(level=0).sum(); n = pd.Series(w, index=k.values).groupby(level=0).sum()
    enc = (s.values + m * prior) / (n.values[:, None] + m)
    return pd.DataFrame(enc, index=s.index), n
def te_apply(tab, n, k):
    return tab.reindex(k.values).values, n.reindex(k.values).fillna(0).values
def add_te(Xfit, dfit, Xapps, dapps):
    """OOF encodings for fit rows (5 folds by match), full-fit encodings for apply rows."""
    y = dfit.y.values; w = np.ones(len(dfit)); prior = np.bincount(y, minlength=7) / len(y)
    kf, kas = te_keys(dfit, Xfit), [te_keys(d, X) for d, X in zip(dapps, Xapps)]
    Xfit = Xfit.copy(); Xapps = [X.copy() for X in Xapps]
    for name in kf:
        enc = np.full((len(dfit), 7), np.nan); cnt = np.zeros(len(dfit))
        for a, b in GroupKFold(5).split(dfit, groups=dfit.match_id):
            tab, n = te_fit(kf[name].iloc[a], y[a], w[a], prior)
            enc[b], cnt[b] = te_apply(tab, n, kf[name].iloc[b])
        tab, n = te_fit(kf[name], y, w, prior)
        Xfit[f'te_{name}_n'] = cnt
        for j, c in enumerate(L): Xfit[f'te_{name}_{c}'] = enc[:, j]
        for X, ka in zip(Xapps, kas):
            e, c2 = te_apply(tab, n, ka[name]); X[f'te_{name}_n'] = c2
            for j, c in enumerate(L): X[f'te_{name}_{c}'] = e[:, j]
    return Xfit, Xapps

def macro_f1(y, p, w=None, k=7):
    w = np.ones(len(y)) if w is None else w
    cm = np.zeros((k, k)); np.add.at(cm, (y, p), w)
    tp = np.diag(cm); pr = tp / np.maximum(cm.sum(0), 1e-9); rc = tp / np.maximum(cm.sum(1), 1e-9)
    f = np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0)
    return f.mean(), f
def tune(P, y, w, iters=3):
    mult = np.ones(7); grid = np.exp(np.linspace(np.log(0.2), np.log(8), 41))
    best = macro_f1(y, (P * mult).argmax(1), w)[0]
    for _ in range(iters):
        for c in range(7):
            for g in grid:
                m2 = mult.copy(); m2[c] = g; f = macro_f1(y, (P * m2).argmax(1), w)[0]
                if f > best: best, mult = f, m2
    return mult, best

def to_cat(X, cats_ref=None):
    X = X.copy()
    for c in CATS:
        X[c] = pd.Categorical(X[c].astype(str), categories=None if cats_ref is None else cats_ref[c])
    return X

PARAMS = dict(objective='multiclass', num_class=7, learning_rate=0.04, num_leaves=63, min_child_samples=200,
              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, cat_smooth=30,
              verbose=-1, num_threads=4)
def sample_w(d):
    freq = np.bincount(d.y, minlength=7) / len(d); cw = 1 / np.sqrt(freq)
    return cw[d.y.values] * d.w_match.values

X_all = base(tr); X_te = base(te)
# ---------------- validation: 2022-24 -> 2025
fit, val = (tr.season < 2025).values, (tr.season == 2025).values
Xf, (Xv,) = add_te(X_all[fit], tr[fit], [X_all[val]], [tr[val]])
cref = {c: sorted(set(X_all[c].astype(str)) | set(X_te[c].astype(str))) for c in CATS}
Xf, Xv = to_cat(Xf, cref), to_cat(Xv, cref)
dtr = lgb.Dataset(Xf, tr.y[fit], weight=sample_w(tr[fit])); dva = lgb.Dataset(Xv, tr.y[val], weight=sample_w(tr[val]))
bst = lgb.train(PARAMS, dtr, 4000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)])
Pv = bst.predict(Xv, num_iteration=bst.best_iteration); yv = tr.y[val].values; wv = tr.w_match[val].values
raw = macro_f1(yv, Pv.argmax(1), wv)[0]
# honest multiplier estimate: tune on half the 2025 matches, score on the other half (both ways)
mids = tr.match_id[val].values; um = np.unique(mids); rng = np.random.default_rng(0); half = set(rng.choice(um, len(um)//2, replace=False))
h = np.array([m in half for m in mids]); honest = []
for A in (h, ~h):
    mu, _ = tune(Pv[A], yv[A], wv[A]); honest.append(macro_f1(yv[~A], (Pv[~A] * mu).argmax(1), wv[~A])[0])
mult, tuned_in = tune(Pv, yv, wv)
f_all, per = macro_f1(yv, (Pv * mult).argmax(1), wv)
print(f'[{TAG}] 2025 val macro-F1 (match-weighted): argmax {raw:.4f} | tuned (honest, split-half) {np.mean(honest):.4f} | tuned in-sample {tuned_in:.4f}')
print(f'[{TAG}] unweighted tuned: {macro_f1(yv, (Pv*mult).argmax(1))[0]:.4f}  best_iter {bst.best_iteration}  [{time.time()-t0:.0f}s]')
print('per-class F1:', dict(zip(L, np.round(per, 3))))
print('multipliers:', dict(zip(L, np.round(mult, 2))))
imp = pd.Series(bst.feature_importance('gain'), index=Xf.columns).sort_values(ascending=False)
print('top gain:', ', '.join(imp.index[:20]))
np.save(f'{OUT}/{TAG}_val_probs.npy', Pv)

# ---------------- final: retrain on 2022-25
Xa, (Xt,) = add_te(X_all, tr, [X_te], [te])
Xa, Xt = to_cat(Xa, cref), to_cat(Xt, cref)
n_iter = int(bst.best_iteration * 1.1)
bst2 = lgb.train(PARAMS, lgb.Dataset(Xa, tr.y, weight=sample_w(tr)), n_iter)
Pt = bst2.predict(Xt); np.save(f'{OUT}/{TAG}_test_probs.npy', Pt)
sub = pd.DataFrame({'id': te.id, 'label': [L[i] for i in (Pt * mult).argmax(1)]})
sub.to_csv(f'{OUT}/{TAG}.csv', index=False)
print(f'[{TAG}] wrote {OUT}/{TAG}.csv  mix:', sub.label.value_counts(normalize=True).round(3).to_dict(), f'[{time.time()-t0:.0f}s]')
json.dump(dict(raw=raw, honest=float(np.mean(honest)), mult=mult.tolist(), best_iter=bst.best_iteration), open(f'{OUT}/{TAG}.json','w'))
