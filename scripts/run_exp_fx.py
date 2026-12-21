"""ML Super Over experiment harness (PLAN.md E0). One command = one logged experiment.

FIXED COPY (21 Dec 2026, Bugs 1/6/7; original scripts/run_exp.py untouched):
Usage-pool captain features, exactly: a player WITH fit-season history (in that
role: batter for cap_bat_*, bowler for cap_bowl_*) gets captain means from
fit-season rows ONLY; a player WITHOUT fit-season history gets captain means
from ONLY the one-ball-per-match rows of the new season (validation season for
validation, test.csv for the final model). This removes the old pool-proportion
mismatch (Bug 1: ~0.6% test-like rows in the validation pool vs ~10.5% in the
final pool) by construction: known players never see new-season rows, cold
players see only new-season one-per-match rows, in both contexts.
Lockbox matches are excluded from the validation pool (Bug 6). Pool sample
seed = 1 (--cap-pool-seed); mock-test sample seed = 2 (--mock-seed), one ball
per non-lockbox validation match, row-disjoint from the pool sample (Bug 7).
Lockbox probabilities are NOT predicted/saved unless --lockbox-predict is
passed explicitly (final confirmation phase only). Submission labels use
multipliers rounded to 3 dp, identical to the notebook/solution protocol.
eb.py is unchanged.

Validation: fit 2022-24 -> score 2025. Honest score = multipliers tuned on half the 2025 matches, scored on the
other half, both ways, averaged. Cold subset = 2025 balls whose batter or bowler never appeared in 2022-24.

Example:
  python scripts/run_exp.py --exp-id e0_seed1 --change "v1 config, seed 1" --seed 1
  python scripts/run_exp.py --exp-id e1_nl31 --change "num_leaves 31" --set num_leaves=31
  python scripts/run_exp.py --exp-id final --change "..." --final      (also retrains on 2022-25 and writes the submission)
Writes runs/<exp_id>/{val_probs.npy, test_probs.npy, submission.csv, result.json} and appends a row to experiments.csv.
"""
import argparse, ast, csv, hashlib, json, os, pickle, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold

ap = argparse.ArgumentParser()
ap.add_argument('--exp-id', required=True); ap.add_argument('--change', default='')
ap.add_argument('--data', default='data'); ap.add_argument('--runs', default='runs')
ap.add_argument('--log', default='experiments.csv')
ap.add_argument('--seed', type=int, default=None, help='LightGBM seed (bagging/feature_fraction); default = v1 (none)')
ap.add_argument('--set', action='append', default=[], help='LightGBM param override, key=value (repeatable)')
ap.add_argument('--no-matchw', action='store_true'); ap.add_argument('--no-classw', action='store_true')
ap.add_argument('--classw-power', type=float, default=0.5, help='class weight = freq^-power')
ap.add_argument('--no-te', action='store_true'); ap.add_argument('--te-m', type=float, default=40)
ap.add_argument('--no-ns', action='store_true', help='drop non-striker features')
ap.add_argument('--captain', action='store_true', help="D1: label-free captain's-view player features")
ap.add_argument('--cap-mirror', action='store_true', help='D1 v2: no row-count features; validation pool = fit seasons '
                '+ one random ball per validation-season match, mirroring train + test (one ball per match)')
ap.add_argument('--final', action='store_true', help='also retrain on 2022-25 and predict test')
ap.add_argument('--mock', action='store_true', help='E8 mock test only (--final always does it)')
ap.add_argument('--note', default='')
ap.add_argument('--eb', action='store_true', help='D3: batter/bowler encodings shrink toward a predicted player prior')
ap.add_argument('--eb-m', type=float, default=40)
ap.add_argument('--resid', action='store_true', help='D2: add residual (deconfounded) encodings')
ap.add_argument('--resid-only', action='store_true', help='D2: residual encodings replace the raw class encodings')
ap.add_argument('--decay', type=float, default=1.0, help='D4: season decay of target encodings (latest fit season = 1)')
ap.add_argument('--trend', action='store_true', help='D4: latest-season minus all-season batter/bowler encodings')
ap.add_argument('--spec', action='store_true', help='D6: out-of-fold binary specialist probs for extra and double as features')
ap.add_argument('--model', default='lgb', choices=['lgb', 'cat'], help='cat = CatBoost on GPU')
ap.add_argument('--w-match', action='store_true', help='legacy: train on 1/(balls in match) and old one-ball-per-match '
                'captain pool (default since 21 Dec 06:00: 1/(balls in match-innings), pool = random innings then ball)')
ap.add_argument('--d8', action='store_true', help='D8 (cloud_v2s.py d8): season form from all other matches of the season')
ap.add_argument('--form', action='store_true', help='D8: label-free current-season form (leave-one-match-out)')
ap.add_argument('--te-extra', default='', help='E3 encoding groups, comma list of a,b,c,d,e,f (see TE_EXTRA)')
ap.add_argument('--state', action='store_true', help='E3g: over-state flags')
ap.add_argument('--no-weather', action='store_true', help='E3h: drop temperature_c and humidity (dew kept)')
ap.add_argument('--lever1', action='store_true', help='OUT_OF_BOX lever 1: same-season player rates from state columns, density-matched (train: 30k-row season sample, own match left out; test: test rows, own row left out)')
ap.add_argument('--eb2', action='store_true', help='cold-start prior v2 (scripts/eb2.py) instead of eb.py; use with --eb')
ap.add_argument('--te-expand', action='store_true', help='time-respecting encodings: fit rows of season s encoded from seasons < s only (debut rows NaN like test); EB prior/counts likewise')
ap.add_argument('--drop-first', action='store_true', help='with --te-expand: weight 0 for the earliest fit season (no history)')
ap.add_argument('--inseason', action='store_true', help='lever 1b with --eb2: bowler same-season class rates (labels LOMO; test: this_over tokens of other test rows), shrunk to eb2 prior k=50')
ap.add_argument('--max-rounds', type=int, default=6000, help='boosting-round cap')
ap.add_argument('--te-recency', action='store_true', help='TE season weights 2022 .5 / 2023 .75 / 2024 1 / 2025 2, shifted down one season for the 2024 fold')
ap.add_argument('--es', type=int, default=150, help='early-stopping rounds (screening: 50)')
ap.add_argument('--max-rows', type=int, default=0, help='dry run: keep ~N train rows (whole matches, every season) and N test rows')
ap.add_argument('--fold', type=int, default=2025, choices=[2024, 2025],
                help='2025: fit 2022-24, validate on 2025 minus lockbox; 2024: fit 2022-23, validate 2024 (second fold)')
ap.add_argument('--cap-pool-seed', type=int, default=1,
                help='seed for the one-ball-per-match new-season captain pool sample (cold players only)')
ap.add_argument('--mock-seed', type=int, default=2,
                help='seed for the mock-test sample; must differ from --cap-pool-seed, rows disjoint from pool sample')
ap.add_argument('--lockbox-file', default='lockbox_matches.txt')
ap.add_argument('--lockbox-predict', action='store_true',
                help='explicitly predict+save lockbox probabilities (final confirmation only; default: never)')
A = ap.parse_args()

L = ['dot', 'single', 'double', 'four', 'six', 'wicket', 'extra']; IDX = {c: i for i, c in enumerate(L)}
t0 = time.time()
OUT = os.path.join(A.runs, A.exp_id); os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join(A.runs, '_cache'); os.makedirs(CACHE, exist_ok=True)

tr = pd.read_csv(f'{A.data}/train.csv'); te = pd.read_csv(f'{A.data}/test.csv')
LOCK = set(open(A.lockbox_file).read().split()) if os.path.exists(A.lockbox_file) else set()
pl = pd.read_csv(f'{A.data}/players.csv').set_index('player_id'); ve = pd.read_csv(f'{A.data}/venues.csv').set_index('venue_id')
if A.max_rows:   # dry run only: a few whole matches per season, no feature cache reuse
    keep = tr.groupby('season').match_id.apply(lambda m: list(dict.fromkeys(m))[:2]).explode()   # 2 matches x 4 seasons
    tr = tr[tr.match_id.isin(set(keep))].groupby('match_id').head(A.max_rows // 8).reset_index(drop=True)
    te = te.head(A.max_rows).reset_index(drop=True)
tr['y'] = tr.label.map(IDX)
# test samples one ball per match -> weight train balls by 1/(balls in match); scoring always uses this weight
# test.csv = one random innings per match, then one random ball in it -> weight 1/(balls in that match-innings).
# w_score (scoring, multiplier tuning, early stopping) always uses it; w_match (training) too unless --w-match (legacy).
w_inn = 1.0 / tr.groupby(['match_id', 'innings']).id.transform('count'); tr['w_score'] = w_inn * len(tr) / w_inn.sum()
w_m = 1.0 / tr.groupby('match_id').id.transform('count'); w_m *= len(tr) / w_m.sum()
tr['w_match'] = w_m if A.w_match else tr.w_score


def test_like(d, seed=0):
    """One random innings per match, then one random ball in it (how test.csv was sampled)."""
    inn = d[['match_id', 'innings']].drop_duplicates().groupby('match_id').sample(1, random_state=seed)
    dd = d[pd.MultiIndex.from_frame(d[['match_id', 'innings']]).isin(pd.MultiIndex.from_frame(inn))]
    return dd.groupby('match_id').sample(1, random_state=seed)


def mock_sample(d, exclude_ids, seed=2):
    """One ball per match (test_like, given seed), row-disjoint from exclude_ids
    (the captain pool sample, Bug 7): overlapping matches are resampled from
    their remaining balls with the same seed."""
    one = test_like(d, seed=seed)
    bad = one[one.id.isin(exclude_ids)]
    if len(bad):
        cand = d[(d.match_id.isin(bad.match_id)) & (~d.id.isin(exclude_ids))]
        repl = cand.groupby('match_id').sample(1, random_state=seed)
        one = pd.concat([one[~one.id.isin(exclude_ids)], repl])
    assert not one.id.isin(exclude_ids).any() and one.match_id.is_unique
    return one


def pace_spin(s):
    s = str(s)
    return 'spin' if 'spin' in s else ('none' if s in ('none', 'nan') else 'pace')


TOK = {'.': 'dot', '1': 'one', '2': 'two', '3': 'two', '4': 'four', '6': 'six', 'W': 'wkt', 'wd': 'wd', 'nb': 'wd'}


def base(d):
    X = pd.DataFrame(index=d.index)
    for c in ['season', 'innings', 'over', 'ball', 'delivery', 'score', 'wickets', 'balls_remaining', 'batter_runs', 'batter_balls',
              'non_striker_runs', 'non_striker_balls', 'bowler_balls', 'bowler_runs', 'bowler_wickets', 'fielders_out', 'dew',
              'temperature_c', 'humidity']:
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
    X['extra_ball'] = (d.delivery > d.ball).astype(int)
    toks = d.this_over.fillna('').str.split()
    for t in ['dot', 'one', 'two', 'four', 'six', 'wkt', 'wd']:
        X[f'ov_{t}'] = toks.map(lambda z, t=t: sum(TOK.get(x, '?') == t for x in z))
    rmap = {'.': 0, '1': 1, '2': 2, '3': 3, '4': 4, '6': 6, 'W': 0, 'wd': 1, 'nb': 1}
    X['ov_runs'] = toks.map(lambda z: sum(rmap.get(x, 0) for x in z))
    X['ov_bdry'] = X.ov_four + X.ov_six
    X['prev2'] = toks.map(lambda z: z[-2] if len(z) >= 2 else 'NA')
    X['prev_ball'] = d.prev_ball.fillna('START')
    for c in ['boundary_m', 'altitude_m', 'dew_prone']:
        X['v_' + c] = ve[c].reindex(d.venue_id).values
    for who, col in [('bat', 'batter_id'), ('ns', 'non_striker_id'), ('bowl', 'bowler_id')]:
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
    for c in ['pitch', 'field_plan', 'league']:
        X[c] = d[c].values
    return X


CATS = ['prev_ball', 'prev2', 'pitch', 'field_plan', 'league', 'bat_role', 'ns_role', 'bowl_role', 'bat_hand', 'ns_hand',
        'bowl_style', 'bowl_type', 'hand_x_type']


# ---- D1: label-free captain's-view player features (features only, never labels)
def _captain_agg(pool):
    p = pool.copy()
    p['rrr'] = np.where(p.innings == 2, (p.target - p.score) * 6 / p.balls_remaining.clip(lower=1), np.nan)
    fp = pd.get_dummies(p.field_plan, prefix='fp').astype(float)
    p = pd.concat([p, fp], axis=1); fpc = list(fp.columns)
    gb = p.groupby('batter_id')
    bat = pd.DataFrame({'cap_bat_fout': gb.fielders_out.mean(), 'cap_bat_wkts': gb.wickets.mean(),
                        'cap_bat_bb': gb.batter_balls.mean(), 'cap_bat_inn2': gb.innings.mean() - 1, 'cap_bat_n': gb.size()})
    bat = bat.join(gb[fpc].mean().add_prefix('cap_bat_'))
    gw = p.groupby('bowler_id')
    bowl = pd.DataFrame({'cap_bowl_o1920': gw.over.apply(lambda s: (s >= 19).mean()), 'cap_bowl_over': gw.over.mean(),
                         'cap_bowl_fout': gw.fielders_out.mean(), 'cap_bowl_rrr': gw.rrr.mean(), 'cap_bowl_n': gw.size()})
    bowl = bowl.join(gw[fpc].mean().add_prefix('cap_bowl_'))
    return bat, bowl


def captain_tables(fit_pool, new_pool):
    """Usage pool (Bug 1 fix): per role, players with fit-season history use
    fit-season rows ONLY; players without fit-season history use ONLY the
    one-ball-per-match new-season rows. No mixing, no pool weights."""
    bat_f, bowl_f = _captain_agg(fit_pool)
    bat_n, bowl_n = _captain_agg(new_pool)
    def merge(fit_tab, new_tab):
        cols = list(dict.fromkeys(list(fit_tab.columns) + list(new_tab.columns)))
        cold = new_tab[~new_tab.index.isin(fit_tab.index)]
        out = pd.concat([fit_tab.reindex(columns=cols), cold.reindex(columns=cols)])
        fp = [c for c in cols if '_fp_' in c]   # absent field_plan in a source pool = share 0, not NaN
        if fp: out[fp] = out[fp].fillna(0.0)
        return out
    return merge(bat_f, bat_n), merge(bowl_f, bowl_n)


def add_state(X, d):
    """E3g: over-state flags."""
    X = X.copy(); toks = d.this_over.fillna('').str.split()
    legal = toks.map(lambda z: sum(t not in ('wd', 'nb') for t in z))
    X['st_new_bat'] = (d.batter_balls <= 2).astype(int)
    X['st_prevW_newbat'] = ((d.prev_ball == 'W') & (d.batter_balls <= 2)).astype(int)
    X['st_balls_left_over'] = 6 - legal; X['st_last_ball'] = (legal >= 5).astype(int)
    X['st_consec_dots'] = toks.map(lambda z: next((i for i, t in enumerate(reversed(z)) if t != '.'), len(z)))
    X['st_ov_runs_vs_econ'] = X.ov_runs - X.bowl_cecon / 6 * legal
    return X


FORM_M = 30   # shrinkage strength in balls


def add_form(X_all, X_te):
    """D8: current-season form from label-free running stats, other matches only (leave-one-match-out).
    Train seasons: one random row per match-innings (a snapshot of each innings); test: all test rows (each its own match).
    Shrunk toward the player's previous-season death totals (innings-final snapshots), else career stats."""
    def contrib(p, match):
        bat = pd.concat([pd.DataFrame({'pid': p.batter_id.values, 'season': p.season.values, 'm': match, 'r': p.batter_runs.values,
                                       'b': p.batter_balls.values, 'w': 0.0}),
                         pd.DataFrame({'pid': p.non_striker_id.values, 'season': p.season.values, 'm': match,
                                       'r': p.non_striker_runs.values, 'b': p.non_striker_balls.values, 'w': 0.0})])
        bowl = pd.DataFrame({'pid': p.bowler_id.values, 'season': p.season.values, 'm': match, 'r': p.bowler_runs.values,
                             'b': p.bowler_balls.values, 'w': p.bowler_wickets.values.astype(float)})
        return bat, bowl
    pool = tr.groupby(['match_id', 'innings']).sample(1, random_state=0)
    cb_tr, cw_tr = contrib(pool, pool.match_id.values)
    cb_te, cw_te = contrib(te, te.id.values)
    # previous-season prior: innings-final snapshot per player (max running totals), all train rows (labels unused)
    fb, fw = contrib(tr, tr.match_id.astype(str).values + '|' + tr.innings.astype(str).values)
    prev = {k: c.groupby(['pid', 'season', 'm'])[['r', 'b', 'w']].max().groupby(level=[0, 1]).sum() for k, c in (('bat', fb), ('bowl', fw))}
    lg_rpb = {'bat': tr.batter_runs.sum() / tr.batter_balls.sum(), 'bowl': tr.bowler_runs.sum() / tr.bowler_balls.sum()}
    lg_wpb = tr.bowler_wickets.sum() / tr.bowler_balls.sum()

    def feats(X, d, contribs, who, col, cat_rpb, cat_wpb):
        c = contribs; tot = c.groupby(['pid', 'season'])[['r', 'b', 'w']].sum(); per = c.groupby(['pid', 'season', 'm'])[['r', 'b', 'w']].sum()
        key = pd.MultiIndex.from_arrays([d[col].values, d.season.values])
        mkey = pd.MultiIndex.from_arrays([d[col].values, d.season.values, d['_m'].values])
        T = tot.reindex(key).fillna(0).values - per.reindex(mkey).fillna(0).values      # other matches only
        pv = prev[who].reindex(pd.MultiIndex.from_arrays([d[col].values, d.season.values - 1])).fillna(0).values
        car_r = np.where(np.isnan(cat_rpb), lg_rpb[who], cat_rpb); car_w = np.where(np.isnan(cat_wpb), lg_wpb, cat_wpb)
        pr_r = (pv[:, 0] + 60 * car_r) / (pv[:, 1] + 60); pr_w = (pv[:, 2] + 60 * car_w) / (pv[:, 1] + 60)
        rpb = (T[:, 0] + FORM_M * pr_r) / (T[:, 1] + FORM_M); wpb = (T[:, 2] + FORM_M * pr_w) / (T[:, 1] + FORM_M)
        X = X.copy(); pre = f'form_{who if col != "non_striker_id" else "ns"}'
        if who == 'bat':
            X[f'{pre}_sr'] = 100 * rpb; X[f'{pre}_prior_sr'] = 100 * pr_r; X[f'{pre}_delta_sr'] = 100 * (rpb - pr_r)
        else:
            X[f'{pre}_econ'] = 6 * rpb; X[f'{pre}_prior_econ'] = 6 * pr_r; X[f'{pre}_delta_econ'] = 6 * (rpb - pr_r)
            X[f'{pre}_wpb'] = 100 * wpb; X[f'{pre}_delta_wpb'] = 100 * (wpb - pr_w)
        return X
    out = []
    for X, d, (cb, cw) in ((X_all, tr.assign(_m=tr.match_id.values), (cb_tr, cw_tr)), (X_te, te.assign(_m=te.id.values), (cb_te, cw_te))):
        P = {c: pl.reindex(d[c]) for c in ('batter_id', 'non_striker_id', 'bowler_id')}
        X = feats(X, d, cb, 'bat', 'batter_id', P['batter_id'].career_strike_rate.values / 100, np.full(len(d), np.nan))
        if not A.no_ns:
            X = feats(X, d, cb, 'bat', 'non_striker_id', P['non_striker_id'].career_strike_rate.values / 100, np.full(len(d), np.nan))
        X = feats(X, d, cw, 'bowl', 'bowler_id', P['bowler_id'].career_economy.values / 6, 1 / P['bowler_id'].career_bowl_sr.values)
        out.append(X)
    return out


def d8(d):
    """D8 from scripts/cloud_v2s.py: season form, leave-one-match-out (test: pass match_id = id, each row its own match).
    One fix: the bowler economy prior was (6r + 20*ce)/(b + 120), i.e. ce/6 for a bowler with no balls; now (6r + 120*ce)/(b + 120)."""
    out = pd.DataFrame(index=d.index)
    cols = ['season', 'match_id', 'innings', 'p', 'r', 'b']
    bat = pd.concat([d[['season', 'match_id', 'innings', 'batter_id', 'batter_runs', 'batter_balls']].set_axis(cols, axis=1),
                     d[['season', 'match_id', 'innings', 'non_striker_id', 'non_striker_runs', 'non_striker_balls']].set_axis(cols, axis=1)])
    bm = bat.groupby(['season', 'match_id', 'p']).agg(r=('r', 'max'), b=('b', 'max')).reset_index()   # latest state seen in that match
    bs = bm.groupby(['season', 'p'])[['r', 'b']].sum()
    bw = d.groupby(['season', 'match_id', 'bowler_id']).agg(r=('bowler_runs', 'max'), b=('bowler_balls', 'max'), k=('bowler_wickets', 'max')).reset_index()
    ws = bw.groupby(['season', 'bowler_id'])[['r', 'b', 'k']].sum()

    def loo_bat(pcol):
        own = bm.set_index(['season', 'match_id', 'p']).reindex(pd.MultiIndex.from_arrays([d.season, d.match_id, d[pcol]])).fillna(0).values
        tot = bs.reindex(pd.MultiIndex.from_arrays([d.season, d[pcol]])).fillna(0).values
        return tot - own
    for who, pcol in [('bat', 'batter_id'), ('ns', 'non_striker_id')]:
        if who == 'ns' and A.no_ns: continue
        rb = loo_bat(pcol); car = pl.career_strike_rate.reindex(d[pcol]).fillna(125).values
        out[f'f_{who}_sr'] = (100 * rb[:, 0] + 100 * car) / (rb[:, 1] + 100)
        out[f'f_{who}_b'] = rb[:, 1]; out[f'f_{who}_sr_vs_car'] = out[f'f_{who}_sr'] - car
    own = bw.set_index(['season', 'match_id', 'bowler_id']).reindex(pd.MultiIndex.from_arrays([d.season, d.match_id, d.bowler_id])).fillna(0).values
    tot = ws.reindex(pd.MultiIndex.from_arrays([d.season, d.bowler_id])).fillna(0).values; rbk = tot - own
    ce = pl.career_economy.reindex(d.bowler_id).fillna(8.5).values; cs = pl.career_bowl_sr.reindex(d.bowler_id).fillna(20).values
    out['f_bowl_econ'] = (6 * rbk[:, 0] + ce * 120) / (rbk[:, 1] + 120)
    out['f_bowl_wkpb'] = (rbk[:, 2] + 120 / cs) / (rbk[:, 1] + 120)
    out['f_bowl_b'] = rbk[:, 1]; out['f_bowl_econ_vs_car'] = out.f_bowl_econ - ce
    return out


L1_TOK = {'.': 0, '1': 1, '2': 2, '3': 2, '4': 3, '6': 4, 'W': 5, 'wd': 6, 'nb': 6}
L1_K_BALLS, L1_K_TOK = 60, 30


def lever1_pool(d, match):
    """Per-row contributions from pool rows: batter (striker and non-striker) runs/balls, bowler runs/balls/wickets and
    this_over token counts (dot,1,2,4,6,W,extra)."""
    bat = pd.concat([pd.DataFrame({'p': d.batter_id.values, 'm': match, 'r': d.batter_runs.values, 'b': d.batter_balls.values}),
                     pd.DataFrame({'p': d.non_striker_id.values, 'm': match, 'r': d.non_striker_runs.values, 'b': d.non_striker_balls.values})])
    toks = d.this_over.fillna('').str.split()
    tk = np.zeros((len(d), 7))
    for i, z in enumerate(toks.values):
        for t in z:
            if t in L1_TOK: tk[i, L1_TOK[t]] += 1
    bowl = pd.DataFrame(tk, columns=[f't{j}' for j in range(7)])
    bowl['p'], bowl['m'] = d.bowler_id.values, match
    bowl['r'], bowl['b'], bowl['k'] = d.bowler_runs.values, d.bowler_balls.values, d.bowler_wickets.values
    return bat, bowl


def lever1_feats(d, match, bat, bowl, g_tok):
    """Leave-own-match-out rates for the rows d, shrunk to career/global priors. Rates only (no counts)."""
    out = pd.DataFrame(index=d.index)
    def loo(tab, pcol, cols):
        tot = tab.groupby('p')[cols].sum(); per = tab.groupby(['p', 'm'])[cols].sum()
        T = tot.reindex(d[pcol].values).fillna(0).values
        O = per.reindex(pd.MultiIndex.from_arrays([d[pcol].values, match])).fillna(0).values
        return T - O
    bcnt = bat.assign(n=1.0)
    for who, pcol in (('bat', 'batter_id'), ('ns', 'non_striker_id')):
        if who == 'ns' and A.no_ns: continue
        R = loo(bcnt, pcol, ['r', 'b', 'n']); car = pl.career_strike_rate.reindex(d[pcol]).fillna(125).values / 100
        out[f'l1_{who}_sr'] = 100 * (R[:, 0] + L1_K_BALLS * car) / (R[:, 1] + L1_K_BALLS)
        out[f'l1_{who}_sr_vs_car'] = out[f'l1_{who}_sr'] - 100 * car
        out[f'l1_{who}_mean_balls'] = (R[:, 1] + 10 * 8.0) / (R[:, 2] + 10)        # survival proxy, shrunk to 8 balls
    tc = [f't{j}' for j in range(7)]
    R = loo(bowl, 'bowler_id', ['r', 'b', 'k'] + tc)
    ce = pl.career_economy.reindex(d.bowler_id).fillna(8.5).values; cs = pl.career_bowl_sr.reindex(d.bowler_id).fillna(20).values
    out['l1_bowl_econ'] = 6 * (R[:, 0] + L1_K_BALLS * ce / 6) / (R[:, 1] + L1_K_BALLS)
    out['l1_bowl_econ_vs_car'] = out.l1_bowl_econ - ce
    out['l1_bowl_wpb'] = 100 * (R[:, 2] + L1_K_BALLS / cs) / (R[:, 1] + L1_K_BALLS)
    ntok = R[:, 3:].sum(1)
    for j, nm in enumerate(['dot', 'one', 'two', 'four', 'six', 'wkt', 'extra']):
        out[f'l1_bowl_tok_{nm}'] = (R[:, 3 + j] + L1_K_TOK * g_tok[j]) / (ntok + L1_K_TOK)
    return out


def add_lever1(X_all, X_te):
    """Lever 1: each train season S uses a 30,000-row sample of season S (seed S) as its pool, own match left out;
    test uses all 30,000 test rows (each its own match, so only the row itself is left out)."""
    feats_tr, med = [], {}
    for S in sorted(tr.season.unique()):
        dS = tr[tr.season == S]; pool = dS.sample(min(30000, len(dS)), random_state=int(S))
        bat, bowl = lever1_pool(pool, pool.match_id.values)
        g = bowl[[f't{j}' for j in range(7)]].sum().values; g = g / g.sum()
        feats_tr.append(lever1_feats(dS, dS.match_id.values, bat, bowl, g))
        med[S] = (int(bat.groupby('p').size().median()), int(bowl.groupby('p').size().median()))
    F = pd.concat(feats_tr).loc[tr.index]
    tb, tw = lever1_pool(te, te.id.values)
    g = tw[[f't{j}' for j in range(7)]].sum().values; g = g / g.sum()
    Ft = lever1_feats(te, te.id.values, tb, tw, g)
    med['test'] = (int(tb.groupby('p').size().median()), int(tw.groupby('p').size().median()))
    print('lever1 median pool rows per player (batter incl. non-striker, bowler):', med, flush=True)
    v = F[(tr.season == 2025).values]; q = [.01, .5, .99]
    pd.DataFrame({c: list(v[c].quantile(q).round(3)) + list(Ft[c].quantile(q).round(3)) for c in F.columns},
                 index=['val25_p1', 'val25_med', 'val25_p99', 'test_p1', 'test_med', 'test_p99']).T.to_csv(os.path.join(A.runs, 'lever1_drift.csv'))
    return pd.concat([X_all, F.set_index(X_all.index)], axis=1), pd.concat([X_te, Ft.set_index(X_te.index)], axis=1)


def add_captain(X, d, bat, bowl):
    X = X.copy()
    for tab, col in [(bat, 'batter_id'), (bowl, 'bowler_id')]:
        T = tab.reindex(d[col].values)
        for c in tab.columns: X[c] = T[c].values
    return X


# ---- target encoding (death-over history), unseen -> NaN so the model falls back to career stats
def _press(d):
    rrr = (d.target - d.score) * 6 / d.balls_remaining.clip(lower=1)
    return np.where(d.innings == 1, 'i1', pd.cut(rrr, [-np.inf, 9, 12, 15, np.inf], labels=['lt9', '9_12', '12_15', 'gt15']).astype(str))


TE_EXTRA = {   # PLAN.md E3 groups a-f
    'a': lambda d, X: {'bowl_x_prev': d.bowler_id + '|' + X.prev_ball, 'type_x_prev': X.bowl_type + '|' + X.prev_ball},
    'b': lambda d, X: {'bat_x_press': d.batter_id + '|' + _press(d)},
    'c': lambda d, X: {'bat_x_bb': d.batter_id + '|' + pd.cut(d.batter_balls, [-1, 2, 10, 1e9], labels=['0_2', '3_10', '11p']).astype(str)},
    'd': lambda d, X: {'bat_x_bowl': d.batter_id + '|' + d.bowler_id},        # NaN when the pair has < 12 past balls
    'e': lambda d, X: {'bowl_x_pitch': d.bowler_id + '|' + d.pitch, 'bowl_x_dew': d.bowler_id + '|' + d.dew.astype(str),
                       'bat_x_pitch': d.batter_id + '|' + d.pitch},
    'f': lambda d, X: {'bat_team': d.batting_team, 'bowl_team': d.bowling_team, 'venue': d.venue_id},
}


def te_keys(d, X):
    k = {'bat': d.batter_id, 'bowl': d.bowler_id,
         'bat_x_type': d.batter_id + '|' + X.bowl_type,
         'bowl_x_hand': d.bowler_id + '|' + X.bat_hand.astype(str),
         'bowl_x_field': d.bowler_id + '|' + d.field_plan}
    for g in filter(None, A.te_extra.split(',')): k.update(TE_EXTRA[g](d, X))
    return k


def te_fit(k, y, w, prior, m):
    oh = pd.DataFrame(np.eye(7)[y] * w[:, None], index=k.values)
    s = oh.groupby(level=0).sum(); n = pd.Series(w, index=k.values).groupby(level=0).sum()
    enc = (s.values + m * prior) / (n.values[:, None] + m)
    return pd.DataFrame(enc, index=s.index), n


def te_apply(tab, n, k):
    return tab.reindex(k.values).values, n.reindex(k.values).fillna(0).values


def add_te(Xfit, dfit, Xapps, dapps, m):
    """OOF encodings for fit rows (5 folds by match), full-fit encodings for apply rows."""
    y = dfit.y.values; prior = np.bincount(y, minlength=7) / len(y)
    age = dfit.season.max() - dfit.season.values
    w = (pd.Series(dfit.season.values + (2025 - A.fold)).map({2022: .5, 2023: .75, 2024: 1.0, 2025: 2.0}).fillna(.5).values
         if A.te_recency else A.decay ** age)  #                                  # D4: older seasons count less (1.0 = flat, v1)
    kf, kas = te_keys(dfit, Xfit), [te_keys(d, X) for d, X in zip(dapps, Xapps)]
    Xfit = Xfit.copy(); Xapps = [X.copy() for X in Xapps]

    def enc_of(name, w):
        enc = np.full((len(dfit), 7), np.nan); cnt = np.zeros(len(dfit))
        ss = dfit.season.values
        splits = ([(np.where(ss < S)[0], np.where(ss == S)[0]) for S in np.unique(ss) if (ss < S).any()] if A.te_expand
                  else GroupKFold(5).split(dfit, groups=dfit.match_id))
        for a, b in splits:
            tab, n = te_fit(kf[name].iloc[a], y[a], w[a], prior, m)
            enc[b], cnt[b] = te_apply(tab, n, kf[name].iloc[b])
        tab, n = te_fit(kf[name], y, w, prior, m)
        return enc, cnt, [te_apply(tab, n, ka[name]) for ka in kas]

    for name in kf:
        enc, cnt, apps = enc_of(name, w)
        if name == 'bat_x_bowl':
            enc[cnt < 12] = np.nan; apps = [(np.where((c2 < 12)[:, None], np.nan, e), c2) for e, c2 in apps]
        Xfit[f'te_{name}_n'] = cnt
        for j, c in enumerate(L): Xfit[f'te_{name}_{c}'] = enc[:, j]
        for X, (e, c2) in zip(Xapps, apps):
            X[f'te_{name}_n'] = c2
            for j, c in enumerate(L): X[f'te_{name}_{c}'] = e[:, j]
    if A.trend:   # D4: latest fit season only, minus all seasons (NaN when no latest-season balls)
        for name in ['bat', 'bowl']:
            enc, cnt, apps = enc_of(name, (age == 0).astype(float))
            enc[cnt == 0] = np.nan
            for j, c in enumerate(L): Xfit[f'trend_{name}_{c}'] = enc[:, j] - Xfit[f'te_{name}_{c}'].values
            for X, (e, c2) in zip(Xapps, apps):
                e = e.copy(); e[c2 == 0] = np.nan
                for j, c in enumerate(L): X[f'trend_{name}_{c}'] = e[:, j] - X[f'te_{name}_{c}'].values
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


def to_cat(X, cats, cref):
    X = X.copy()
    for c in cats:
        X[c] = pd.Categorical(X[c].astype(str), categories=cref[c])
    return X


PARAMS = dict(objective='multiclass', num_class=7, learning_rate=0.04, num_leaves=63, min_child_samples=200,
              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, cat_smooth=30,
              verbose=-1, num_threads=4)
for kv in A.set:
    k, v = kv.split('=', 1)
    try: v = ast.literal_eval(v)
    except Exception: pass
    PARAMS[k] = v
if A.seed is not None: PARAMS['seed'] = A.seed


def sample_w(d, score=False):
    freq = np.bincount(d.y, minlength=7) / len(d)
    cw = np.ones(7) if A.no_classw else freq ** -A.classw_power
    w = cw[d.y.values] * (1.0 if A.no_matchw else (d.w_score if score else d.w_match).values)
    if A.drop_first and not score: w = w * (d.season.values != d.season.min())
    return w


# ---- features (cached per feature config; model params and weights do not change them)
fkey = dict(te=not A.no_te, m=A.te_m, ns=not A.no_ns, cap=A.captain, v=1)
if A.fold != 2025: fkey['fold'] = A.fold
if A.max_rows: fkey['rows'] = A.max_rows
if A.form: fkey['form'] = 1
if A.d8: fkey['d8'] = 2
if A.te_extra: fkey['te_extra'] = ','.join(sorted(A.te_extra.split(',')))
if A.state: fkey['state'] = 1
if A.no_weather: fkey['no_weather'] = 1
if A.cap_mirror and not A.w_match: fkey['samp'] = 'innings'
if A.decay != 1.0: fkey['decay'] = A.decay
if A.te_recency: fkey['te_recency'] = 1
if A.lever1: fkey['lever1'] = 1
if A.trend: fkey['trend'] = 1
if A.spec: fkey['spec'] = 1
if A.eb: fkey['eb'] = A.eb_m
if A.eb2: fkey['eb2'] = 1
if A.inseason: fkey['inseason'] = 1
if A.te_expand: fkey['te_expand'] = 1
if A.cap_mirror: A.captain = True; fkey['cap'] = f'usage1_seed{A.cap_pool_seed}'
elif A.captain: fkey['cap'] = f'usage1_seed{A.cap_pool_seed}'
if A.resid or A.resid_only: fkey['resid'] = 'only' if A.resid_only else 'add'
fhash = hashlib.md5(json.dumps(fkey, sort_keys=True).encode()).hexdigest()[:10]
CATS_USE = [c for c in CATS if not (A.no_ns and c.startswith('ns_'))]


def add_resid_feats(Xf, df, Xa, da):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import resid
    Xf, (Xa,) = resid.add_resid(Xf, df, [Xa], [da], CATS_USE, A.te_m)
    if A.resid_only:
        drop = [f'te_{k}_{c}' for k in ['bat', 'bowl', 'bat_x_type', 'bowl_x_field'] for c in L]
        Xf, Xa = Xf.drop(columns=drop), Xa.drop(columns=drop)
    return Xf, (Xa,)


def add_eb_feats(Xf, df, Xa, da):
    assert not A.no_te, '--eb needs target encodings'
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if A.eb2:
        import eb2; Xf, (Xa,) = eb2.add_eb2(Xf, df, [Xa], [da], pl, A.eb_m, expand=A.te_expand, inseason=A.inseason, lock=frozenset(LOCK))
    elif A.te_expand:
        import eb_exp; Xf, (Xa,) = eb_exp.add_eb_exp(Xf, df, [Xa], [da], A.eb_m)
    else:
        import eb; Xf, (Xa,) = eb.add_eb(Xf, df, [Xa], [da], A.eb_m)
    return Xf, (Xa,)


def add_spec(Xf, df, Xa):
    """D6: binary LightGBM specialists for extra and double; out-of-fold (by match) on fit rows, full fit for apply rows."""
    P = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_child_samples=400, feature_fraction=0.7,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, cat_smooth=30, verbose=-1, num_threads=4, seed=0)
    cols = list(Xf.columns); Xf, Xa = Xf.copy(), Xa.copy(); new_f, new_a = {}, {}
    for cls in ['extra', 'double']:
        yb = (df.y.values == IDX[cls]).astype(int); w = df.w_match.values; oof = np.zeros(len(df))
        for a, b in GroupKFold(5).split(Xf, groups=df.match_id):
            oof[b] = lgb.train(P, lgb.Dataset(Xf[cols].iloc[a], yb[a], weight=w[a]), 300).predict(Xf[cols].iloc[b])
        new_f[f'spec_{cls}'] = oof
        new_a[f'spec_{cls}'] = lgb.train(P, lgb.Dataset(Xf[cols], yb, weight=w), 300).predict(Xa[cols])
    for k in new_f: Xf[k], Xa[k] = new_f[k], new_a[k]
    return Xf, Xa


def dump_atomic(obj, path):
    tmp = f'{path}.{os.getpid()}.tmp'
    with open(tmp, 'wb') as f: pickle.dump(obj, f)
    try: os.replace(tmp, path)
    except OSError: os.remove(tmp)   # another process wrote it first


def build(final):
    path = os.path.join(CACHE, f'{fhash}_{"final" if final else "val"}.pkl')
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    base_path = os.path.join(CACHE, f'base_rows{A.max_rows}.pkl' if A.max_rows else 'base.pkl')
    if os.path.exists(base_path): X_all, X_te = pickle.load(open(base_path, 'rb'))
    else:
        X_all, X_te = base(tr), base(te); dump_atomic((X_all, X_te), base_path)
    if A.no_ns:
        NS = [c for c in X_all.columns if c.startswith('ns_') or c.startswith('non_striker')]
        X_all, X_te = X_all.drop(columns=NS), X_te.drop(columns=NS)
    if A.captain:
        # Usage pool (labels unused): fit-season rows for players with fit history;
        # one-ball-per-match new-season rows ONLY for cold players.
        # Validation: fit = seasons < fold, new = fold season minus lockbox (Bug 6),
        # sampled one ball per match with --cap-pool-seed. Final: fit = all train
        # seasons, new = test.csv (already one ball per match, all rows).
        if final:
            fit_pool, new_pool = tr, te
        else:
            vs = tr[(tr.season == A.fold) & (~tr.match_id.isin(LOCK))]
            new_pool = (vs.groupby('match_id').sample(1, random_state=A.cap_pool_seed)
                        if A.w_match else test_like(vs, seed=A.cap_pool_seed))
            fit_pool = tr[tr.season < A.fold]
        bat, bowl = captain_tables(fit_pool, new_pool)
        if A.cap_mirror: bat, bowl = bat.drop(columns='cap_bat_n'), bowl.drop(columns='cap_bowl_n')
        X_all, X_te = add_captain(X_all, tr, bat, bowl), add_captain(X_te, te, bat, bowl)
    if A.state: X_all, X_te = add_state(X_all, tr), add_state(X_te, te)
    if A.form: X_all, X_te = add_form(X_all, X_te)
    if A.lever1: X_all, X_te = add_lever1(X_all, X_te)
    if A.d8:
        X_all = pd.concat([X_all, d8(tr).set_index(X_all.index)], axis=1)
        X_te = pd.concat([X_te, d8(te.assign(match_id=te.id)).set_index(X_te.index)], axis=1)
    if A.no_weather: X_all, X_te = X_all.drop(columns=['temperature_c', 'humidity']), X_te.drop(columns=['temperature_c', 'humidity'])
    cref = {c: sorted(set(X_all[c].astype(str)) | set(X_te[c].astype(str))) for c in CATS_USE}
    if not final:
        fit, val = (tr.season < A.fold).values, (tr.season == A.fold).values
        Xf, Xv = X_all[fit], X_all[val]
        if not A.no_te: Xf, (Xv,) = add_te(Xf, tr[fit], [Xv], [tr[val]], A.te_m)
        if A.eb: Xf, (Xv,) = add_eb_feats(Xf, tr[fit], Xv, tr[val])
        if A.resid or A.resid_only: Xf, (Xv,) = add_resid_feats(Xf, tr[fit], Xv, tr[val])
        res = (to_cat(Xf, CATS_USE, cref), to_cat(Xv, CATS_USE, cref))
        if A.spec: res = add_spec(res[0], tr[fit], res[1])
    else:
        Xa, Xt = X_all, X_te
        if not A.no_te: Xa, (Xt,) = add_te(Xa, tr, [Xt], [te], A.te_m)
        if A.eb: Xa, (Xt,) = add_eb_feats(Xa, tr, Xt, te)
        if A.resid or A.resid_only: Xa, (Xt,) = add_resid_feats(Xa, tr, Xt, te)
        res = (to_cat(Xa, CATS_USE, cref), to_cat(Xt, CATS_USE, cref))
        if A.spec: res = add_spec(res[0], tr, res[1])
    dump_atomic(res, path)
    try:
        ip = os.path.join(CACHE, 'index.json'); idx = json.load(open(ip)) if os.path.exists(ip) else {}
        idx[fhash] = fkey; json.dump(idx, open(ip, 'w'), indent=1, sort_keys=True)
    except Exception: pass
    return res


# ---------------- validation: fit seasons < fold -> fold season, lockbox matches held out (2025 only)
# LOCK loaded at startup (also used to exclude lockbox matches from the captain pool).
fit, vseason = (tr.season < A.fold).values, (tr.season == A.fold).values
lock = vseason & tr.match_id.isin(LOCK).values; val = vseason & ~lock
Xf, Xv_all = build(False)           # Xv_all = every row of the fold season, in tr order
inlock = lock[vseason]; Xv, Xl = Xv_all[~inlock], Xv_all[inlock]
def fit_model(X, y, w, n_iter=None, Xval=None, yval=None, wval=None):
    """Returns (predict_fn, n_trees, gain importance). n_iter None = early stopping on (Xval, yval)."""
    if A.model == 'lgb':
        if n_iter is None:
            b = lgb.train(PARAMS, lgb.Dataset(X, y, weight=w), A.max_rounds, valid_sets=[lgb.Dataset(Xval, yval, weight=wval)],
                          callbacks=[lgb.early_stopping(A.es, verbose=False)])
            return (lambda Z: b.predict(Z, num_iteration=b.best_iteration)), b.best_iteration, \
                pd.Series(b.feature_importance('gain'), index=X.columns)
        b = lgb.train(PARAMS, lgb.Dataset(X, y, weight=w), n_iter); return b.predict, n_iter, None
    from catboost import CatBoostClassifier, Pool
    prep = lambda Z: Z.assign(**{c: Z[c].astype(str) for c in CATS_USE})
    cp = dict(loss_function='MultiClass', task_type='GPU', depth=8, learning_rate=0.08, l2_leaf_reg=5,
              random_seed=A.seed or 0, verbose=0, border_count=128)
    if n_iter is None:
        mdl = CatBoostClassifier(iterations=4000, od_type='Iter', od_wait=A.es, use_best_model=True, **cp)
        mdl.fit(Pool(prep(X), y, cat_features=CATS_USE, weight=w), eval_set=Pool(prep(Xval), yval, cat_features=CATS_USE, weight=wval))
        n_iter = mdl.get_best_iteration() + 1
    else:
        mdl = CatBoostClassifier(iterations=n_iter, **cp); mdl.fit(Pool(prep(X), y, cat_features=CATS_USE, weight=w))
    return (lambda Z: mdl.predict_proba(prep(Z))), n_iter, pd.Series(mdl.get_feature_importance(), index=X.columns)


pred, best_iter, imp = fit_model(Xf, tr.y[fit].values, sample_w(tr[fit]), None, Xv, tr.y[val].values, sample_w(tr[val], score=True))
Pv = pred(Xv); yv = tr.y[val].values; wv = tr.w_score[val].values
raw = macro_f1(yv, Pv.argmax(1), wv)[0]
seen_bat, seen_bowl = set(tr.batter_id[fit]), set(tr.bowler_id[fit])
cold = (~tr.batter_id[val].isin(seen_bat) | ~tr.bowler_id[val].isin(seen_bowl)).values
mids = tr.match_id[val].values; um = np.unique(mids); rng = np.random.default_rng(0)
half = set(rng.choice(um, len(um) // 2, replace=False)); h = np.array([m in half for m in mids])
honest, honest_cold = [], []
for H in (h, ~h):
    mu, _ = tune(Pv[H], yv[H], wv[H])
    honest.append(macro_f1(yv[~H], (Pv[~H] * mu).argmax(1), wv[~H])[0])
    C = ~H & cold; honest_cold.append(macro_f1(yv[C], (Pv[C] * mu).argmax(1), wv[C])[0])
mult, tuned_in = tune(Pv, yv, wv)
_, per = macro_f1(yv, (Pv * mult).argmax(1), wv)
res = dict(exp_id=A.exp_id, change=A.change, honest=float(np.mean(honest)), honest_cold=float(np.mean(honest_cold)),
           insample=float(tuned_in), raw=float(raw), per_class=dict(zip(L, map(float, per))), mult=mult.tolist(),
           best_iter=int(best_iter), cold_share=float(cold.mean()), params=PARAMS, args=vars(A), fold=A.fold,
           protocol='lockbox_v1')
print(f'[{A.exp_id}] honest {res["honest"]:.4f} | cold {res["honest_cold"]:.4f} | in-sample {tuned_in:.4f} | argmax {raw:.4f} '
      f'| best_iter {best_iter} [{time.time()-t0:.0f}s]', flush=True)
print('per-class F1:', {k: round(v, 3) for k, v in res['per_class'].items()})
print('top gain:', ', '.join(imp.sort_values(ascending=False).index[:20]))
np.save(f'{OUT}/val_probs.npy', Pv); np.save(f'{OUT}/val_rows.npy', np.flatnonzero(val))
np.save(f'{OUT}/val_ids.npy', tr.id.values[val].astype(str))
if len(Xl) and A.lockbox_predict:  # only in the final confirmation phase, never scored here
    np.save(f'{OUT}/lock_probs.npy', pred(Xl)); np.save(f'{OUT}/lock_rows.npy', np.flatnonzero(lock))
    np.save(f'{OUT}/lock_ids.npy', tr.id.values[lock].astype(str))

# ---------------- mock test (E8): built exactly like the final pipeline, one fold earlier.
# Train on 2022-24 for best_iter*1.1 trees (no early stopping); predict one random ball per
# non-lockbox 2025 match, sampled with --mock-seed (default 2) and row-disjoint from the
# captain pool sample (--cap-pool-seed, default 1) -- Bug 7 fix. Labels unused here.
if A.final or A.mock:
    assert A.fold == 2025
    vs = tr[vseason & ~lock]
    pool_one = (vs.groupby('match_id').sample(1, random_state=A.cap_pool_seed)
                if A.w_match else test_like(vs, seed=A.cap_pool_seed))
    one = mock_sample(vs, set(pool_one.id), seed=A.mock_seed)
    pm, _, _ = fit_model(Xf, tr.y[fit].values, sample_w(tr[fit]), int(best_iter * 1.1))
    np.save(f'{OUT}/mock_probs.npy', pm(Xv_all.loc[one.index])); np.save(f'{OUT}/mock_rows.npy', one.index.values)
    np.save(f'{OUT}/mock_ids.npy', one.id.values.astype(str)); np.save(f'{OUT}/pool_ids.npy', pool_one.id.values.astype(str))
    print(f'[{A.exp_id}] mock test: {len(one)} balls predicted (seed {A.mock_seed}, disjoint from pool seed {A.cap_pool_seed})', flush=True)

# ---------------- final: retrain on 2022-25
if A.final:
    assert A.fold == 2025
    Xa, Xt = build(True)
    n_iter = int(best_iter * 1.1)
    pf, _, _ = fit_model(Xa, tr.y.values, sample_w(tr), n_iter)
    Pt = pf(Xt); np.save(f'{OUT}/test_probs.npy', Pt); np.save(f'{OUT}/test_ids.npy', te.id.values.astype(str))
    sub = pd.DataFrame({'id': te.id, 'label': [L[i] for i in (Pt * np.round(mult, 3)).argmax(1)]})  # 3dp, as notebook/solution
    assert len(sub) == len(te) and sub.label.isin(L).all()
    sub.to_csv(f'{OUT}/submission.csv', index=False)
    res['test_mix'] = sub.label.value_counts(normalize=True).round(3).to_dict()
    print(f'[{A.exp_id}] wrote {OUT}/submission.csv mix:', res['test_mix'])

res['runtime_s'] = round(time.time() - t0)
json.dump(res, open(f'{OUT}/result.json', 'w'), indent=1, default=str)
new = not os.path.exists(A.log)
with open(A.log, 'a', newline='') as f:
    w = csv.writer(f)
    if new:
        w.writerow(['time', 'exp_id', 'change', 'honest_f1', 'cold_f1', 'insample_f1'] + [f'f1_{c}' for c in L] +
                   ['best_iter', 'runtime_s', 'kept', 'note'])
    w.writerow([time.strftime('%Y-%m-%d %H:%M'), A.exp_id, A.change + f' [fold {A.fold}, lockbox out]', f'{res["honest"]:.4f}', f'{res["honest_cold"]:.4f}',
                f'{tuned_in:.4f}'] + [f'{v:.3f}' for v in per] + [best_iter, res['runtime_s'], '', A.note])
