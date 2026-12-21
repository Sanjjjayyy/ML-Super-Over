"""Feature engineering.

base_features: match situation, the over so far, venue and player profiles (all known before the ball).
season_form:   each player's current-season form from the running scores in OTHER matches
               (label-free; leave-one-match-out, so a row never sees its own match).
"""
import numpy as np
import pandas as pd

CATEGORICAL = ["prev_ball", "prev2", "pitch", "field_plan", "league", "bat_role", "ns_role", "bowl_role",
               "bat_hand", "ns_hand", "bowl_style", "bowl_type", "hand_x_type"]

_TOKEN = {".": "dot", "1": "one", "2": "two", "3": "two", "4": "four", "6": "six", "W": "wkt", "wd": "wd", "nb": "wd"}
_RUNS = {".": 0, "1": 1, "2": 2, "3": 3, "4": 4, "6": 6, "W": 0, "wd": 1, "nb": 1}
_RAW = ["season", "innings", "over", "ball", "delivery", "score", "wickets", "balls_remaining", "batter_runs",
        "batter_balls", "non_striker_runs", "non_striker_balls", "bowler_balls", "bowler_runs", "bowler_wickets",
        "fielders_out", "dew", "temperature_c", "humidity"]


def _pace_or_spin(style):
    s = str(style)
    return "spin" if "spin" in s else ("none" if s in ("none", "nan") else "pace")


def base_features(d, players, venues):
    X = d[_RAW].copy()
    # match situation
    X["need"] = d.target - d.score
    X["rrr"] = X.need * 6 / d.balls_remaining.clip(lower=1)
    X["crr"] = d.score * 6 / (120 - d.balls_remaining).clip(lower=1)
    X["rrr_minus_crr"] = X.rrr - X.crr
    X["need_per_ball"] = X.need / d.balls_remaining.clip(lower=1)
    X["wk_in_hand"] = 10 - d.wickets
    X["bat_sr_today"] = 100 * d.batter_runs / d.batter_balls.replace(0, np.nan)
    X["ns_sr_today"] = 100 * d.non_striker_runs / d.non_striker_balls.replace(0, np.nan)
    X["bowl_econ_today"] = 6 * d.bowler_runs / d.bowler_balls.replace(0, np.nan)
    X["bowler_last_over"] = (d.bowler_balls >= 18).astype(int)
    X["extra_ball"] = (d.delivery > d.ball).astype(int)
    # the over so far
    tokens = d.this_over.fillna("").str.split()
    for t in ["dot", "one", "two", "four", "six", "wkt", "wd"]:
        X[f"ov_{t}"] = tokens.map(lambda z, t=t: sum(_TOKEN.get(x, "?") == t for x in z))
    X["ov_runs"] = tokens.map(lambda z: sum(_RUNS.get(x, 0) for x in z))
    X["ov_bdry"] = X.ov_four + X.ov_six
    X["prev2"] = tokens.map(lambda z: z[-2] if len(z) >= 2 else "NA")
    X["prev_ball"] = d.prev_ball.fillna("START")
    # venue
    for c in ["boundary_m", "altitude_m", "dew_prone"]:
        X["v_" + c] = venues[c].reindex(d.venue_id).values
    # player profiles
    for who, col in [("bat", "batter_id"), ("ns", "non_striker_id"), ("bowl", "bowler_id")]:
        P = players.reindex(d[col])
        X[f"{who}_role"] = P.role.values
        X[f"{who}_age"] = d.season.values - P.born.values
        X[f"{who}_exp"] = d.season.values - P.debut_season.values
        if who == "bowl":
            X["bowl_style"] = P.bowl_style.values
            X["bowl_cecon"] = P.career_economy.values
            X["bowl_cbsr"] = P.career_bowl_sr.values
        else:
            X[f"{who}_hand"] = P.bat_hand.values
            X[f"{who}_csr"] = P.career_strike_rate.values
            X[f"{who}_cavg"] = P.career_bat_avg.values
    X["bowl_type"] = X.bowl_style.map(_pace_or_spin)
    X["hand_x_type"] = X.bat_hand.astype(str) + "_" + X.bowl_type
    for c in ["pitch", "field_plan", "league"]:
        X[c] = d[c].values
    return X


def season_form(d, players, bat_prior_balls=100, bowl_prior_balls=120, seed=0):
    """Current-season form per player from running stats (runs/balls/wickets so far) in his OTHER matches.

    Measured the way test sees it: one random ball per match-innings (a partial-innings snapshot).
    Test rows are already one ball per match. Sums over the season, subtracts the row's own match
    (leave-one-match-out) and shrinks toward career stats. Only rates are returned, never counts:
    the test season has ~25x more matches than a training season, so counts would not transfer."""
    out = pd.DataFrame(index=d.index)
    snap = d.groupby(["match_id", "innings"], group_keys=False).sample(1, random_state=seed)
    cols = ["season", "match_id", "p", "r", "b"]
    bat = pd.concat([
        snap[["season", "match_id", "batter_id", "batter_runs", "batter_balls"]].set_axis(cols, axis=1),
        snap[["season", "match_id", "non_striker_id", "non_striker_runs", "non_striker_balls"]].set_axis(cols, axis=1)])
    per_match = bat.groupby(["season", "match_id", "p"])[["r", "b"]].sum()
    per_season = per_match.groupby(level=["season", "p"]).sum()
    for who, col in [("bat", "batter_id"), ("ns", "non_striker_id")]:
        own = per_match.reindex(pd.MultiIndex.from_arrays([d.season, d.match_id, d[col]])).fillna(0).values
        tot = per_season.reindex(pd.MultiIndex.from_arrays([d.season, d[col]])).fillna(0).values
        runs, balls = (tot - own).T
        career = players.career_strike_rate.reindex(d[col]).fillna(125).values
        out[f"f_{who}_sr"] = (100 * runs + career * bat_prior_balls) / (balls + bat_prior_balls)
        out[f"f_{who}_sr_vs_car"] = out[f"f_{who}_sr"] - career
    bw = snap.groupby(["season", "match_id", "bowler_id"]).agg(
        r=("bowler_runs", "sum"), b=("bowler_balls", "sum"), k=("bowler_wickets", "sum"))
    bw_season = bw.groupby(level=["season", "bowler_id"]).sum()
    own = bw.reindex(pd.MultiIndex.from_arrays([d.season, d.match_id, d.bowler_id])).fillna(0).values
    tot = bw_season.reindex(pd.MultiIndex.from_arrays([d.season, d.bowler_id])).fillna(0).values
    runs, balls, wkts = (tot - own).T
    c_econ = players.career_economy.reindex(d.bowler_id).fillna(8.5).values
    c_sr = players.career_bowl_sr.reindex(d.bowler_id).fillna(20).values
    out["f_bowl_econ"] = (6 * runs + c_econ * bowl_prior_balls) / (balls + bowl_prior_balls)
    out["f_bowl_wkpb"] = (wkts + bowl_prior_balls / c_sr) / (balls + bowl_prior_balls)
    out["f_bowl_econ_vs_car"] = out.f_bowl_econ - c_econ
    return out


def build(d, players, venues):
    # season_form() is kept for reference but not used: with counts removed and the test-style measurement,
    # it did not improve 2025 validation (0.4169 vs 0.4190 without it).
    return base_features(d, players, venues)


def set_categories(X_list, ref_list):
    """Give every categorical column the same category set across frames (train/validation/test)."""
    for c in CATEGORICAL:
        cats = sorted(set().union(*[set(r[c].astype(str)) for r in ref_list]))
        for X in X_list:
            X[c] = pd.Categorical(X[c].astype(str), categories=cats)
    return X_list
