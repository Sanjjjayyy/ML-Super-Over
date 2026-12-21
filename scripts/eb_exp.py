"""d3_eb empirical-Bayes encodings, time-respecting (21 Dec, FINDING_COLDSTART): fit rows of season s get the prior model
and player counts from seasons < s only, so debut-season rows carry the prior alone, exactly like new players in test.
Rows of the first fit season (no history): prior fitted out-of-fold by match within that season, counts zero.
Apply rows (val/test): prior and counts from all fit seasons (unchanged)."""
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from eb import SPEC, L, profiles, fit_prior, enc


def add_eb_exp(Xfit, dfit, Xapps, dapps, m=40, log=print):
    y = dfit.y.values; ss = dfit.season.values
    Xfit = Xfit.copy(); Xapps = [X.copy() for X in Xapps]
    for who, (idc, *_r) in SPEC.items():
        F = profiles([Xfit] + Xapps, [dfit] + list(dapps), who)
        k = dfit[idc]; e = np.zeros((len(y), 7))
        for S in np.unique(ss):
            b = np.where(ss == S)[0]; a = np.where(ss < S)[0]
            if len(a):
                prior, s, n = fit_prior(F, k.iloc[a], y[a]); e[b] = enc(prior, s, n, k.iloc[b], m)
            else:
                for fa, fb in GroupKFold(5).split(b, groups=dfit.match_id.values[b]):
                    prior, s, n = fit_prior(F, k.iloc[b[fa]], y[b[fa]]); e[b[fb]] = prior.reindex(k.iloc[b[fb]].values).values
        prior, s, n = fit_prior(F, k, y)
        log(f'  [EBX] {who}: expanding-window EB encodings')
        for j, c in enumerate(L): Xfit[f'te_{who}_{c}'] = e[:, j]
        for X, d in zip(Xapps, dapps):
            ea = enc(prior, s, n, d[idc], m)
            for j, c in enumerate(L): X[f'te_{who}_{c}'] = ea[:, j]
    return Xfit, Xapps
