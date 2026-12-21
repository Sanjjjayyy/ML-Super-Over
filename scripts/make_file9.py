"""Reproduce a d3_eb (fixed pool) LightGBM + saved NN2 blend submission from scratch.

  python scripts/make_file9.py --flags "--no-matchw" --out uploads_10am/9_x.csv --runs-dir runs_repro1

Steps: 3 LightGBM seeds with scripts/run_exp_fx.py --final (train 2022-24 -> 2025 val for multipliers and best iteration,
then retrain on 2022-25); average; blend 0.5/0.5 with the saved NN2 probs (kaggle/nn2_ens_*), joined by ids; per-class
multipliers tuned on the blended 2025 validation probs (innings weights, lockbox excluded), rounded to 3 dp; write the
CSV (id,label, test.csv order). Then the test-vs-mock mix check (mock = one ball per non-lockbox 2025 match, true labels):
mean-abs <= 2 pt and no class off by more than 4 pt.
"""
import argparse, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import paired as PT   # noqa: E402

L = PT.L
BASE = ['--cap-mirror', '--eb', '--set', 'deterministic=True', '--set', 'force_col_wise=True', '--set', 'num_threads=4']


def run_finals(flags, runs_dir, tag, seeds=(1, 2, 3)):
    def one(s):
        rid = f'{tag}_fin_s{s}'
        if os.path.exists(f'{runs_dir}/{rid}/test_probs.npy'): return rid
        cmd = [sys.executable, 'scripts/run_exp_fx.py', '--exp-id', rid, '--seed', str(s), '--final', '--runs', runs_dir,
               '--log', f'{runs_dir}/experiments.csv'] + BASE + flags
        os.makedirs(runs_dir, exist_ok=True)
        with open(f'{runs_dir}/{rid}.log', 'w') as f: rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        assert rc == 0, f'{rid} failed, see {runs_dir}/{rid}.log'
        return rid
    with ThreadPoolExecutor(3) as ex: return list(ex.map(one, seeds))


def avg(runs_dir, ids, kind):
    return pd.concat([pd.DataFrame(np.load(f'{runs_dir}/{i}/{kind}_probs.npy'), index=np.load(f'{runs_dir}/{i}/{kind}_ids.npy', allow_pickle=True).astype(str))
                      for i in ids]).groupby(level=0).mean()


def nn(kind):
    f = {'val': 'kaggle/nn2_ens_val', 'test': 'kaggle/nn2_ens_test'}[kind]
    return pd.DataFrame(np.load(f + '.npy'), index=np.load(f + '_ids.npy', allow_pickle=True).astype(str))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--flags', default=''); ap.add_argument('--out', required=True)
    ap.add_argument('--runs-dir', default='runs'); ap.add_argument('--tag', default='f9')
    A = ap.parse_args()
    ids = run_finals(A.flags.split(), A.runs_dir, A.tag)
    tr = pd.read_csv('data/train.csv', usecols=['id', 'match_id', 'innings', 'label'])
    w = 1.0 / tr.groupby(['match_id', 'innings']).id.transform('count'); tr['w'] = w * len(tr) / w.sum()
    tr['y'] = tr.label.map({c: i for i, c in enumerate(L)}); tr = tr.set_index(tr.id.astype(str))
    lock = set(open('lockbox_matches.txt').read().split())
    lv, nv = avg(A.runs_dir, ids, 'val'), nn('val'); common = lv.index.intersection(nv.index)
    common = common[~tr.loc[common, 'match_id'].isin(lock).values]
    bv = 0.5 * lv.loc[common].values + 0.5 * nv.loc[common].values
    mult = np.round(PT.tune(bv, tr.loc[common, 'y'].values, tr.loc[common, 'w'].values), 3)
    te = pd.read_csv('data/test.csv', usecols=['id']); te_ids = te.id.astype(str).values
    lt, nt = avg(A.runs_dir, ids, 'test').loc[te_ids].values, nn('test').loc[te_ids].values
    bt = 0.5 * lt + 0.5 * nt; bt = bt / bt.sum(1, keepdims=True)
    sub = pd.DataFrame({'id': te.id, 'label': [L[i] for i in (bt * mult).argmax(1)]})
    assert len(sub) == 30000 and sub.id.is_unique and sub.label.isin(L).all()
    sub.to_csv(A.out, index=False)
    mock_ids = np.load(f'{A.runs_dir}/{ids[0]}/mock_ids.npy', allow_pickle=True).astype(str)
    mock = tr.loc[mock_ids, 'label'].value_counts(normalize=True).reindex(L).fillna(0) * 100
    test = sub.label.value_counts(normalize=True).reindex(L).fillna(0) * 100
    gap = (test - mock); ok = gap.abs().mean() <= 2 and gap.abs().max() <= 4
    meta = dict(flags=A.flags, runs=ids, mult_3dp=mult.tolist(), test_mix=test.round(2).to_dict(), mock_true_mix=mock.round(2).to_dict(),
                gap_mean_abs=round(float(gap.abs().mean()), 2), gap_max=round(float(gap.abs().max()), 2), mix_ok=bool(ok), mock_n=len(mock_ids))
    json.dump(meta, open(A.out.replace('.csv', '.json'), 'w'), indent=1)
    print(f"wrote {A.out}; mult {mult.tolist()}; mix gap mean-abs {meta['gap_mean_abs']} max {meta['gap_max']} -> {'OK' if ok else 'FAIL'}")


if __name__ == '__main__':
    main()
