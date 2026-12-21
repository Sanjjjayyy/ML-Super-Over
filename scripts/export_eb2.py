"""Export the eb2 (players.csv cold-start prior) encodings for Muse's NN: per row id, columns te_bat*/te_bowl* (EB, 7 classes
each key) + eb2_* extra features. Files in kaggle/eb2_enc/: fold2025_fit (2022-24, OOF by match), fold2025_val (2025, all
rows incl. lockbox, label-free features), fold2024_fit/val, final_fit (2022-25 OOF) and final_test (test ids)."""
import os, pickle, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tr = pd.read_csv('data/train.csv', usecols=['id', 'season']); te = pd.read_csv('data/test.csv', usecols=['id'])
out = 'kaggle/eb2_enc'; os.makedirs(out, exist_ok=True)
SRC = {'fold2025': ('runs/_cache/a6dbd0eb81_val.pkl', 2025), 'fold2024': ('runs/_cache/162cdbd293_val.pkl', 2024),
       'final': ('runs_repro3/_cache/a6dbd0eb81_final.pkl', None)}
for name, (p, fold) in SRC.items():
    A, B = pickle.load(open(p, 'rb'))
    cols = [c for c in A.columns if (c.startswith(('te_bat', 'te_bowl')) and not c.endswith('_n')) or c.startswith('eb2_')]
    ida = tr.id[tr.season < fold].values if fold else tr.id.values
    idb = tr.id[tr.season == fold].values if fold else te.id.values
    assert len(ida) == len(A) and len(idb) == len(B), (name, len(ida), len(A), len(idb), len(B))
    for part, X, ids in (('fit', A, ida), ('val' if fold else 'test', B, idb)):
        X[cols].astype('float32').assign(id=ids).to_parquet(f'{out}/{name}_{part}.parquet', index=False)
    print(name, len(cols), 'cols', len(A), len(B))
