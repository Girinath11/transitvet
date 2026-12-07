"""Gaia DR3 star features for every labelled TESS star (train, val, test), same code as the tool (transitvet/gaia.py, version=3)."""
import sys, json, time, os, numpy as np, pandas as pd
sys.path.insert(0, '/home/user/transitvet')
from transitvet import gaia as GA
from concurrent.futures import ThreadPoolExecutor
RB = '/home/user/tv/rb'
t = pd.read_csv(f'{RB}/tess_toi_signals.csv'); tids = sorted(t[t.split.isin(['train', 'val', 'test'])].tid.unique().astype(int))
tic = pd.concat([pd.read_csv(f'{RB}/tic_props.csv'), pd.read_csv(f'{RB}/tic_props_train.csv')]).drop_duplicates('ID').set_index('ID')
OUT = 'gaia3_feats.json'; res = json.load(open(OUT)) if os.path.exists(OUT) else {}
todo = [x for x in tids if str(x) not in res or not res[str(x)]]
def one(tid):
    if tid not in tic.index: return str(tid), None
    r = tic.loc[tid]
    ra, dec = GA.to_gaia_epoch(float(r.ra), float(r.dec), float(r.pmRA), float(r.pmDEC), years=16.0)
    for a in range(4):
        g = GA.star_features.__wrapped__(round(ra, 6), round(dec, 6), 3)
        if g: return str(tid), g
        time.sleep(2 ** a)
    return str(tid), {}
n = 0
with ThreadPoolExecutor(6) as p:
    for k, v in p.map(one, todo):
        res[k] = v; n += 1
        if n % 100 == 0: json.dump(res, open(OUT, 'w')); print(n, 'of', len(todo), flush=True)
json.dump(res, open(OUT, 'w')); print(sum(1 for v in res.values() if v), 'of', len(tids), 'stars matched', flush=True)
