"""Real TESS signal features for any split (same as rb/score.py), and twin features."""
import sys, os, json, gzip, pickle, glob, numpy as np, pandas as pd
sys.path.insert(0, '/home/user/transitvet')
from transitvet import tv_centroid as C, gaia as GA
RB = '/home/user/tv/rb'
man = json.load(open('/home/user/transitvet/transitvet/models/manifest.json'))
FEATS = man['feats'] + man['feats_extra']['tess']
LOGJ = [0, 1, 3, 4, 6, 7, 8]
def real(split):
    t = pd.read_csv(f'{RB}/tess_toi_signals.csv'); ix = np.where((t.split == split).values)[0]; t = t.iloc[ix].copy()
    t['npz_ix'] = ix
    tic = pd.concat([pd.read_csv(f'{RB}/tic_props.csv'), pd.read_csv(f'{RB}/tic_props_train.csv')]).drop_duplicates('ID').set_index('ID')
    g = {**json.load(open(f'{RB}/gaia_feats.json')), **json.load(open(f'{RB}/gaia_feats_train.json'))}
    cs, co = [], []
    for s, k, d in zip(t.tid.astype(int), t.toi, t.depth_ppm):
        p = f'/home/user/tv/out/cen/tess/{s}.pkl.gz'; r = pickle.load(gzip.open(p)) if os.path.exists(p) else None
        a, b = C.combine(r['shifts'][k], d, 'tess') if isinstance(r, dict) and k in r['shifts'] else (np.nan, np.nan)
        cs.append(a); co.append(b)
    t['cen_sigma'], t['cen_offset_arcsec'] = cs, co
    pr = tic.reindex(t.tid.astype(int).values)
    t['contratio'] = pr.contratio.values; t['star_rad'] = pr.rad.values; t['teff'] = pr.Teff.values
    t['rp_est_re'] = np.sqrt(np.clip(t.depth_ppm.values, 0, None) * 1e-6) * t.star_rad.values * 109.1
    for f in GA.FEATS[:-1]:
        t[f] = [(g.get(str(s)) or {}).get(f, np.nan) for s in t.tid.astype(int)]
    t['g_log_nb_depth'] = [GA.nb_depth(d, g.get(str(s)) or {}) for s, d in zip(t.tid.astype(int), t.depth_ppm)]
    t['star'] = t.tid.astype(int)
    return t
def X(df):
    x = df[FEATS].astype(float).values.copy()
    for j in LOGJ: x[:, j] = np.sign(x[:, j]) * np.log1p(np.abs(x[:, j]))
    return x
def twins(pattern='/home/user/tv/twin/twins_*.pkl'):
    rows, seen = [], {}
    for f in sorted(glob.glob(pattern)):
        for r in pickle.load(open(f, 'rb')):
            if seen.setdefault(r['star'], f) == f: rows.append(r)      # a star built twice (re-run) counts once
    df = pd.DataFrame(rows)
    for f in FEATS:
        if f not in df: df[f] = np.nan
    return df
