"""Rebuild the tool's scores for every val+test signal from the shipped models, and check them against the paper."""
import sys, os, json, gzip, pickle, numpy as np, pandas as pd, torch, joblib, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/user/transitvet')
from transitvet import tv_models as M, tv_centroid as C, gaia as GA
from sklearn.metrics import average_precision_score as ap
MD = '/home/user/transitvet/transitvet/models'
man = json.load(open(f'{MD}/manifest.json'))
comb = joblib.load(f'{MD}/combiner.joblib'); conf = joblib.load(f'{MD}/conformal.joblib')
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
tic = pd.read_csv('tic_props.csv')
out = []
for mis in sys.argv[1:] or ('kepler', 'tess'):
    if mis == 'kepler':
        t = pd.read_csv('kepler_dr24_signals.csv'); npz = np.load('/mnt/project-files/transitvet-data/kepler/transitvet_kepler_dr24.npz')
        sid, key = t.kepid.astype('int64'), t.tce_plnt_num
        props = tic.dropna(subset=['KIC']).assign(KIC=lambda d: d.KIC.astype('int64')).drop_duplicates('KIC').set_index('KIC')
    else:
        t = pd.read_csv('tess_toi_signals.csv'); npz = np.load('/mnt/project-files/transitvet-data/tess/transitvet_tess_toi.npz')
        sid, key = t.tid.astype('int64'), t.toi
        props = tic.drop_duplicates('ID').set_index('ID'); gaia = json.load(open('gaia_feats.json'))
    ix = np.where(t.split.isin(['val', 'test']).values)[0]
    t = t.iloc[ix].copy(); sid = sid.iloc[ix].values; key = key.iloc[ix].values
    cs, co = [], []
    for s, k, d in zip(sid, key, t.depth_ppm.values):
        p = f'/home/user/tv/out/cen/{mis}/{s}.pkl.gz'; r = pickle.load(gzip.open(p)) if os.path.exists(p) else None
        a, b = C.combine(r['shifts'][k], d, mis) if isinstance(r, dict) and k in r['shifts'] else (np.nan, np.nan)
        cs.append(a); co.append(b)
    t['cen_sigma'], t['cen_offset_arcsec'] = cs, co
    pr = props.reindex(sid)
    t['contratio'] = pr.contratio.values; t['star_rad'] = pr.rad.values; t['teff'] = pr.Teff.values; t['tmag'] = pr.Tmag.values; t['logg'] = pr.logg.values
    t['rp_est_re'] = np.sqrt(np.clip(t.depth_ppm.values, 0, None) * 1e-6) * t.star_rad.values * 109.1
    feats = man['feats'] + man.get('feats_extra', {}).get(mis, [])
    if mis == 'tess':
        for f in GA.FEATS[:-1]:
            t[f] = [gaia.get(str(s), {}).get(f, np.nan) if gaia.get(str(s)) else np.nan for s in sid]
        t['g_log_nb_depth'] = [GA.nb_depth(d, gaia.get(str(s)) or {}) for s, d in zip(sid, t.depth_ppm.values)]
    X = t[feats].astype(float).values.copy()
    for j in [0, 1, 3, 4, 6, 7, 8]:
        X[:, j] = np.sign(X[:, j]) * np.log1p(np.abs(X[:, j]))
    raw = {'gb': np.mean([g.predict_proba(X)[:, 1] for g in joblib.load(f'{MD}/{mis}_gb.joblib')], 0)}
    g, l = torch.tensor(npz['global_astronet'][ix]), torch.tensor(npz['local_astronet'][ix])
    for kind, mk in (('mamba', lambda: M.PatchMamba(d=64, drop=0.2)), ('tf', lambda: M.PatchTransformer())):
        ps = []
        for sd in torch.load(f'{MD}/{mis}_{kind}.pt'):
            m = mk(); m.load_state_dict(sd); m.eval()
            with torch.no_grad(): ps.append(np.concatenate([torch.sigmoid(m(g[i:i + 256], l[i:i + 256])).numpy() for i in range(0, len(ix), 256)]))
        raw[kind] = np.mean(ps, 0)
    Z = np.column_stack([lg(raw[k]) for k in man.get('combine', ['gb', 'mamba', 'tf'])])
    for k, v in raw.items(): t['raw_' + k] = v
    t['combined'] = comb[mis].predict_proba(Z)[:, 1]; t['conf_p'] = conf[mis]['combiner'].predict_proba(Z)[:, 1]
    t['mission'] = mis; t['star'] = sid
    te = t.split.values == 'test'; y = t.label.values.astype(int)
    print(mis, 'test PR-AUC combined', round(ap(y[te], t.combined.values[te]), 4), {k: round(ap(y[te], v[te]), 4) for k, v in raw.items()},
          'centroid found', np.isfinite(t.cen_sigma).mean().round(3), flush=True)
    out.append(t)
pd.concat(out).to_csv(f'scores_{"_".join(sys.argv[1:]) or "all"}.csv', index=False)
