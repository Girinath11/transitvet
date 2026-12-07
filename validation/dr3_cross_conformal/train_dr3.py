"""TESS gradient boosting with Gaia DR2 (as shipped) vs Gaia DR3 (adds RUWE, image-shape, non-single-star, RV-scatter and
variability flags). Same recipe and seeds; optional star-blind twins. Real test PR-AUC (paired bootstrap by star) and host bias on test twins."""
import sys, json, joblib, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/user/tv/twin'); sys.path.insert(0, '/home/user/transitvet')
import feats as F
from transitvet import gaia as GA
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
g3 = json.load(open('/home/user/tv/dr3/gaia3_feats.json'))
BASE = F.man['feats']; DR2 = BASE + F.man['feats_extra']['tess']; DR3 = BASE + GA.FEATS3
def add3(df):
    df = df.copy()
    for f in GA.FEATS3[:-1]:
        df[f] = [(g3.get(str(int(s))) or {}).get(f, np.nan) for s in df.star]
    df['g_log_nb_depth'] = [GA.nb_depth(d, g3.get(str(int(s))) or {}) for s, d in zip(df.star, df.depth_ppm)]
    return df
def X(df, cols):
    x = df[cols].astype(float).values.copy()
    for j in F.LOGJ: x[:, j] = np.sign(x[:, j]) * np.log1p(np.abs(x[:, j]))
    return x
tr, va, te = F.real('train'), F.real('val'), F.real('test')
tw, tt = F.twins('/home/user/tv/twin/twins_*.pkl'), F.twins('/home/user/tv/twin/ttwins_*.pkl')
sets = {'DR2': (tr, va, te, tw, tt, DR2), 'DR3': (add3(tr), add3(va), add3(te), add3(tw), add3(tt), DR3)}
def fit(trd, twd, cols, lam):
    Xr, yr = X(trd, cols), trd.label.values.astype(int)
    if lam > 0:
        Xt, yt = X(twd, cols), twd.label.values.astype(int)
        Xa, ya, w = np.vstack([Xr, Xt]), np.r_[yr, yt], np.r_[np.ones(len(yr)), np.full(len(yt), lam * len(yr) / len(yt))]
    else: Xa, ya, w = Xr, yr, np.ones(len(yr))
    return [HGB(learning_rate=0.05, max_iter=500, early_stopping=True, random_state=s).fit(Xa, ya, sample_weight=w) for s in range(5)]
P = lambda ms, df, cols: np.mean([m.predict_proba(X(df, cols))[:, 1] for m in ms], 0)
res, preds = {}, {}
for name, (trd, vad, ted, twd, ttd, cols) in sets.items():
    for lam in (0.0, 0.5):
        ms = fit(trd, twd, cols, lam); k = f'{name}_lam{lam}'
        pt = P(ms, ted, cols); preds[k] = pt
        pw = P(ms, ttd, cols); d = ttd.assign(p=pw); pl = d[d.label == 1]
        res[k] = dict(val=float(ap(vad.label, P(ms, vad, cols))), test=float(ap(ted.label, pt)), H=float(auc(pl.host_label, pl.p)),
                      kept_FA=float((pl[pl.host_label == 0].p > .5).mean()), binary_rej=float((d[d.label == 0].p < .5).mean()),
                      FA_caught_05=int(((pt < .5) & (ted.label.values == 0)).sum()), PL_kept_05=int(((pt >= .5) & (ted.label.values == 1)).sum()))
        joblib.dump(ms, f'/home/user/tv/dr3/gb_{k}.joblib'); print(k, {a: round(b, 4) for a, b in res[k].items()}, flush=True)
y = te.label.values.astype(int); s = te.star.values; rng = np.random.default_rng(0); us = np.unique(s); idx = {u: np.where(s == u)[0] for u in us}
for a, b in (('DR3_lam0.0', 'DR2_lam0.0'), ('DR3_lam0.5', 'DR2_lam0.5')):
    d = []
    for _ in range(2000):
        ii = np.concatenate([idx[u] for u in rng.choice(us, us.size)]); d.append(ap(y[ii], preds[a][ii]) - ap(y[ii], preds[b][ii]))
    res[f'{a}-{b}'] = [float(np.quantile(d, .025)), float(np.mean(d)), float(np.quantile(d, .975))]; print(a, '-', b, [round(x, 4) for x in res[f'{a}-{b}']], flush=True)
json.dump(res, open('/home/user/tv/dr3/dr3_results.json', 'w'), indent=1)
