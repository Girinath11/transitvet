"""Star-blind gradient boosting: same recipe with and without counterfactual twins. Prints the fair comparison."""
import sys, json, joblib, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/user/tv/twin')
import feats as F
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
tr, va, te = F.real('train'), F.real('val'), F.real('test')
tw = F.twins('/home/user/tv/twin/twins_*.pkl'); tt = F.twins('/home/user/tv/twin/ttwins_*.pkl')
print('real train', len(tr), 'twins train', len(tw), 'pairs', tw.pair.nunique(), '| twins test', len(tt))
def fit(lam, seeds=5):
    Xr, yr = F.X(tr), tr.label.values.astype(int)
    if lam > 0:
        Xt, yt = F.X(tw), tw.label.values.astype(int)
        X = np.vstack([Xr, Xt]); y = np.r_[yr, yt]; w = np.r_[np.ones(len(yr)), np.full(len(yt), lam * len(yr) / len(yt))]
    else:
        X, y, w = Xr, yr, np.ones(len(yr))
    return [HGB(learning_rate=0.05, max_iter=500, early_stopping=True, random_state=s).fit(X, y, sample_weight=w) for s in range(seeds)]
def pr(ms, df): return np.mean([m.predict_proba(F.X(df))[:, 1] for m in ms], 0)
def host_bias(ms, df):
    """On held-out twins: pair accuracy (planet twin scored above its binary twin), and how much the planet twins'
    scores depend on the host: AUC of telling false-alarm hosts from planet hosts by the planet twin's score (0.5 = star-blind)."""
    if not len(df): return {}
    p = pr(ms, df); d = df.assign(p=p)
    pl = d[d.label == 1].set_index('pair'); eb = d[d.label == 0].set_index('pair'); c = pl.index.intersection(eb.index)
    out = dict(pair_acc=float((pl.loc[c].p > eb.loc[c].p).mean()))
    h = pl.dropna(subset=['host_label'])
    if h.host_label.nunique() == 2:
        out['host_auc'] = float(auc(h.host_label, h.p))
        out['planet_twin_kept_on_planet_hosts'] = float((h[h.host_label == 1].p > 0.5).mean())
        out['planet_twin_kept_on_FA_hosts'] = float((h[h.host_label == 0].p > 0.5).mean())
    out['eb_twin_rejected'] = float((eb.p < 0.5).mean())
    return out
shipped = joblib.load('/home/user/transitvet/transitvet/models/tess_gb.joblib')
res = {}
for name, ms in [('shipped', shipped)] + [(f'lam{l}', fit(l)) for l in map(float, (sys.argv[1:] or ['0', '0.5', '1', '2']))]:
    r = dict(val_prauc=float(ap(va.label, pr(ms, va))), test_prauc=float(ap(te.label, pr(ms, te))), **host_bias(ms, tt))
    res[name] = r; print(name, {k: round(v, 4) for k, v in r.items()}, flush=True)
    if name != 'shipped': joblib.dump(ms, f'/home/user/tv/twin/gb_{name}.joblib')
json.dump(res, open('/home/user/tv/twin/gb_results.json', 'w'), indent=1)
