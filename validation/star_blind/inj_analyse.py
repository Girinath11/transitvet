import json, glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as auc
R = pd.DataFrame([json.loads(l) for f in glob.glob('/home/user/tv/twin/inj_*.jsonl') for l in open(f)])
f = R[R.found].copy()
for n in ('shipped', 'control', 'star-blind'): f[n] = [s[n] for s in f.scores]
out = dict(n=len(R), stars=int(R.star.nunique()), found=int(len(f)))
for n in ('shipped', 'control', 'star-blind'):
    h = f.dropna(subset=['host_label'])
    out[n] = dict(kept_all=float((f[n] > 0.5).mean()), kept_planet_hosts=float((h[h.host_label == 1][n] > 0.5).mean()),
                  kept_FA_hosts=float((h[h.host_label == 0][n] > 0.5).mean()), host_auc=float(auc(h.host_label, h[n])),
                  n_planet_hosts=int((h.host_label == 1).sum()), n_FA_hosts=int((h.host_label == 0).sum()))
# paired: planets kept by star-blind but not shipped, and the reverse
out['only_star_blind'] = int(((f['star-blind'] > 0.5) & (f.shipped <= 0.5)).sum()); out['only_shipped'] = int(((f['star-blind'] <= 0.5) & (f.shipped > 0.5)).sum())
rng = np.random.default_rng(0); us = f.star.unique(); d = []
for _ in range(2000):
    s = rng.choice(us, us.size); x = pd.concat([f[f.star == u] for u in s])
    d.append(((x['star-blind'] > 0.5).mean() - (x.shipped > 0.5).mean()))
out['diff_kept_ci'] = [float(np.quantile(d, .025)), float(np.quantile(d, .975))]
print(json.dumps(out, indent=1)); json.dump(out, open('/home/user/tv/twin/inj_summary.json', 'w'), indent=1)
