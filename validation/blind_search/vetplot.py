# Eye-check plots for a new signal: fold, odd/even, phase 0.5, first-half vs second-half depth.
import sys, json, numpy as np, warnings
sys.path.insert(0, '/home/user/transitvet')
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from transitvet import pipeline as P
tic, sig = sys.argv[1], int(sys.argv[2])
d = json.load(open(f'/home/user/disc/results/stars/TIC_{tic}.json'))
s = d['signals'][sig - 1]; per, t0, dur = s['period'], s['t0'], s['duration']
segs, meta = P.load_star(f'TIC {tic}', 'tess')
t, f = P.flatten_for_search(segs)
for o, row in zip(d['signals'], d['table']):  # mask the known planets on the star
    if o is s or row['catalogue'].startswith('not in'): continue
    ph = ((t - o['t0']) / o['period'] + 0.5) % 1 - 0.5
    keep = np.abs(ph * o['period']) > 0.75 * o['duration']
    t, f = t[keep], f[keep]
ph = ((t - t0) / per + 0.5) % 1 - 0.5; x = ph * per * 24
n = np.round((t - t0) / per).astype(int); inn = np.abs(ph * per) < 0.4 * dur
def dep(m): return (1 - np.median(f[m & inn])) * 1e6 if (m & inn).sum() > 3 else np.nan
def err(m):
    out = (np.abs(ph * per) > dur) & (np.abs(ph * per) < 3 * dur) & m
    return 1.4826 * np.median(np.abs(f[out] - np.median(f[out]))) / max(np.sqrt((m & inn).sum()), 1) * 1e6
half = t < np.median(t)
res = dict(tic=tic, period=per, depth_all=dep(np.ones_like(half)), odd=dep(n % 2 == 1), even=dep(n % 2 == 0),
           first_half=dep(half), second_half=dep(~half), err_half=err(half), n_in=int(inn.sum()))
ph2 = ((t - t0) / per) % 1 - 0.5; sec = (1 - np.median(f[np.abs(ph2 * per) < 0.4 * dur])) * 1e6
res['secondary'] = sec
ev = {int(k): [round(float((1 - np.median(f[(n == k) & inn])) * 1e6)), int(((n == k) & inn).sum()), round(float(t[(n == k) & inn].mean()), 2)] for k in np.unique(n[inn])}
res['per_event'] = ev
fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
def binned(xx, yy, w):
    b = np.arange(xx.min(), xx.max() + w, w); i = np.digitize(xx, b)
    return np.array([[xx[i == k].mean(), np.median(yy[i == k])] for k in np.unique(i) if (i == k).sum() > 3]).reshape(-1, 2)
w = np.abs(x) < 4 * dur * 24
ax[0].plot(x[w], (f[w] - 1) * 1e6, ',', color='0.7'); bb = binned(x[w], (f[w] - 1) * 1e6, dur * 24 / 6); ax[0].plot(bb[:, 0], bb[:, 1], 'k.-')
ax[0].set_title(f"TIC {tic}  P={per:.4f} d  depth {res['depth_all']:.0f} ppm"); ax[0].set_xlabel('hours from mid-transit')
for k, (m, c) in enumerate([(n % 2 == 1, 'C0'), (n % 2 == 0, 'C1')]):
    mm = w & m; bb = binned(x[mm], (f[mm] - 1) * 1e6, dur * 24 / 5); ax[1].plot(bb[:, 0], bb[:, 1], '.-', color=c, label=['odd', 'even'][k])
ax[1].legend(); ax[1].set_title(f"odd {res['odd']:.0f} / even {res['even']:.0f} ppm")
x2 = ph2 * per * 24; w2 = np.abs(x2) < 4 * dur * 24; bb = binned(x2[w2], (f[w2] - 1) * 1e6, dur * 24 / 5)
ax[2].plot(bb[:, 0], bb[:, 1], 'k.-'); ax[2].set_title(f"phase 0.5: {sec:.0f} ppm")
for k, (m, c) in enumerate([(half, 'C2'), (~half, 'C3')]):
    mm = w & m; bb = binned(x[mm], (f[mm] - 1) * 1e6, dur * 24 / 5); ax[3].plot(bb[:, 0], bb[:, 1], '.-', color=c, label=['first half', 'second half'][k])
ax[3].legend(); ax[3].set_title(f"halves {res['first_half']:.0f} / {res['second_half']:.0f} ± {res['err_half']:.0f}")
for a in ax: a.axhline(0, color='0.5', lw=0.5)
fig.tight_layout(); fig.savefig(f'/home/user/disc/plots/TIC_{tic}_{sig}.png', dpi=90)
print(json.dumps(res))
