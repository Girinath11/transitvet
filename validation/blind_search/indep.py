# Independent check of a new signal: each pipeline product (SPOC 2-min, QLP) on its own, per-event depths.
import sys, lightkurve as lk, numpy as np, warnings, json; warnings.filterwarnings('ignore')
from wotan import flatten
tic, P, t0, D = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
known = json.loads(sys.argv[5])  # [[P,t0,D],...]
sr = lk.search_lightcurve(f'TIC {tic}')
for author, exp in [('SPOC', 120), ('QLP', None), ('TESS-SPOC', None)]:
    s = sr[sr.author == author]
    if exp: s = s[s.exptime.value == exp]
    if len(s) == 0: continue
    T, F = [], []
    for lc in s.download_all(download_dir='/home/user/disc/k2'):
        lc = lc.remove_nans().normalize(); q = lc.quality.value == 0
        t, f = lc.time.value[q], lc.flux.value[q]
        fl = flatten(t, f, window_length=0.75, method='biweight'); T += list(t); F += list(fl)
    t, f = np.array(T), np.array(F); ok = np.isfinite(f); t, f = t[ok], f[ok]
    for kp, kt, kd in known:
        ph = ((t - kt) / kp + 0.5) % 1 - 0.5; k = np.abs(ph * kp) > kd; t, f = t[k], f[k]
    ph = ((t - t0) / P + 0.5) % 1 - 0.5; n = np.round((t - t0) / P).astype(int)
    inn = np.abs(ph * P) < 0.4 * D; out = (np.abs(ph * P) > D) & (np.abs(ph * P) < 4 * D)
    ev = []
    for k in np.unique(n[inn]):
        a, b = inn & (n == k), out & (n == k)
        if a.sum() < 3 or b.sum() < 10: continue
        dep = (np.median(f[b]) - np.mean(f[a])) * 1e6; e = np.std(f[b]) / np.sqrt(a.sum()) * 1e6
        ev.append((int(k), round(float(t[a].mean()), 2), round(dep), round(e)))
    d = np.array([x[2] for x in ev], float); e = np.array([x[3] for x in ev], float)
    w = 1 / e ** 2; mean = float((d * w).sum() / w.sum()) if len(d) else np.nan; err = float(w.sum() ** -0.5) if len(d) else np.nan
    sec = ((t - t0) / P) % 1 - 0.5; si = np.abs(sec * P) < 0.4 * D
    np.savez(f'/home/user/disc/k2/fold_{tic}_{P:.3f}_{author}.npz', x=ph * P * 24, f=f, ev=np.array(ev))
    print(json.dumps(dict(author=author, sectors=len(s), events=ev, mean_depth=round(mean), err=round(err), snr=round(mean / err, 1),
                          secondary=round(float((1 - np.mean(f[si])) * 1e6)) if si.sum() else None)))
