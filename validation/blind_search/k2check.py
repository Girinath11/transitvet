import lightkurve as lk, numpy as np, warnings, json; warnings.filterwarnings('ignore')
from astropy.timeseries import BoxLeastSquares
from wotan import flatten
r = lk.search_lightcurve('EPIC 248435473', mission='K2', author='EVEREST').download(download_dir='/home/user/disc/k2')
lc = r.remove_nans().normalize(); t = lc.time.value; f = lc.flux.value
q = np.asarray(lc.quality.value) == 0 if hasattr(lc, 'quality') else np.ones_like(t, bool); t, f = t[q], f[q]
fl = flatten(t, f, window_length=0.5, method='biweight')
known = [(0.658524, 0.03), (7.814, 0.1), (14.697, 0.15), (19.482, 0.15), (6.1, 0.1), (56.7, 0.2)]
# mask using BLS on each known period to get its epoch
m = np.isfinite(fl)
for P, D in known:
    b = BoxLeastSquares(t[m], fl[m]); res = b.power(np.array([P]), [D * 0.6, D, D * 1.5])
    t0 = res.transit_time[0]; ph = ((t - t0) / P + 0.5) % 1 - 0.5
    m &= np.abs(ph * P) > 1.0 * D
o = np.clip(fl, 0, 1.01)
t, fl = t[m], fl[m]
sd = 1.4826 * np.median(np.abs(fl - np.median(fl))) * 1e6
b = BoxLeastSquares(t, fl); per = np.linspace(4.0, 4.13, 3000)
res = b.power(per, [0.04, 0.06, 0.08])
i = np.argmax(res.power); st = b.compute_stats(res.period[i], res.duration[i], res.transit_time[i])
print(json.dumps(dict(points=len(t), scatter_ppm=round(sd), best_period=round(float(res.period[i]), 4), depth_ppm=round(float(res.depth[i]) * 1e6), snr=round(float(res.depth_snr[i]), 2),
  depth_at_4066=round(float(res.depth[np.argmin(abs(per - 4.0660))]) * 1e6), snr_at_4066=round(float(res.depth_snr[np.argmin(abs(per - 4.0660))]), 2))))
# wide search 1-20 d for strongest remaining
per2 = np.exp(np.linspace(np.log(1), np.log(20), 20000)); r2 = b.power(per2, [0.04, 0.06, 0.1])
for j in np.argsort(r2.power)[::-1][:1]: print('top residual', round(float(r2.period[j]), 4), round(float(r2.depth[j]) * 1e6), round(float(r2.depth_snr[j]), 1))
