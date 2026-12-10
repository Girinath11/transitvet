# Transit fit for one candidate: SPOC 2-min PDCSAP, local detrend per event, batman + emcee.
import sys, json, csv, collections, warnings, numpy as np
warnings.filterwarnings('ignore')
import lightkurve as lk, batman, emcee
from scipy.optimize import minimize
key = sys.argv[1]; tic, _ = key.split('_')
v = json.load(open('/home/user/disc/vetted.json'))[key]
d = json.load(open(f'/home/user/disc/results/stars/TIC_{tic}.json'))
c = min(d['signals'], key=lambda s: abs(s['period'] - v['period']))
P0, T00, D0 = c['period'], c['t0'], c['duration']
# known planets + other signals of ours that are candidates on this star
eph = []
for fn, tk, dk in (('/home/user/disc/toi_eph.csv', 'tid', 'pl_trandurh'), ('/home/user/disc/ps_eph.csv', 'tic_id', 'pl_trandur')):
    for q in csv.DictReader(open(fn)):
        if not str(q[tk]).strip() or str(q[tk]).split()[-1].split('.')[0] != tic: continue
        try: eph.append([float(q['pl_orbper']), float(q['pl_tranmid']) - 2457000, max(float(q[dk] or 3) / 24 * 1.3, 0.08)])
        except: pass
eph += [[s['period'], s['t0'], s['duration']] for row, s in zip(d['table'], d['signals']) if not row['catalogue'].startswith('not in')]
eph += [[x['period'], min(d['signals'], key=lambda s: abs(s['period'] - x['period']))['t0'], 0.25] for k, x in json.load(open('/home/user/disc/vetted.json')).items() if x['tic'] == tic and x['passes'] and k != key]
eph = [e for e in eph if all(np.isfinite(e)) and abs(e[0] - P0) > 0.01]
sr = lk.search_lightcurve(f'TIC {tic}', author='SPOC', exptime=120)
lcs = sr.download_all(quality_bitmask='default', download_dir='/home/user/disc/k2')
T, F, E = [], [], []
for lc in lcs:
    lc = lc.remove_nans().normalize()
    t = lc.time.value; f = np.asarray(lc.flux.value, float); e = np.asarray(lc.flux_err.value, float)
    ok = np.isfinite(f) & np.isfinite(e)
    T.append(t[ok]); F.append(f[ok]); E.append(e[ok])
t, f, e = map(np.concatenate, (T, F, E)); o = np.argsort(t); t, f, e = t[o], f[o], e[o]
m = np.ones(t.size, bool)
for p, t0, du in eph:
    ph = ((t - t0) / p + 0.5) % 1 - 0.5; m &= np.abs(ph * p) > 0.75 * du
t, f, e = t[m], f[m], e[m]
# local windows and polynomial detrend per event
W = max(3 * D0, 0.5); n = np.round((t - T00) / P0); dt = t - (T00 + n * P0)
keep = np.zeros(t.size, bool); fl = np.full(t.size, np.nan)
for k in np.unique(n[np.abs(dt) < W]):
    w = (n == k) & (np.abs(dt) < W); oot = w & (np.abs(dt) > 0.75 * D0)
    if oot.sum() < 20 or (w & (np.abs(dt) < 0.4 * D0)).sum() < 5: continue
    cf = np.polyfit(dt[oot], f[oot], 2); fl[w] = f[w] / np.polyval(cf, dt[w]); keep |= w
t, f, e = t[keep], fl[keep], e[keep]
sd = 1.4826 * np.median(np.abs(f - np.median(f))); e = np.full(t.size, max(sd, np.median(e)))
nE = np.unique(np.round((t - T00) / P0)).size
# reference epoch near the middle
kmid = np.round((np.median(t) - T00) / P0); Tref = T00 + kmid * P0
pm = batman.TransitParams(); pm.t0 = Tref; pm.per = P0; pm.rp = 0.02; pm.a = 20; pm.inc = 89; pm.ecc = 0; pm.w = 90; pm.limb_dark = 'quadratic'; pm.u = [0.4, 0.25]
mod = batman.TransitModel(pm, t, supersample_factor=3, exp_time=120 / 86400)
def model(th):
    t0, per, rp, b, la = th; a = 10 ** la
    pm.t0, pm.per, pm.rp, pm.a = t0, per, rp, a; pm.inc = np.degrees(np.arccos(min(b / a, 1)))
    return mod.light_curve(pm)
def lnp(th):
    t0, per, rp, b, la = th
    if not (0.001 < rp < 0.3 and 0 <= b < 1 + rp and 0.3 < la < 2.7 and abs(t0 - Tref) < 0.3 and abs(per - P0) < 0.02 * P0): return -np.inf
    return -0.5 * np.sum(((f - model(th)) / e) ** 2)

r = json.load(open(f'/home/user/disc/fits/{key}.json'))
th = [r['t0_btjd'][0], r['period'][0], r['rp_rs'][0], r['b'][0], np.log10(r['a_rs'][0])]
x = ((t - th[0]) / th[1] + 0.5) % 1 - 0.5; x = x * th[1] * 24
o = np.argsort(x); mm = model(th)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
lim = max(3 * r['t14_h'][0], 6)
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
s_ = np.abs(x) < lim
ax.plot(x[s_], (f[s_] - 1) * 1e6, '.', ms=1.5, color='0.75', label='TESS SPOC 2-min')
bw = max(r['t14_h'][0] / 8, 0.15); be = np.arange(-lim, lim + bw, bw); bc = 0.5 * (be[1:] + be[:-1])
yb = np.array([np.mean((f[s_][(x[s_] >= a) & (x[s_] < b)] - 1) * 1e6) if ((x[s_] >= a) & (x[s_] < b)).sum() > 3 else np.nan for a, b in zip(be[:-1], be[1:])])
eb = np.array([np.std((f[s_][(x[s_] >= a) & (x[s_] < b)] - 1) * 1e6) / np.sqrt(max(((x[s_] >= a) & (x[s_] < b)).sum(), 1)) for a, b in zip(be[:-1], be[1:])])
ax.errorbar(bc, yb, eb, fmt='o', ms=3.5, color='k', lw=0.8, label=f'binned ({bw*60:.0f} min)')
ax.plot(x[o], (mm[o] - 1) * 1e6, '-', color='C3', lw=1.6, label='transit model fit')
d = r['depth_ppm'][0]; ax.set_ylim(-2.2 * d - 3 * np.nanstd(yb[np.abs(bc) > r['t14_h'][0]]), 1.2 * d + 3 * np.nanstd(yb[np.abs(bc) > r['t14_h'][0]]))
ax.set_xlim(-lim, lim); ax.set_xlabel('hours from mid-transit'); ax.set_ylabel('flux change (ppm)')
nm = sys.argv[2]
ax.set_title(f"{nm} (TIC {tic}): P = {r['period'][0]:.5f} d, depth {d:.0f} ppm, {r['n_events']} transits", fontsize=9)
ax.legend(fontsize=7, loc='lower right', frameon=False); ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fn = f"/home/user/disc/fits/TransitVet_{nm.replace(' ', '')}_P{r['period'][0]:.3f}.png"; fig.savefig(fn); print(fn)
