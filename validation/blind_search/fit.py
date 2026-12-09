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
dep0 = max(v['products']['SPOC'][0], 30) * 1e-6
a0 = P0 / (np.pi * D0)            # rough a/Rs from duration
best = None
for b0 in (0.1, 0.5, 0.8):
    x0 = [Tref, P0, np.sqrt(dep0), b0, np.log10(max(a0, 2.5))]
    r = minimize(lambda th: -lnp(th), x0, method='Nelder-Mead', options=dict(maxiter=4000, xatol=1e-7, fatol=1e-3))
    if best is None or r.fun < best.fun: best = r
nw = 32; p0 = best.x + 1e-5 * np.random.randn(nw, 5) * np.array([1, 0.01, 10, 100, 100])
p0[:, 3] = np.abs(p0[:, 3])
S = emcee.EnsembleSampler(nw, 5, lnp); S.run_mcmc(p0, 4000, progress=False)
ch = S.get_chain(discard=1500, flat=True, thin=5)
t0s, pers, rps, bs, las = ch.T; a = 10 ** las
inc = np.arccos(np.clip(bs / a, 0, 1))
T14 = pers / np.pi * np.arcsin(np.clip(np.sqrt(np.clip((1 + rps) ** 2 - bs ** 2, 0, None)) / (a * np.sin(inc)), 0, 1)) * 24
q = lambda x: [float(np.median(x)), float(np.percentile(x, 84) - np.median(x)), float(np.median(x) - np.percentile(x, 16))]
res = dict(key=key, tic=tic, n_events=int(nE), n_points=int(t.size), chi2r=float(2 * -lnp(best.x) / (t.size - 5)),
           t0_btjd=q(t0s), t0_bjd=q(t0s + 2457000), period=q(pers), rp_rs=q(rps), b=q(bs), a_rs=q(a), depth_ppm=q(rps ** 2 * 1e6), t14_h=q(T14),
           acc=float(np.mean(S.acceptance_fraction)))
# next transits from 2026-12-10 to 2027-12-31 (BJD)
nxt = []
for k in range(int(np.ceil((2461384.5 - (np.median(t0s) + 2457000)) / np.median(pers))), 10**6):
    tk = t0s + 2457000 + k * pers
    if np.median(tk) > 2461770.5 or len(nxt) >= 4: break
    nxt.append([float(np.median(tk)), float(np.std(tk) * 24)])
res['next_bjd_err_h'] = nxt
json.dump(res, open(f'/home/user/disc/fits/{key}.json', 'w'), indent=1)
print(json.dumps(res))
