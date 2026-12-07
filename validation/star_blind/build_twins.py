"""Counterfactual twins for star-blind training.
For each training star and each draw: the SAME star light curve gets either a planet-shaped dip (label 1) or an
eclipsing-binary-shaped dip (label 0) with the same period, epoch, duration and depth. Both twins go through the tool's
own feature path (tv.process_star at the injected ephemeris, the tool's centroid code, the star's TIC and Gaia numbers),
so star-level inputs are identical within a pair and only the dip shape differs.
usage: python build_twins.py PART NPARTS K"""
import sys, os, json, gzip, pickle, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/user/transitvet')
from transitvet import pipeline as P, tv_kepler as tv, tv_centroid as C, extras as E, gaia as GA
import batman
part, nparts, K = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
CD = os.environ.get('CACHE', 'cache'); OUT = f"/home/user/tv/twin/{os.environ.get('PREFIX', 'twins')}_{part}.pkl"
tp = pd.concat([pd.read_csv('/home/user/tv/rb/tic_props.csv'), pd.read_csv('/home/user/tv/rb/tic_props_train.csv')]).drop_duplicates('ID').set_index('ID')
gj = {**json.load(open('/home/user/tv/rb/gaia_feats.json')), **json.load(open('/home/user/tv/rb/gaia_feats_train.json'))}
toi = pd.read_csv('/home/user/tv/rb/tess_toi_signals.csv')
files = sorted(f for f in os.listdir(CD) if f.endswith('.pkl.gz'))[part::nparts]
done = set()
res = pickle.load(open(OUT, 'rb')) if os.path.exists(OUT) else []
done = {r['star'] for r in res}

def planet_lc(t, per, t0, k, a_rs, inc):
    pm = batman.TransitParams(); pm.t0, pm.per, pm.rp, pm.a, pm.inc, pm.ecc, pm.w = t0, per, k, a_rs, inc, 0., 90.
    pm.u, pm.limb_dark = [0.4, 0.25], 'quadratic'
    return batman.TransitModel(pm, t, supersample_factor=3, exp_time=0.0014).light_curve(pm)

def eb_lc(t, per, t0, dur, depth, kind, rng):
    ph = ((t - t0) / per + 0.5) % 1 - 0.5; x = np.abs(ph * per) / (dur / 2)
    if kind == 'V':                                    # grazing eclipse: V-shaped, no flat bottom
        return 1 - 1.8 * depth * np.clip(1 - x, 0, None)
    tri = lambda xx, d: d * np.clip((1 - xx) / 0.25, 0, 1)     # flat-bottomed box with short ingress
    m = 1 - tri(x, depth)
    if kind == 'secondary':                            # second eclipse at phase 0.5
        ph2 = ((t - t0) / per) % 1 - 0.5; x2 = np.abs(ph2 * per) / (dur / 2)
        m -= tri(x2, depth * rng.uniform(0.2, 0.8))
    elif kind == 'oddeven':                            # every other eclipse deeper: true period is twice as long
        n = np.round((t - t0) / per).astype(int); e = rng.uniform(0.3, 0.6)
        m = 1 - tri(x, depth) * np.where(n % 2 == 0, 1 + e, 1 - e)
    return m

rng = np.random.default_rng(int(os.environ.get('SEED', 1000)) + part)
for f in files:
    s = int(f.split('.')[0])
    if s in done: continue
    d = pickle.load(gzip.open(os.path.join(CD, f))); segs, meta = d['segs'], d['meta']
    if not segs: continue
    segs = segs[:int(os.environ.get('MAXSEG', 4))]          # long multi-sector stars: first sectors only (spline cost)
    t1 = time.time()
    tt = np.concatenate([x[0] for x in segs]); span = float(tt.max() - tt.min())
    ft, ff = P.flatten_for_search(segs); sd = 1.4826 * np.median(np.abs(ff - np.median(ff)))
    star = tp.loc[s] if s in tp.index else None
    rs = float(star.rad) if star is not None and np.isfinite(star.rad) and 0.1 < star.rad < 5 else 1.0
    g = gj.get(str(s)) or {}
    own = toi[toi.tid == s][['tce_period', 'tce_time0bk', 'tce_duration']].values.tolist()
    rows = []
    for k in range(K):
        per = float(np.exp(rng.uniform(np.log(0.7), np.log(max(1.0, min(span / 3, 40))))))
        snr = float(np.exp(rng.uniform(np.log(7), np.log(60))))
        ms = rs if rs < 1.5 else 1.3; a_rs = (ms * (per / 365.25) ** 2) ** (1 / 3) * 215.03 / rs
        b = float(rng.uniform(0, 0.8)); inc = float(np.degrees(np.arccos(b / a_rs)))
        dur = per / np.pi * np.arcsin(min(1, np.sqrt(1 - b ** 2) / a_rs)) if a_rs > 1 else 0.1
        n_in = max(ft.size * dur / max(span, per), 1)
        depth = float(np.clip(snr * sd / np.sqrt(n_in), 50e-6, 0.05)); kk = float(np.sqrt(depth))
        t0 = float(tt.min() + rng.uniform(0, per))
        kind = ['V', 'secondary', 'oddeven'][k % 3]
        dsnap = float(P.SEARCH_DURATIONS[np.argmin(np.abs(P.SEARCH_DURATIONS - dur))])
        for lab, model in ((1, lambda t: planet_lc(t, per, t0, kk, a_rs, inc)), (0, lambda t: eb_lc(t, per, t0, dur, depth, kind, rng))):
            sg = [(t, fl * model(t)) for t, fl in segs]
            try:
                r = tv.process_star([x[0] for x in sg], [x[1] for x in sg], [dict(tce_period=per, tce_time0bk=t0, tce_duration=dsnap)])[0]
            except Exception as e:
                print('fail', s, e, flush=True); continue
            sh = C.segment_shifts(meta.get('_cen', []), per, t0, dsnap, [tuple(o) for o in own])
            r['cen_sigma'], r['cen_offset_arcsec'] = C.combine(sh, r.get('depth_ppm', np.nan), 'tess')
            r['contratio'] = float(star.contratio) if star is not None else np.nan
            r['star_rad'] = float(star.rad) if star is not None else np.nan
            r['rp_est_re'] = E.planet_radius(r.get('depth_ppm', np.nan), r['star_rad'])
            r.update(g); r['g_log_nb_depth'] = GA.nb_depth(r.get('depth_ppm', np.nan), g) if g else np.nan
            r.update(star=s, pair=f'{s}_{k}', label=lab, kind='planet' if lab else kind, inj_snr=snr, inj_depth=depth, inj_period=per,
                     host_label=float(toi[toi.tid == s].label.max()))
            for key in list(r):
                if key in ('global_biweight', 'local_biweight'): r.pop(key)
            rows.append(r)
    res.extend(rows); pickle.dump(res, open(OUT + '.tmp', 'wb')); os.replace(OUT + '.tmp', OUT)
    print('star', s, len(rows), f'{time.time() - t1:.0f}s', flush=True)
print('finished', flush=True)
