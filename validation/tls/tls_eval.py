"""Head-to-head: BLS (the tool's search) vs Transit Least Squares (TLS; Hippke & Heller 2019) on the same light curves and
the SAME injected planets as the whitened-matched-filter test (same stars, same random seeds). Both searches see the same
flattened curve, binned to 10 minutes for speed (TLS on full 2-minute TESS data takes too long here).
For each TESS test star: download once, mask its catalogued TOI dips, then
  - inverted run: flip the flattened curve (dips <-> bumps); no real dips exist, so the top peak measures the noise
  - injected runs: K synthetic planets (batman), one at a time, with expected SNR log-uniform in 3..40
Each detector reports its top peak statistic (BLS SNR; WMF MES; WMF CFAR z). Thresholds are then set so that each
detector has the SAME false-alarm rate on the inverted runs, and recovery is compared at that common rate.
usage: python tls_eval.py PART NPARTS K"""
import sys, os, json, gzip, pickle, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/user/transitvet'); sys.path.insert(0, '/home/user/transitvet/scripts')
os.environ.setdefault('TV_BLS_WORKERS', '1')
from transitvet import pipeline as P
from transitleastsquares import transitleastsquares
import batman
part, nparts, K = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
PMAX = 40.0   # both detectors search 0.6-40 d; injected periods 0.7-30 d
OUT = f'/home/user/tv/tls/res_{part}.jsonl'; CACHE = '/home/user/tv/wmf/cache'; os.makedirs(CACHE, exist_ok=True)
t = pd.read_csv('scores_tess.csv'); te = t[t.split == 'test']
stars = sorted(te.star.unique()); rng0 = np.random.default_rng(11); rng0.shuffle(stars)
stars = stars[:int(os.environ.get('N_STARS', 60))][part::nparts]
done = set()
if os.path.exists(OUT):
    done = {(json.loads(l)['star'], json.loads(l)['k']) for l in open(OUT)}

def bls_top(tt, ff):
    from astropy.timeseries import BoxLeastSquares
    span = tt.max() - tt.min(); periods, _ = P.period_grid(span, min(P.max_period(span), PMAX))
    sd = 1.4826 * np.median(np.abs(ff - np.median(ff)))
    r = P._power(tt, ff, sd, periods, workers=1)
    i = int(np.nanargmax(r.power))
    return dict(period=float(r.period[i]), t0=float(r.transit_time[i]), snr=float(r.depth_snr[i]))

BIN = 10 / 1440.
def binned(tt, ff):
    k = np.floor((tt - tt.min()) / BIN).astype(int); u, inv, n = np.unique(k, return_inverse=True, return_counts=True)
    return np.bincount(inv, tt) / n, np.bincount(inv, ff) / n

def tls_top(tt, ff):
    span = tt.max() - tt.min(); sd = 1.4826 * np.median(np.abs(ff - np.median(ff)))
    r = transitleastsquares(tt, ff, np.full(tt.size, sd)).power(period_min=0.6, period_max=min(P.max_period(span), PMAX), oversampling_factor=3,
            duration_grid_step=1.1, use_threads=int(os.environ.get('TLS_THREADS', 2)), show_progress_bar=False)
    return dict(period=float(r.period), t0=float(r.T0), sde=float(r.SDE) if np.isfinite(r.SDE) else 0.0, snr=float(r.snr) if np.isfinite(r.snr) else 0.0)

def bool_(*a): return bool(match(*a))

def match(per, t0, P0, T0, D):
    for m in (1, 0.5, 2):
        if abs(per - P0 * m) / (P0 * m) < 0.01:
            if m != 1: return True
            ph = ((t0 - T0) / P0 + 0.5) % 1 - 0.5
            return abs(ph * P0) < max(D, 0.1)
    return False

import glob as _g
_done = set()
for _f in _g.glob('/home/user/tv/tls/res_*.jsonl'):
    for _l in open(_f): _done.add(str(json.loads(_l).get('star')))
for s in stars:
    if str(s) in _done: continue
    rng = np.random.default_rng(int(s) % 2**31)
    p = f'{CACHE}/{s}.pkl.gz'
    try:
        if os.path.exists(p): segs = pickle.load(gzip.open(p))
        else:
            for _k in range(6):
                try:
                    segs, _ = P.load_star(f'TIC {s}', 'tess'); break
                except Exception as _e:
                    if _k == 5: raise
                    print('retry', s, _e, flush=True); time.sleep(60 * (_k + 1))
            pickle.dump(segs, gzip.open(p, 'wb'))
    except Exception as e:
        print('skip', s, e, flush=True); continue
    toi = te[te.star == s][['tce_period', 'tce_time0bk', 'tce_duration']].values
    def prep(sg):
        tt, ff = P.flatten_for_search(sg)
        m = np.ones(tt.size, bool)
        for (P0, T0, D) in toi:
            m &= np.abs((tt - T0 + 0.5 * P0) % P0 - 0.5 * P0) > 1.0 * D
        return tt[m], ff[m]
    tt0, ff0 = binned(*prep(segs))
    sd = 1.4826 * np.median(np.abs(ff0 - np.median(ff0))); span = tt0.max() - tt0.min()
    if (s, -1) not in done:
        t1 = time.time()
        B = bls_top(tt0, 2 - ff0); t2 = time.time(); T = tls_top(tt0, 2 - ff0)
        row = dict(star=int(s), k=-1, kind='inverted', bls=B, tls=T, sd_ppm=sd * 1e6, span=span, tls_seconds=time.time() - t2, seconds=0)
        row['seconds'] = time.time() - t1
        open(OUT, 'a').write(json.dumps(row) + '\n'); print(s, 'inverted', row['bls']['snr'], row['tls']['sde'], f"{row['seconds']:.0f}s", flush=True)
    for k in range(K):
        per = float(np.exp(rng.uniform(np.log(0.7), np.log(max(1.0, min(span / 3, 30))))))
        snr = float(np.exp(rng.uniform(np.log(3), np.log(40)))); b = float(rng.uniform(0, 0.8))
        t0 = float(tt0.min() + rng.uniform(0, per))
        if (s, k) in done: continue
        a_rs = (per / 365.25) ** (2 / 3) * 215.03; kk = 0.02
        for _ in range(3):
            dur = per / np.pi * np.arcsin(min(1, np.sqrt(max((1 + kk) ** 2 - b ** 2, 0)) / a_rs))
            n_in = max(tt0.size * dur / per, 1); kk = float(np.sqrt(snr * sd / np.sqrt(n_in)))
        pm = batman.TransitParams(); pm.t0, pm.per, pm.rp, pm.a, pm.inc, pm.ecc, pm.w = t0, per, kk, a_rs, float(np.degrees(np.arccos(b / a_rs))), 0., 90.
        pm.u, pm.limb_dark = [0.4, 0.25], 'quadratic'
        inj = [(x, y * batman.TransitModel(pm, x, supersample_factor=3, exp_time=0.0208).light_curve(pm)) for x, y in segs]
        tt, ff = binned(*prep(inj))
        ph = ((tt - t0) / per + 0.5) % 1 - 0.5; inn = np.abs(ph * per) < dur / 2
        n_tr = int(np.unique(np.round((tt[inn] - t0) / per)).size)
        exp_snr = kk ** 2 / sd * np.sqrt(inn.sum())
        t1 = time.time(); B = bls_top(tt, ff); t2 = time.time(); W = tls_top(tt, ff)
        row = dict(star=int(s), k=k, kind='inj', period=per, t0=t0, dur=dur, rp_rs=kk, exp_snr=exp_snr, n_tr=n_tr, bls=B, tls=W,
                   bls_hit=bool_(B['period'], B['t0'], per, t0, dur), tls_hit=bool_(W['period'], W['t0'], per, t0, dur),
                   bls_seconds=t2 - t1, tls_seconds=time.time() - t2, seconds=time.time() - t1)
        open(OUT, 'a').write(json.dumps(row) + '\n')
        print(s, k, f'SNRexp={exp_snr:.1f}', 'BLS', row['bls_hit'], 'TLS', row['tls_hit'], f"{row['bls_seconds']:.0f}s/{row['tls_seconds']:.0f}s", flush=True)
print('finished', flush=True)
