import sys, pickle, gzip, os, numpy as np
sys.path.insert(0, '/home/user/transitvet'); os.environ.setdefault('TV_BLS_WORKERS', '1')
from transitvet import pipeline as P
p = 'segs.pkl.gz'
if os.path.exists(p): segs = pickle.load(gzip.open(p))
else: segs, meta = P.load_star('KIC 7215603', 'kepler'); pickle.dump(segs, gzip.open(p, 'wb'))
t, f = P.flatten_for_search(segs); print('points', t.size, 'span', t.max() - t.min(), flush=True)
sd = 1.4826 * np.median(np.abs(f - np.median(f))); print('robust sd ppm', sd * 1e6)
found, _ = P.bls_search(t, f, progress=lambda k, s: print('search', k, s, flush=True))
# power exactly at the known period
for per in (2.3643,):
    r = P._power(t, f, sd, np.linspace(per * 0.999, per * 1.001, 200), workers=1); i = int(np.nanargmax(r.power))
    print('at known period', r.period[i], 'depth ppm', r.depth[i] * 1e6, 'snr', r.depth_snr[i], 'dur', r.duration[i])
print('MIN_SNR', P.MIN_SNR, 'durations', P.SEARCH_DURATIONS)
