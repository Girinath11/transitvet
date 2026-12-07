import sys, pickle, gzip, os, numpy as np
sys.path.insert(0, '/home/user/transitvet'); os.environ.setdefault('TV_BLS_WORKERS', '2')
from transitvet import pipeline as P
segs = pickle.load(gzip.open('segs.pkl.gz')); t, f = P.flatten_for_search(segs)
found, _ = P.bls_search(t, f)
for s in found: print(round(s['period'], 4), round(s['depth_ppm']), round(s['bls_snr'], 1), s.get('unlike_dips', False))
