"""Download raw TESS light curves of training stars (for twin training). Skips cached; retries MAST."""
import sys, os, gzip, pickle, time, numpy as np, pandas as pd
sys.path.insert(0, '/home/user/transitvet'); from transitvet import pipeline as P
d = pd.read_csv('/home/user/tv/rb/tess_toi_signals.csv'); d = d[d.split == os.environ.get('SPLIT', 'train')]
lab = d.groupby('tid').label.max(); rng = np.random.default_rng(21)
stars = list(rng.permutation(lab[lab == 0].index.values)[:int(os.environ.get('NPER', 150))]) + list(rng.permutation(lab[lab == 1].index.values)[:int(os.environ.get('NPER', 150))])
stars = [s for i, s in enumerate(stars) if i % int(sys.argv[2]) == int(sys.argv[1])]
for s in stars:
    p = f"{os.environ.get('CACHE', 'cache')}/{s}.pkl.gz"
    if os.path.exists(p): continue
    for k in range(4):
        try:
            segs, meta = P.load_star(f'TIC {s}', 'tess')
            with gzip.open(p + '.tmp', 'wb') as fh: pickle.dump(dict(segs=segs, meta=meta), fh)
            os.replace(p + '.tmp', p); print('ok', s, flush=True); break
        except Exception as e:
            print('retry', s, str(e)[:80], flush=True); time.sleep(30 * (k + 1))
