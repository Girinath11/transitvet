"""Full-pipeline injection test on held-out TESS test stars, scored by every model set on the SAME injected curves.
The search, views and check numbers come from the tool; each set's GB + Mamba-2 + Transformer + combiner then scores
the recovered injected planet. usage: python inj_eval.py PART NPARTS N_PER_STAR"""
import sys, os, json, glob, gzip, pickle, time, numpy as np, joblib, torch, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/user/tv/twin'); sys.path.insert(0, '/home/user/transitvet'); sys.path.insert(0, '/home/user/tv/rb')
import feats as F
from transitvet import pipeline as P, tv_models as M
import pandas as pd
torch.set_num_threads(1)
part, nparts, N = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
SETS = {n: joblib.load(f'/home/user/tv/twin/set_{n}.joblib') for n in ('shipped', 'control', 'star-blind')}
def load_nets(path, kind):
    mk = {'mamba': lambda: M.PatchMamba(d=64, drop=0.2), 'tf': lambda: M.PatchTransformer()}[kind]; out = []
    for sd in torch.load(path):
        m = mk(); m.load_state_dict(sd); m.eval(); out.append(m)
    return out
MODELS = {n: dict(gb=joblib.load(s['gb']), mamba=load_nets(s['mamba'], 'mamba'), tf=load_nets(s['tf'], 'tf'), comb=s['comb']) for n, s in SETS.items()}
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
def score(rec):
    df = pd.DataFrame([{k: rec.get(k, np.nan) for k in F.FEATS}]); x = F.X(df)
    g = torch.tensor(np.asarray(rec['global_astronet'], np.float32))[None]; l = torch.tensor(np.asarray(rec['local_astronet'], np.float32))[None]
    out = {}
    for n, m in MODELS.items():
        with torch.no_grad():
            z = [lg(np.mean([q.predict_proba(x)[:, 1] for q in m['gb']])), lg(np.mean([torch.sigmoid(q(g, l)).item() for q in m['mamba']])),
                 lg(np.mean([torch.sigmoid(q(g, l)).item() for q in m['tf']]))]
        out[n] = float(m['comb'].predict_proba(np.array([z]))[0, 1])
    return out
import inj as I          # inject(), draw_snr(), star_data() from the earlier injection test
toi = pd.read_csv('/home/user/tv/rb/tess_toi_signals.csv'); hostlab = toi.groupby('tid').label.max()
stars = sorted(int(f.split('_')[1].split('.')[0]) for f in os.listdir('/home/user/tv/inj/cache'))
test_cache = sorted(int(f.split('.')[0]) for f in os.listdir('/home/user/tv/twin/cache_test'))
stars = sorted(set(stars) | set(test_cache))[part::nparts]
sc = P.Scorer(); rng = np.random.default_rng(700 + part)
OUT = f'/home/user/tv/twin/inj_{part}.jsonl'
done = {json.loads(l)['star'] for l in open(OUT)} if os.path.exists(OUT) else set()
for s in stars:
    if s in done: continue
    try:
        if os.path.exists(f'/home/user/tv/inj/cache/TIC_{s}.pkl.gz'): d = I.star_data(f'TIC {s}', 'tess'); segs, meta, star, gaia = d['segs'], d['meta'], d['star'], d['gaia']
        else:
            d = pickle.load(gzip.open(f'/home/user/tv/twin/cache_test/{s}.pkl.gz')); segs, meta = d['segs'], d['meta']
            from transitvet import extras as E, gaia as GA
            gj = json.load(open('/home/user/tv/rb/gaia_feats.json')); star = E.star_props(f'TIC {s}', 'tess'); gaia = gj.get(str(s)) or {}
    except Exception as e:
        print('skip', s, e, flush=True); continue
    segs = segs[:4]
    tt = np.concatenate([x[0] for x in segs]); span = float(tt.max() - tt.min())
    ft, ff = P.flatten_for_search(segs); sd = 1.4826 * np.median(np.abs(ff - np.median(ff)))
    for k in range(N):
        per, rp, rp_rs, a_rs, inc, b = I.draw_snr(rng, span, star.get('star_rad', np.nan), sd, ft.size)
        per = min(per, 40.0); t0 = float(tt.min() + rng.uniform(0, per)); t1 = time.time()
        try:
            res = P.run(I.inject(segs, per, t0, rp_rs, a_rs, inc), dict(meta, _pixel=False, _star=star, _gaia=gaia), sc, lambda m: None)
        except Exception as e:
            print('fail', s, k, e, flush=True); continue
        hit = None
        for r in res['signals']:
            if any(abs(r['period'] - per * m) / (per * m) < 0.01 for m in (1, 0.5, 2)): hit = r; break
        ph = ((ft - t0) / per + 0.5) % 1 - 0.5; dur = per / np.pi * np.arcsin(min(1, np.sqrt((1 + rp_rs) ** 2 - b ** 2) / a_rs))
        n_in = int((np.abs(ph * per) < dur / 2).sum())
        row = dict(star=s, k=k, host_label=float(hostlab.get(s, np.nan)), teff=star.get('star_teff'), period=per, rp_re=rp,
                   exp_snr=rp_rs ** 2 / sd * np.sqrt(max(n_in, 0)), found=hit is not None, seconds=time.time() - t1)
        if hit is not None: row['scores'] = score(hit)
        with open(OUT, 'a') as fh: fh.write(json.dumps(row) + '\n')
        print(s, k, 'found' if hit else 'missed', row.get('scores'), f"{row['seconds']:.0f}s", flush=True)
print('finished', flush=True)
