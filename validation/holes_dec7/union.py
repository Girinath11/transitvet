"""Can BLS and TLS together find more at the same false-alarm rate? Each top peak is turned into an empirical false-alarm
probability from the inverted curves (leave-one-star-out), and a planet counts if the detector with the smaller FAP has the
right period and the smaller FAP passes the cut set for a 10% false-alarm rate."""
import json, glob, numpy as np
R = [json.loads(l) for f in sorted(glob.glob('/home/user/tv/tls/res_*.jsonl')) for l in open(f)]
inv = [r for r in R if r['kind'] == 'inverted']; inj = [r for r in R if r['kind'] == 'inj']
ib = np.array([r['bls']['snr'] for r in inv]); it = np.array([r['tls']['sde'] for r in inv]); n = len(inv)
fap = lambda x, ref: (1 + (ref >= x).sum()) / (1 + len(ref))
# FA of the union rule on inverted curves (leave-one-out)
u_inv = np.array([min(fap(ib[i], np.delete(ib, i)), fap(it[i], np.delete(it, i))) for i in range(n)])
cut = np.quantile(u_inv, 0.10)   # 10% of noise-only curves pass
res = dict(cut=float(cut), fa=float((u_inv <= cut).mean()))
fb = [fap(r['bls']['snr'], ib) for r in inj]; ft = [fap(r['tls']['sde'], it) for r in inj]
hit = [(r['bls_hit'] if b <= t else r['tls_hit']) and min(b, t) <= cut for r, b, t in zip(inj, fb, ft)]
res['found_union'] = int(sum(hit)); res['n'] = len(inj)
print(res); json.dump(res, open('union.json', 'w'))
