"""BLS vs TLS on the same curves: false alarms on inverted curves, recovery at an equal 10% false-alarm rate, paired by star."""
import json, glob, numpy as np
R = [json.loads(l) for f in sorted(glob.glob('/home/user/tv/tls/res_*.jsonl')) for l in open(f)]
inv = [r for r in R if r['kind'] == 'inverted']; inj = [r for r in R if r['kind'] == 'inj']
stars = sorted({r['star'] for r in inv})
ib, it = np.array([r['bls']['snr'] for r in inv]), np.array([r['tls']['sde'] for r in inv])
out = dict(n_stars=len(stars), n_inverted=len(inv), n_injected=len(inj),
           FA_bls_7p1=float((ib >= 7.1).mean()), FA_tls_sde9=float((it >= 9).mean()), FA_tls_sde7=float((it >= 7).mean()))
# equal false-alarm rate: cut = 90th percentile of each detector's top peak on inverted curves (10% pass)
cb, ct = float(np.quantile(ib, 0.9)), float(np.quantile(it, 0.9)); out.update(cut_bls=cb, cut_tls=ct)
fb = np.array([r['bls_hit'] and r['bls']['snr'] >= cb for r in inj]); ft = np.array([r['tls_hit'] and r['tls']['sde'] >= ct for r in inj])
fb0 = np.array([r['bls_hit'] and r['bls']['snr'] >= 7.1 for r in inj]); ft0 = np.array([r['tls_hit'] and r['tls']['sde'] >= 9 for r in inj])
out.update(found_bls_equalFA=int(fb.sum()), found_tls_equalFA=int(ft.sum()), only_bls=int((fb & ~ft).sum()), only_tls=int((ft & ~fb).sum()),
           found_bls_std=int(fb0.sum()), found_tls_std=int(ft0.sum()), right_period_bls=int(sum(r['bls_hit'] for r in inj)), right_period_tls=int(sum(r['tls_hit'] for r in inj)))
st = np.array([r['star'] for r in inj]); rng = np.random.default_rng(0); us = np.unique(st); d = []
for _ in range(2000):
    s = rng.choice(us, us.size); ix = np.concatenate([np.where(st == x)[0] for x in s]); d.append(ft[ix].sum() - fb[ix].sum())
out['diff_tls_minus_bls_CI'] = [float(np.quantile(d, .025)), float(np.quantile(d, .975))]
snr = np.array([r['exp_snr'] for r in inj]); bins = [3, 7, 10, 15, 25, 45]; out['by_snr'] = []
for a, b in zip(bins[:-1], bins[1:]):
    m = (snr >= a) & (snr < b); out['by_snr'].append(dict(snr=f'{a}-{b}', n=int(m.sum()), bls=int(fb[m].sum()), tls=int(ft[m].sum())))
out['median_seconds'] = dict(bls=float(np.median([r['bls_seconds'] for r in inj])), tls=float(np.median([r['tls_seconds'] for r in inj])))
print(json.dumps(out, indent=1)); json.dump(out, open('/home/user/tv/tls/tls_results.json', 'w'), indent=1)
