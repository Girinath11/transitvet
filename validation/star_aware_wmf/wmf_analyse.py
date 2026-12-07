import json, glob, numpy as np
R = [json.loads(l) for f in glob.glob('/home/user/tv/wmf/res_*.jsonl') for l in open(f)]
inv = [r for r in R if r['kind'] == 'inverted']; inj = [r for r in R if r['kind'] == 'inj' and r['n_tr'] >= 3]
print('stars (inverted runs):', len(inv), ' injections with >=3 dips:', len(inj))
b_inv = np.array([r['bls']['snr'] for r in inv]); m_inv = np.array([r['wmf']['mes'] for r in inv]); z_inv = np.array([r['wmf']['z'] for r in inv])
print('False-alarm rate at the nominal 7.1 cut: BLS SNR>=7.1: %.2f   WMF MES>=7.1: %.2f' % ((b_inv >= 7.1).mean(), (m_inv >= 7.1).mean()))
print('inverted top statistic, median: BLS %.1f  MES %.1f  z %.1f' % (np.median(b_inv), np.median(m_inv), np.median(z_inv)))
out = {}
for fa in (0.10, 0.05):
    thr = {k: float(np.quantile(v, 1 - fa)) for k, v in (('bls', b_inv), ('mes', m_inv), ('z', z_inv))}
    det = lambda r: dict(bls=r['bls_hit'] and r['bls']['snr'] > thr['bls'], mes=r['wmf_hit'] and r['wmf']['mes'] > thr['mes'],
                         z=r['wmfz_hit'] and r['wmf']['z'] > thr['z'])
    snr = np.array([r['exp_snr'] for r in inj]); D = [det(r) for r in inj]
    print(f'\nSame false-alarm rate {fa:.0%} on inverted curves; thresholds', {k: round(v, 2) for k, v in thr.items()})
    bins = [0, 7, 10, 15, 25, 1e9]
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (snr >= lo) & (snr < hi)
        if m.sum(): print(f'  exp SNR {lo:>4}-{hi if hi < 1e8 else "up":<4} n={m.sum():3d}  BLS {np.mean([D[i]["bls"] for i in np.where(m)[0]]):.2f}  WMF-MES {np.mean([D[i]["mes"] for i in np.where(m)[0]]):.2f}  WMF-CFAR {np.mean([D[i]["z"] for i in np.where(m)[0]]):.2f}')
    tot = {k: int(sum(d[k] for d in D)) for k in ('bls', 'mes', 'z')}
    print('  total found', tot, 'of', len(inj))
    out[fa] = dict(thr=thr, found=tot, n=len(inj))
json.dump(dict(n_inv=len(inv), n_inj=len(inj), nominal=dict(bls=float((b_inv >= 7.1).mean()), mes=float((m_inv >= 7.1).mean())), at_fa=out), open('wmf_summary.json', 'w'), indent=1)
