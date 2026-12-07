import json, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = [json.loads(l) for f in glob.glob('/home/user/tv/wmf/res_*.jsonl') for l in open(f)]
inv = [r for r in R if r['kind'] == 'inverted']; inj = [r for r in R if r['kind'] == 'inj' and r['n_tr'] >= 3]
B = np.array([r['bls']['snr'] for r in inv]); M = np.array([r['wmf']['mes'] for r in inv])
fa = 0.10; tb, tm = np.quantile(B, 1 - fa), np.quantile(M, 1 - fa)
snr = np.array([r['exp_snr'] for r in inj]); star = np.array([r['star'] for r in inj])
db = np.array([r['bls_hit'] and r['bls']['snr'] > tb for r in inj]); dm = np.array([r['wmf_hit'] and r['wmf']['mes'] > tm for r in inj])
# paired: discordant pairs and star bootstrap of the difference
rng = np.random.default_rng(0); us = np.unique(star); diff = []
for _ in range(2000):
    s = rng.choice(us, us.size); idx = np.concatenate([np.where(star == x)[0] for x in s]); diff.append(dm[idx].sum() - db[idx].sum())
out = dict(n_inv=len(inv), n_inj=len(inj), stars=int(us.size), thr_bls=float(tb), thr_mes=float(tm), found_bls=int(db.sum()), found_mes=int(dm.sum()),
           only_mes=int((dm & ~db).sum()), only_bls=int((db & ~dm).sum()), diff_ci=[float(np.quantile(diff, .025)), float(np.quantile(diff, .975))],
           nominal_fa=dict(bls=float((B >= 7.1).mean()), mes=float((M >= 7.1).mean())))
print(out); json.dump(out, open('wmf_fig.json', 'w'), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(3.6, 2.0))
bins = [3, 7, 10, 15, 25, 80]; c = np.sqrt(np.array(bins[:-1]) * np.array(bins[1:]))
for d, lab, col, mk in ((db, 'BLS', '#7a7a7a', 'o'), (dm, 'Matched filter', '#1f5aa6', 's')):
    y = [d[(snr >= lo) & (snr < hi)].mean() if ((snr >= lo) & (snr < hi)).any() else np.nan for lo, hi in zip(bins[:-1], bins[1:])]
    ax[0].plot(c, y, marker=mk, color=col, label=lab, ms=3.5, lw=1.2)
ax[0].set_xscale('log'); ax[0].set_xticks([5, 10, 20, 40]); ax[0].set_xticklabels(['5', '10', '20', '40']); ax[0].minorticks_off(); ax[0].set_xlabel('Expected signal-to-noise ratio'); ax[0].set_ylabel('Share recovered')
ax[0].set_title(f'Equal false-alarm rate ({fa:.0%})', fontsize=7); ax[0].legend(fontsize=5.5, frameon=False); ax[0].set_ylim(-0.03, 1.03)
ax[1].bar([0, 1], [out['nominal_fa']['bls'], out['nominal_fa']['mes']], color=['#7a7a7a', '#1f5aa6'], width=0.6)
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(['BLS', 'Filter']); ax[1].set_ylim(0, 1)
ax[1].set_ylabel('Share of noise-only\ncurves above 7.1'); ax[1].set_title('False alarms at the 7.1 cut', fontsize=7)
for a in ax: a.spines[['top', 'right']].set_visible(False); a.tick_params(labelsize=6); a.xaxis.label.set_size(6.5); a.yaxis.label.set_size(6.5)
fig.tight_layout(); fig.savefig('/home/user/transitvet/paper/figures/fig_wmf.png', dpi=300)
