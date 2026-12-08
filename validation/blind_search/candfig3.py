import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False})
C = [('354944123_18.908', 'TOI-4342, P = 18.908 d', 9, 0.5), ('164767175_5.839', 'HIP 8152, P = 5.839 d', 12, 0.75),
     ('164767175_40.753', 'HIP 8152, P = 40.753 d', 10, 0.75), ('468979441_1.953', 'TOI-5493, P = 1.953 d (weak)', 6, 0.4)]
fig, ax = plt.subplots(2, 2, figsize=(5.6, 4.6)); ax = ax.ravel()
for a, (k, lab, win, bw) in zip(ax, C):
    lo = 0
    for name, m, c, off in [('SPOC', 'o', 'k', 0), ('QLP', 's', '0.55', 0)]:
        d = np.load(f'k2/fold_{k}_{name}.npz'); x, f = d['x'], (d['f'] - 1) * 1e6; w = np.abs(x) < win
        b = np.arange(-win, win + 1e-9, bw); i = np.digitize(x[w], b)
        bb = np.array([[x[w][i == j].mean(), np.mean(f[w][i == j]), np.std(f[w][i == j]) / np.sqrt((i == j).sum())] for j in np.unique(i) if (i == j).sum() > 5])
        bb[:, 1] -= np.median(bb[np.abs(bb[:, 0]) > win / 2, 1])
        a.errorbar(bb[:, 0], bb[:, 1], bb[:, 2], fmt=m, ms=3, color=c, lw=0.7, label=name, mfc=c if name == 'SPOC' else 'white')
        lo = min(lo, bb[:, 1].min())
    a.axhline(0, color='0.6', lw=0.6); a.set_title(lab, fontsize=9); a.set_xlabel('hours from mid-transit', fontsize=8)
    a.set_ylim(lo * 1.6, -lo * 0.9)
[ax[i].set_ylabel('flux change (ppm)') for i in (0, 2)]; ax[0].legend(frameon=False, fontsize=8, loc='lower left')
fig.tight_layout(); fig.savefig('plots/fig_newcands_2x2.png', dpi=220)
