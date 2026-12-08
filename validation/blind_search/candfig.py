import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
def fold(a, name, lab):
    d = np.load(f'k2/fold_354944123_{name}.npz'); x, f = d['x'], (d['f'] - 1) * 1e6
    w = np.abs(x) < 8; a.plot(x[w], f[w], ',', color='0.75', rasterized=True)
    b = np.arange(-8, 8.01, 0.5); i = np.digitize(x[w], b)
    bb = np.array([[x[w][i == k].mean(), np.mean(f[w][i == k]), np.std(f[w][i == k]) / np.sqrt((i == k).sum())] for k in np.unique(i) if (i == k).sum() > 5])
    a.errorbar(bb[:, 0], bb[:, 1], bb[:, 2], fmt='o', ms=3.5, color='k', lw=0.8)
    a.set_ylim(-2600, 1600); a.axhline(0, color='0.5', lw=0.6); a.set_xlabel('hours from mid-transit'); a.set_title(lab, fontsize=9)
fold(ax[0], 'SPOC', '(a) SPOC 2-min, folded at 18.908 d'); ax[0].set_ylabel('flux change (ppm)')
fold(ax[1], 'QLP', '(b) QLP (independent), same fold')
for name, m, c, off in [('SPOC', 'o', 'k', -8), ('QLP', 's', '0.45', 0), ('TESS-SPOC', '^', '0.7', 8)]:
    ev = np.load(f'k2/fold_354944123_{name}.npz')['ev']
    ax[2].errorbar(ev[:, 1] + off, ev[:, 2], ev[:, 3], fmt=m, ms=4.5, color=c, mec='k', mew=0.5, lw=0.8, label=name)
ax[2].axhline(0, color='0.5', lw=0.6); ax[2].axhline(1183, color='k', lw=0.8, ls='--')
ax[2].text(2300, 1230, 'SPOC mean 1183 ppm', ha='left', va='bottom', fontsize=8)
ax[2].set_xlabel('time of transit (BTJD, days)'); ax[2].set_ylabel('depth of single transit (ppm)')
ax[2].set_title('(c) every single transit, 2019 to 2025', fontsize=9); ax[2].legend(frameon=False, fontsize=8, loc='lower right')
fig.tight_layout(); fig.savefig('plots/TOI4342_18.9d_candidate.png', dpi=200)
