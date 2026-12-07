import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
e = json.load(open('eval_results.json')); j = json.load(open('inj_summary.json'))
S, B = e['shipped'], e['star-blind (twins)']
fig, ax = plt.subplots(1, 2, figsize=(3.6, 2.3), gridspec_kw=dict(width_ratios=[3, 2]))
lab = ['Planet\nhosts', 'False-alarm\nhosts', 'Binary dips\nrejected']
a = [S['planet_kept_planet_hosts'], S['planet_kept_FA_hosts'], S['binary_twin_rejected']]
b = [B['planet_kept_planet_hosts'], B['planet_kept_FA_hosts'], B['binary_twin_rejected']]
x = np.arange(3); w = 0.38
ax[0].bar(x - w / 2, a, w, color='#7a7a7a', label='Main score'); ax[0].bar(x + w / 2, b, w, color='#1f5aa6', label='Star-blind')
ax[0].set_xticks(x); ax[0].set_xticklabels(lab); ax[0].set_title('Test-star twins (720 pairs)', fontsize=7)
ax[0].set_ylabel('Share kept (or rejected)', fontsize=6.5); fig.legend(fontsize=6, frameon=False, loc='upper center', ncol=2)
x2 = np.arange(2)
ax[1].bar(x2 - w / 2, [j['shipped']['kept_planet_hosts'], j['shipped']['kept_FA_hosts']], w, color='#7a7a7a')
ax[1].bar(x2 + w / 2, [j['star-blind']['kept_planet_hosts'], j['star-blind']['kept_FA_hosts']], w, color='#1f5aa6')
ax[1].set_xticks(x2); ax[1].set_xticklabels(lab[:2]); ax[1].set_title(f"Full tool ({j['found']} found planets)", fontsize=7)
for a_ in ax:
    a_.set_ylim(0, 1); a_.spines[['top', 'right']].set_visible(False); a_.tick_params(labelsize=5.5)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig('/home/user/transitvet/paper/figures/fig_starblind.png', dpi=300)
