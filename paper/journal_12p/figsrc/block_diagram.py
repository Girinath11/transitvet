# Journal block diagram: classic black-and-white signal-processing style (differs from the conference figure).
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
plt.rcParams.update({'font.family': 'DejaVu Serif', 'mathtext.fontset': 'dejavuserif'})
fig, ax = plt.subplots(figsize=(12.6, 5.4)); ax.set_xlim(0, 126); ax.set_ylim(0, 54); ax.axis('off')
W, H = 15, 9
def box(x, y, title, sub=(), w=W, h=H, bold=False):
    ax.add_patch(Rectangle((x - w/2, y - h/2), w, h, fill=False, lw=1.8 if bold else 1.1))
    n = len(sub)
    ax.text(x, y + (1.6 if n else 0) + (0.8 if n == 2 else 0), title, ha='center', va='center', fontsize=9.5, weight='bold' if bold else 'normal')
    for i, t in enumerate(sub):
        ax.text(x, y - 0.9 - 2.2 * i + (0.8 if n == 2 else 0), t, ha='center', va='center', fontsize=7.6, style='italic')
def arrow(x1, y1, x2, y2, lab=None):
    ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='-|>', lw=1.0, color='k', shrinkA=0, shrinkB=0, mutation_scale=11))
    if lab: ax.text((x1 + x2)/2, y1 + 1.0, lab, ha='center', va='bottom', fontsize=9)
def line(xs, ys): ax.plot(xs, ys, color='k', lw=1.0)
def group(x0, y0, x1, y1, name):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=0.8, ls=(0, (4, 3))))
    ax.text(x0 + 0.8, y1 + 0.6, name, ha='left', va='bottom', fontsize=8.5, weight='bold')
# Row 1: detection front end (left to right)
y1 = 40; xs = [9, 30.5, 52, 73.5, 95, 117]
box(xs[0], y1, 'Light curve', ('Kepler / TESS',), w=13)
box(xs[1], y1, 'Pre-processing', ('quality mask,', '30-min binning'))
box(xs[2], y1, 'Detrending', ('robust biweight,', '1-day window'))
box(xs[3], y1, 'Periodic search', ('BLS (box matched', 'filter)'))
box(xs[4], y1, 'Threshold', ('SNR $\\geq$ 7.1,', 'mask and repeat'))
box(xs[5], y1, 'Phase folding', ('2,001 + 201 bins',), w=13)
arrow(xs[0] + 6.5, y1, xs[1] - 7.5, y1, '$f(t)$')
arrow(xs[1] + 7.5, y1, xs[2] - 7.5, y1, '$x[n]$')
arrow(xs[2] + 7.5, y1, xs[3] - 7.5, y1, '$g[n]$')
arrow(xs[3] + 7.5, y1, xs[4] - 7.5, y1, 'SNR')
arrow(xs[4] + 7.5, y1, xs[5] - 6.5, y1, '$P, t_0, D$')
group(21, 33.5, 103.4, 47.5, 'A. Detection front end')
# Features (right column, row 2)
yb = 16
box(117, yb, 'Features', ('folded views,', 'diagnostics, star', 'context (Gaia DR3)'), w=15, h=13.5)
arrow(117, y1 - H/2, 117, yb + 6)
# Classifier bank
xc = 87; ys = (25, 16, 7)
box(xc, ys[0], 'Gradient boosting', (), w=18, h=6)
box(xc, ys[1], 'Mamba-2', (), w=18, h=6)
box(xc, ys[2], 'Transformer', (), w=18, h=6)
line([109.5, 101.5], [yb, yb]); line([101.5, 101.5], [ys[2], ys[0]])
for y in ys: arrow(101.5, y, xc + 9, y)
group(75.5, 2.5, 104, 30.5, 'B. Classifier bank')
# Fusion and decision
cx, cy = 64, 16
ax.add_patch(Circle((cx, cy), 2.6, fill=False, lw=1.1)); ax.text(cx, cy, '$\\Sigma$', ha='center', va='center', fontsize=13)
for y in ys: arrow(xc - 9, y, cx + (2.6 if y == cy else 1.9), cy + (0 if y == cy else (1.8 if y > cy else -1.8)))
ax.text(cx, cy - 4.6, 'logistic fusion', ha='center', fontsize=7.6, style='italic')
box(46, cy, 'Conformal layer', ('reject option,', '$\\alpha$ = 0.05'), w=16)
arrow(cx - 2.6, cy, 46 + 8, cy, '$p$')
box(24, cy, 'Decision', ('keep / drop /', 'defer to a person'), w=16, bold=True)
arrow(46 - 8, cy, 24 + 8, cy)
group(14, 6.5, 72.5, 25.5, 'C. Fusion and decision')
fig.savefig('../figures/fig_block_journal.png', dpi=300, bbox_inches='tight', facecolor='white')
