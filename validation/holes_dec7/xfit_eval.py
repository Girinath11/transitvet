"""95% check calibrated on cross-fitted (out-of-fold) scores of all train+val TESS signals, applied to the shipped combined
score on test stars. Global and star-aware (cool/mid/hot) versions, against the current cross-conformal check."""
import json, glob, numpy as np, joblib
src = open('/home/user/tv/dr3/tool_calls.py').read(); exec(src[:src.index('pk = np.column_stack')])
R = [json.load(open(f)) for f in sorted(glob.glob('/home/user/tv/xfit/fold*.json'))]
po = np.concatenate([r['p'] for r in R]); yo = np.concatenate([r['y'] for r in R]); so = np.concatenate([r['star'] for r in R])
To = tic.reindex(so).Teff.values; go = grp(To); gt = grp(tic.reindex(te.star.values).Teff.values)
from sklearn.metrics import average_precision_score as ap
print('folds', len(R), 'out-of-fold signals', len(yo), 'PR-AUC', round(ap(yo, po), 4), {g: (int(((go == g) & (yo == 1)).sum()), int(((go == g) & (yo == 0)).sum())) for g in ('cool', 'mid', 'hot')})
s1, s0 = 1 - po[yo == 1], po[yo == 0]; g1, g0 = go[yo == 1], go[yo == 0]
def pvals(p, g=None):
    a1, a0 = (s1, s0) if g is None else (s1[g1 == g], s0[g0 == g])
    return (1 + (a1 >= 1 - p).sum()) / (1 + len(a1)), (1 + (a0 >= p).sum()) / (1 + len(a0))
out = {}
for name, aware in (('xfit_global', False), ('xfit_star_aware', True)):
    P1, P0 = np.array([pvals(p, g if aware else None) for p, g in zip(pc, gt)]).T
    i1, i0 = P1 > .05, P0 > .05; keep, drop = i1 & ~i0 & (pc >= .5), i0 & ~i1 & (pc < .5)
    r = dict(cov_pl=float(i1[yt == 1].mean()), cov_fa=float(i0[yt == 0].mean()), keep=int(keep.sum()), drop=int(drop.sum()), person=int(len(yt) - keep.sum() - drop.sum()),
             planets_dropped=int((drop & (yt == 1)).sum()), false_kept=int((keep & (yt == 0)).sum()), g={})
    for g in ('cool', 'mid', 'hot'):
        m = gt == g; r['g'][g] = dict(pl=round(float(i1[m & (yt == 1)].mean()), 3), fa=round(float(i0[m & (yt == 0)].mean()), 3), person=int((m & ~keep & ~drop).sum()))
    out[name] = r; print(name, r)
json.dump(out, open('/home/user/tv/xfit/xfit_eval.json', 'w'), indent=1)
joblib.dump(dict(s1=s1, s0=s0, g1=g1, g0=g0, n=int(len(yo))), '/home/user/tv/xfit/xfit_cal.joblib')
# mixed: planet side from cross-fitted star-aware scores (fixes hot-star planets), false-alarm side from the cross-conformal check
cx = joblib.load(f'{MD}/conformal.joblib')['tess']['cross']
pk = np.column_stack([c.predict_proba(Zt)[:, 1] for c in cx['combs']])
n0 = sum(len(c['s0']) for c in cx['cal']); c0 = sum((c['s0'][None, :] >= pk[:, [k]]).sum(1) for k, c in enumerate(cx['cal'])); P0x = (c0 + 1) / (n0 + 1)
P1, _ = np.array([pvals(p, g) for p, g in zip(pc, gt)]).T
i1, i0 = P1 > .05, P0x > .05; keep, drop = i1 & ~i0 & (pc >= .5), i0 & ~i1 & (pc < .5)
r = dict(cov_pl=float(i1[yt == 1].mean()), cov_fa=float(i0[yt == 0].mean()), keep=int(keep.sum()), drop=int(drop.sum()), person=int(len(yt) - keep.sum() - drop.sum()),
         planets_dropped=int((drop & (yt == 1)).sum()), false_kept=int((keep & (yt == 0)).sum()), g={})
for g in ('cool', 'mid', 'hot'):
    m = gt == g; r['g'][g] = dict(pl=round(float(i1[m & (yt == 1)].mean()), 3), fa=round(float(i0[m & (yt == 0)].mean()), 3), person=int((m & ~keep & ~drop).sum()))
out['mixed'] = r; print('mixed', r)
json.dump(out, open('/home/user/tv/xfit/xfit_eval.json', 'w'), indent=1)
