"""Hot-star gap: conformal check with a threshold that depends on the star (conditional calibration in the spirit of
Gibbs, Cherian & Candes 2023: quantile regression of the nonconformity score on star features), against the global
and the group (Mondrian) cross-conformal checks. Calibration = out-of-fold scores of the 5 fold combiners on validation stars."""
src = open('/home/user/tv/dr3/cross_conf.py').read(); exec(src[:src.index('out = {}')])
from sklearn.linear_model import QuantileRegressor
combs, cal = cross(5)
stars = np.unique(va.star.values); rng = np.random.default_rng(0); fold_of = dict(zip(rng.permutation(stars), np.arange(len(stars)) % 5))
f = np.array([fold_of[s] for s in va.star.values])
pv = np.zeros(len(yv))
for k in range(5): pv[f == k] = combs[k].predict_proba(Zv[f == k])[:, 1]
pt = np.mean([c.predict_proba(Zt)[:, 1] for c in combs], 0)
Tv = tic.reindex(va.star.values).Teff.values.astype(float); Tt = tic.reindex(te.star.values).Teff.values.astype(float)
med = np.nanmedian(Tv); Tv = np.where(np.isfinite(Tv), Tv, med); Tt = np.where(np.isfinite(Tt), Tt, med)
def phi(T):
    x = np.clip((T - 5800) / 1000, -2.5, 3)
    return np.column_stack([x, np.clip(x - 0.7, 0, None)])   # linear + a hinge at 6500 K
gt = grp(Tt); out = {}
def report(name, in1, in0):
    keep, drop = in1 & ~in0, in0 & ~in1; r = dict(cov_pl=float(in1[yt == 1].mean()), cov_fa=float(in0[yt == 0].mean()), keep=int(keep.sum()), drop=int(drop.sum()), person=int(len(yt) - keep.sum() - drop.sum()), g={})
    for g in ('cool', 'mid', 'hot'):
        m = gt == g; r['g'][g] = dict(pl=round(float(in1[m & (yt == 1)].mean()), 3), fa=round(float(in0[m & (yt == 0)].mean()), 3), person=int((m & ~keep & ~drop).sum()))
    out[name] = r; print(name, r, flush=True)
a = 0.05
for lvl, nm in ((1 - a, 'qr95'), (1 - a + 0.015, 'qr965')):
    th = {}
    for c, s in ((1, 1 - pv), (0, pv)):
        m = yv == c; q = QuantileRegressor(quantile=lvl, alpha=0.0, solver='highs').fit(phi(Tv[m]), s[m]); th[c] = q
        print(nm, c, q.intercept_, q.coef_, flush=True)
    in1 = (1 - pt) <= th[1].predict(phi(Tt)); in0 = pt <= th[0].predict(phi(Tt))
    report(nm, in1, in0)
json.dump(out, open('cond_conf.json', 'w'), indent=1)
