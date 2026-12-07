"""Class-conditional cross-conformal check (Vovk 2015) on the validation stars: K folds by star; each fold's signals are
scored by a combiner fitted on the other folds; a new signal gets, for each class, the p-value
p_c = (sum_k #{i in fold k, y_i = c : s_i >= s_k(x)} + 1) / (n_c + 1), with s = 1 - p for planets and p for false alarms,
and class c stays in the set if p_c > alpha. Compared on test stars with the split check (half A / half B)."""
import sys, json, joblib, numpy as np, warnings
warnings.filterwarnings('ignore')
exec(open('/home/user/tv/dr3/build_v5.py').read().split("gb = joblib.load('/home/user/tv/dr3/gb_DR3_lam0.0.joblib')")[0])
MD = '/home/user/tv/dr3/models_v5'
gb = joblib.load(f'{MD}/tess_gb.joblib'); gbp = lambda ms, df: np.mean([m.predict_proba(X(df, DR3))[:, 1] for m in ms], 0)
yv, yt = va.label.values.astype(int), te.label.values.astype(int)
Rv = dict(gb=gbp(gb, va), mamba=nets(f'{MD}/tess_mamba.pt', 'mamba', va), tf=nets(f'{MD}/tess_tf.pt', 'tf', va))
Rt = dict(gb=gbp(gb, te), mamba=nets(f'{MD}/tess_mamba.pt', 'mamba', te), tf=nets(f'{MD}/tess_tf.pt', 'tf', te))
Z = lambda R: np.column_stack([lg(R[k]) for k in ('gb', 'mamba', 'tf')]); Zv, Zt = Z(Rv), Z(Rt)
def cross(K, seed=0):
    stars = np.unique(va.star.values); rng = np.random.default_rng(seed); fold_of = dict(zip(rng.permutation(stars), np.arange(len(stars)) % K))
    f = np.array([fold_of[s] for s in va.star.values]); combs, cal = [], []
    for k in range(K):
        c = LogisticRegression(C=1.0).fit(Zv[f != k], yv[f != k]); pk = c.predict_proba(Zv[f == k])[:, 1]
        combs.append(c); cal.append(dict(s1=1 - pk[yv[f == k] == 1], s0=pk[yv[f == k] == 0]))
    return combs, cal
def pvals(combs, cal, Zx):
    n1 = sum(len(c['s1']) for c in cal); n0 = sum(len(c['s0']) for c in cal); c1 = np.zeros(len(Zx)); c0 = np.zeros(len(Zx))
    for c, k in zip(combs, cal):
        p = c.predict_proba(Zx)[:, 1]
        c1 += (k['s1'][None, :] >= (1 - p)[:, None]).sum(1); c0 += (k['s0'][None, :] >= p[:, None]).sum(1)
    return (c1 + 1) / (n1 + 1), (c0 + 1) / (n0 + 1)
out = {}
for K in (5, 10):
    combs, cal = cross(K); p1, p0 = pvals(combs, cal, Zt); in1, in0 = p1 > 0.05, p0 > 0.05
    keep, drop = in1 & ~in0, in0 & ~in1
    out[f'cross{K}'] = dict(cov_planets=float(in1[yt == 1].mean()), cov_false=float(in0[yt == 0].mean()), keep=int(keep.sum()), drop=int(drop.sum()),
                           person=int(len(yt) - keep.sum() - drop.sum()), planets_dropped=int((drop & (yt == 1)).sum()), false_kept=int((keep & (yt == 0)).sum()))
    print(K, out[f'cross{K}'], flush=True)
    if K == 5: joblib.dump(dict(combs=combs, cal=cal), '/home/user/tv/dr3/cross5.joblib')
# stability: the split check under 20 different half splits vs cross-conformal under 20 different fold assignments
st = {'split': [], 'cross5': []}
for sd in range(20):
    stars = np.unique(va.star.values); A = set(np.random.default_rng(100 + sd).choice(stars, len(stars) // 2, replace=False)); a = va.star.isin(A).values
    cc = LogisticRegression(C=1.0).fit(Zv[a], yv[a]); pb = cc.predict_proba(Zv[~a])[:, 1]; yb = yv[~a]
    q1, q0 = qhat(1 - pb[yb == 1], .05), qhat(pb[yb == 0], .05); ct = cc.predict_proba(Zt)[:, 1]
    i1, i0 = (1 - ct) <= q1, ct <= q0; st['split'].append(int(len(yt) - (i1 & ~i0).sum() - (i0 & ~i1).sum()))
    combs, cal = cross(5, 100 + sd); p1, p0 = pvals(combs, cal, Zt); i1, i0 = p1 > .05, p0 > .05
    st['cross5'].append(int(len(yt) - (i1 & ~i0).sum() - (i0 & ~i1).sum()))
out['person_over_20_splits'] = {k: dict(min=min(v), median=float(np.median(v)), max=max(v)) for k, v in st.items()}
print(out['person_over_20_splits']); json.dump(out, open('/home/user/tv/dr3/cross_conf.json', 'w'), indent=1)

# ---- save for the tool: 5 fold combiners + calibration scores, with each calibration signal's star group (Mondrian by Teff)
combs, cal = cross(5)
stars = np.unique(va.star.values); rng = np.random.default_rng(0); fold_of = dict(zip(rng.permutation(stars), np.arange(len(stars)) % 5))
f = np.array([fold_of[s] for s in va.star.values]); gv = grp(tic.reindex(va.star.values).Teff.values)
for k in range(5):
    m = f == k; cal[k]['g1'] = gv[m][yv[m] == 1]; cal[k]['g0'] = gv[m][yv[m] == 0]
conf = joblib.load(f'{MD}/conformal.joblib')
conf['tess']['cross'] = dict(combs=combs, cal=cal, K=5, note='class-conditional cross-conformal (Vovk 2015) over 5 folds of validation stars')
joblib.dump(conf, f'{MD}/conformal.joblib')
# star-aware (Mondrian) version on test stars
gt = grp(tic.reindex(te.star.values).Teff.values)
def pv_group(Zx, gx):
    p1 = np.zeros(len(Zx)); p0 = np.zeros(len(Zx))
    for g in ('cool', 'mid', 'hot'):
        m = gx == g
        if not m.any(): continue
        n1 = sum((c['g1'] == g).sum() for c in cal); n0 = sum((c['g0'] == g).sum() for c in cal); c1 = np.zeros(m.sum()); c0 = np.zeros(m.sum())
        for cb, c in zip(combs, cal):
            p = cb.predict_proba(Zx[m])[:, 1]
            c1 += (c['s1'][c['g1'] == g][None, :] >= (1 - p)[:, None]).sum(1); c0 += (c['s0'][c['g0'] == g][None, :] >= p[:, None]).sum(1)
        p1[m] = (c1 + 1) / (n1 + 1); p0[m] = (c0 + 1) / (n0 + 1)
    return p1, p0
for name, (p1, p0) in (('global', pvals(combs, cal, Zt)), ('star_aware', pv_group(Zt, gt))):
    i1, i0 = p1 > .05, p0 > .05; keep, drop = i1 & ~i0, i0 & ~i1; r = dict(keep=int(keep.sum()), drop=int(drop.sum()), person=int(len(yt) - keep.sum() - drop.sum()), by_group={})
    for g in ('cool', 'mid', 'hot'):
        m = gt == g
        r['by_group'][g] = dict(cov_pl=float(i1[m & (yt == 1)].mean()), cov_fa=float(i0[m & (yt == 0)].mean()), n_pl=int((m & (yt == 1)).sum()), n_fa=int((m & (yt == 0)).sum()), person=int((m & ~keep & ~drop).sum()))
    out['test_' + name] = r; print(name, r, flush=True)
json.dump(out, open('/home/user/tv/dr3/cross_conf.json', 'w'), indent=1)
