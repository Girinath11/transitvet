import pandas as pd, numpy as np, json, sys
def qhat(s, a):
    n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if k > n else float(np.sort(s)[k - 1])
def group(teff):
    teff = np.asarray(teff, float)
    return np.where(teff < 5500, 'cool', np.where(teff >= 6500, 'hot', 'mid'))
GLOBAL = {'kepler': (0.7106528587149143, 0.24525048010823902), 'tess': (0.788930397893737, 0.9116267345026443)}
res = {}
for mis in sys.argv[1:]:
    t = pd.read_csv(f'scores_{mis}.csv'); t['g'] = group(t.teff)
    v = t[t.split == 'val']; stars = np.unique(v.star.values); A = set(np.random.default_rng(0).choice(stars, len(stars) // 2, replace=False))
    b = v[~v.star.isin(A)]
    cuts = {}
    for g in ('cool', 'mid', 'hot'):
        bg = b[b.g == g]
        cuts[g] = dict(q1=qhat(1 - bg.conf_p[bg.label == 1].values, 0.05), q0=qhat(bg.conf_p[bg.label == 0].values, 0.05),
                       n_pl=int((bg.label == 1).sum()), n_fa=int((bg.label == 0).sum()))
    te = t[t.split == 'test'].copy(); p = te.conf_p.values; y = te.label.values
    q1g, q0g = GLOBAL[mis]
    out = {'cutoffs': cuts}
    for name, Q1, Q0 in (('global', np.full(len(te), q1g), np.full(len(te), q0g)),
                         ('star_aware', te.g.map(lambda g: cuts[g]['q1']).values, te.g.map(lambda g: cuts[g]['q0']).values)):
        in1 = (1 - p) <= Q1; in0 = p <= Q0
        keep, drop = in1 & ~in0, in0 & ~in1
        r = dict(cov_planets=round(in1[y == 1].mean(), 4), cov_false=round(in0[y == 0].mean(), 4), keep=int(keep.sum()), drop=int(drop.sum()),
                 person=int(len(te) - keep.sum() - drop.sum()), planets_dropped=int((drop & (y == 1)).sum()), false_kept=int((keep & (y == 0)).sum()), by_group={})
        for g in ('cool', 'mid', 'hot'):
            m = te.g.values == g
            r['by_group'][g] = dict(n=int(m.sum()), n_pl=int((m & (y == 1)).sum()), cov_pl=round(in1[m & (y == 1)].mean(), 3) if (m & (y == 1)).any() else None,
                                    n_fa=int((m & (y == 0)).sum()), cov_fa=round(in0[m & (y == 0)].mean(), 3) if (m & (y == 0)).any() else None,
                                    planets_dropped=int((drop & m & (y == 1)).sum()), person=int((m & ~keep & ~drop).sum()))
        out[name] = r
    res[mis] = out
    print(mis, json.dumps(out, indent=1, default=str))
json.dump(res, open(f'star_aware_{"_".join(sys.argv[1:])}.json', 'w'), indent=1, default=str)
