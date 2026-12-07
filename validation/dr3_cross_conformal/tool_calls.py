"""Tool-level 95% check on TESS test stars with v5: cross-conformal calls, plus score-vs-check disagreements sent to a person (as the tool does)."""
src = open('/home/user/tv/dr3/cross_conf.py').read(); exec(src[:src.index('def cross(')])
cx = joblib.load(f'{MD}/conformal.joblib')['tess']['cross']; comb = joblib.load(f'{MD}/combiner.joblib')['tess']
pc = comb.predict_proba(Zt)[:, 1]
pk = np.column_stack([c.predict_proba(Zt)[:, 1] for c in cx['combs']])
n1 = sum(len(c['s1']) for c in cx['cal']); n0 = sum(len(c['s0']) for c in cx['cal'])
c1 = sum((c['s1'][None, :] >= (1 - pk[:, [k]])).sum(1) for k, c in enumerate(cx['cal'])); c0 = sum((c['s0'][None, :] >= pk[:, [k]]).sum(1) for k, c in enumerate(cx['cal']))
p1, p0 = (c1 + 1) / (n1 + 1), (c0 + 1) / (n0 + 1); i1, i0 = p1 > .05, p0 > .05
keep, drop = i1 & ~i0, i0 & ~i1
keep2, drop2 = keep & (pc >= .5), drop & (pc < .5)
r = dict(sets=dict(keep=int(keep.sum()), drop=int(drop.sum())), tool=dict(keep=int(keep2.sum()), drop=int(drop2.sum()), person=int(len(yt) - keep2.sum() - drop2.sum()),
         planets_kept=float(1 - (drop2 & (yt == 1)).sum() / (yt == 1).sum()), false_not_kept=float(1 - (keep2 & (yt == 0)).sum() / (yt == 0).sum())),
         combined_prauc=float(__import__('sklearn.metrics', fromlist=['x']).average_precision_score(yt, pc)),
         at05=dict(FA_caught=int(((pc < .5) & (yt == 0)).sum()), PL_kept=int(((pc >= .5) & (yt == 1)).sum())))
print(r); json.dump(r, open('tool_calls.json', 'w'), indent=1)
