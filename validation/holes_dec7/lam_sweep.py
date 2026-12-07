"""Accuracy vs star-blindness: GB on DR3 inputs trained with twins at several weights lambda (and twin-only star inputs
masked variant). Real val/test PR-AUC and host-bias index H on test twins."""
src = open('/home/user/tv/dr3/train_dr3.py').read(); exec(src[:src.index('res, preds = {}, {}')])
trd, vad, ted, twd, ttd, cols = sets['DR3']; out = {}
for lam in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
    ms = fit(trd, twd, cols, lam); pt = P(ms, ted, cols); pw = P(ms, ttd, cols); dd = ttd.assign(p=pw); pl = dd[dd.label == 1]
    out[lam] = dict(val=float(ap(vad.label, P(ms, vad, cols))), test=float(ap(ted.label, pt)), H=float(auc(pl.host_label, pl.p)),
                    kept_FA=float((pl[pl.host_label == 0].p > .5).mean()), kept_PL=float((pl[pl.host_label == 1].p > .5).mean()), binary_rej=float((dd[dd.label == 0].p < .5).mean()))
    print(lam, out[lam], flush=True)
json.dump(out, open('lam_sweep.json', 'w'), indent=1)
