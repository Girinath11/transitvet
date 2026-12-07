"""Full model sets (GB + Mamba-2 + Transformer + logistic combiner fitted on validation stars), with and without twins.
Metrics: real test PR-AUC (bootstrap by star), and on held-out test-star twins: pair accuracy, binary twins rejected,
planet twins kept by host type, and the host-bias AUC (0.5 = the score of an injected planet does not depend on the host)."""
import sys, json, joblib, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/user/tv/twin'); sys.path.insert(0, '/home/user/transitvet')
import feats as F
from transitvet import tv_models as M
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
torch.set_num_threads(4)
MD = '/home/user/transitvet/transitvet/models'
npz = np.load('/mnt/project-files/transitvet-data/tess/transitvet_tess_toi.npz')
va, te = F.real('val'), F.real('test'); tt = F.twins('/home/user/tv/twin/ttwins_*.pkl')
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
def views(df, real):
    if real: return torch.tensor(npz['global_astronet'][df.npz_ix.values]), torch.tensor(npz['local_astronet'][df.npz_ix.values])
    return torch.tensor(np.stack(df.global_astronet.values).astype(np.float32)), torch.tensor(np.stack(df.local_astronet.values).astype(np.float32))
def net_p(path, kind, g, l):
    mk = {'mamba': lambda: M.PatchMamba(d=64, drop=0.2), 'tf': lambda: M.PatchTransformer()}[kind]; ps = []
    for sd in torch.load(path):
        m = mk(); m.load_state_dict(sd); m.eval()
        with torch.no_grad(): ps.append(np.concatenate([torch.sigmoid(m(g[i:i + 256], l[i:i + 256])).numpy() for i in range(0, len(g), 256)]))
    return np.mean(ps, 0)
def raw(set_, df, real):
    g, l = views(df, real)
    return np.column_stack([lg(np.mean([m.predict_proba(F.X(df))[:, 1] for m in joblib.load(set_['gb'])], 0)),
                            lg(net_p(set_['mamba'], 'mamba', g, l)), lg(net_p(set_['tf'], 'tf', g, l))])
def boot(y, p, s, n=1000):
    rng = np.random.default_rng(0); us = np.unique(s); idx = {u: np.where(s == u)[0] for u in us}; v = []
    for _ in range(n):
        ii = np.concatenate([idx[u] for u in rng.choice(us, us.size)]); v.append(ap(y[ii], p[ii]))
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
SETS = {
 'shipped': dict(gb=f'{MD}/tess_gb.joblib', mamba=f'{MD}/tess_mamba.pt', tf=f'{MD}/tess_tf.pt'),
 'control (real-only fine-tune)': dict(gb='gb_lam0.0.joblib', mamba='tess_mamba_real.pt', tf='tess_tf_real.pt'),
 'star-blind (twins)': dict(gb=f'gb_lam{sys.argv[1] if len(sys.argv) > 1 else "1.0"}.joblib', mamba='tess_mamba_twin.pt', tf='tess_tf_twin.pt'),
}
res = {}
for name, st in SETS.items():
    Zv, Zt, Zw = raw(st, va, True), raw(st, te, True), raw(st, tt, False)
    c = LogisticRegression(C=1.0).fit(Zv, va.label.astype(int))
    pt, pw = c.predict_proba(Zt)[:, 1], c.predict_proba(Zw)[:, 1]
    y = te.label.values.astype(int)
    d = tt.assign(p=pw); pl = d[d.label == 1].set_index('pair'); eb = d[d.label == 0].set_index('pair'); pc = pl.index.intersection(eb.index)
    r = dict(test_prauc=float(ap(y, pt)), test_prauc_ci=boot(y, pt, te.star.values),
             single=dict(zip(['gb', 'mamba', 'tf'], [float(ap(y, Zt[:, j])) for j in range(3)])),
             weights=[round(float(w), 3) for w in c.coef_[0]],
             pair_acc=float((pl.loc[pc].p > eb.loc[pc].p).mean()), binary_twin_rejected=float((eb.p < 0.5).mean()),
             planet_kept_planet_hosts=float((pl[pl.host_label == 1].p > 0.5).mean()), planet_kept_FA_hosts=float((pl[pl.host_label == 0].p > 0.5).mean()),
             host_bias_auc=float(auc(pl.host_label, pl.p)), n_twin_pairs=int(len(pc)), n_twin_stars=int(tt.star.nunique()))
    for kd in ('V', 'secondary', 'oddeven'):
        r[f'rejected_{kd}'] = float((d[(d.label == 0) & (d.kind == kd)].p < 0.5).mean())
    res[name] = r; print(name, json.dumps(r), flush=True)
    joblib.dump(dict(st, comb=c), f"/home/user/tv/twin/set_{name.split()[0]}.joblib")
json.dump(res, open('/home/user/tv/twin/eval_results.json', 'w'), indent=1)
