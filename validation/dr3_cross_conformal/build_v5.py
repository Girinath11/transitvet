"""Model set v5 (TESS): gradient boosting reads Gaia DR3 (chosen by 5-fold CV on non-test stars), then calibrator, combiner,
conformal check (and star-aware groups) and the star-blind set are refitted exactly as before, on the validation stars."""
import sys, json, joblib, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/user/tv/twin'); sys.path.insert(0, '/home/user/transitvet')
exec(open('/home/user/tv/dr3/train_dr3.py').read().split('tr, va, te = F.real')[0])
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from transitvet import tv_models as M
MD = '/home/user/tv/dr3/models_v5'
va, te = add3(F.real('val')), add3(F.real('test'))
tic = pd.concat([pd.read_csv('/home/user/tv/rb/tic_props.csv'), pd.read_csv('/home/user/tv/rb/tic_props_train.csv')]).drop_duplicates('ID').set_index('ID')
npz = np.load('/mnt/project-files/transitvet-data/tess/transitvet_tess_toi.npz')
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
def nets(path, kind, df):
    g, l = torch.tensor(npz['global_astronet'][df.npz_ix.values]), torch.tensor(npz['local_astronet'][df.npz_ix.values]); ps = []
    mk = {'mamba': lambda: M.PatchMamba(d=64, drop=0.2), 'tf': lambda: M.PatchTransformer()}[kind]
    for sd in torch.load(path):
        m = mk(); m.load_state_dict(sd); m.eval()
        with torch.no_grad(): ps.append(np.concatenate([torch.sigmoid(m(g[i:i + 256], l[i:i + 256])).numpy() for i in range(0, len(g), 256)]))
    return np.mean(ps, 0)
def qhat(s, a):
    n = len(s); k = int(np.ceil((n + 1) * (1 - a))); return np.inf if k > n else float(np.sort(s)[k - 1])
def grp(t): t = np.asarray(t, float); return np.where(t < 5500, 'cool', np.where(t >= 6500, 'hot', 'mid'))
gb = joblib.load('/home/user/tv/dr3/gb_DR3_lam0.0.joblib'); joblib.dump(gb, f'{MD}/tess_gb.joblib')
gbp = lambda ms, df: np.mean([m.predict_proba(X(df, DR3))[:, 1] for m in ms], 0)
yv, yt = va.label.values.astype(int), te.label.values.astype(int)
Rv = dict(gb=gbp(gb, va), mamba=nets(f'{MD}/tess_mamba.pt', 'mamba', va), tf=nets(f'{MD}/tess_tf.pt', 'tf', va))
Rt = dict(gb=gbp(gb, te), mamba=nets(f'{MD}/tess_mamba.pt', 'mamba', te), tf=nets(f'{MD}/tess_tf.pt', 'tf', te))
cal = joblib.load(f'{MD}/calibrators.joblib'); cal['tess_gb'] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip').fit(Rv['gb'], yv); joblib.dump(cal, f'{MD}/calibrators.joblib')
Z = lambda R: np.column_stack([lg(R[k]) for k in ('gb', 'mamba', 'tf')])
comb = joblib.load(f'{MD}/combiner.joblib'); comb['tess'] = LogisticRegression(C=1.0).fit(Z(Rv), yv); joblib.dump(comb, f'{MD}/combiner.joblib')
pt = comb['tess'].predict_proba(Z(Rt))[:, 1]
# conformal: combiner on half A of the validation stars, cut-offs on half B (same split as before)
stars = np.unique(va.star.values); A = set(np.random.default_rng(0).choice(stars, len(stars) // 2, replace=False)); a = va.star.isin(A).values
cc = LogisticRegression(C=1.0).fit(Z(Rv)[a], yv[a]); pb = cc.predict_proba(Z(Rv)[~a])[:, 1]; yb = yv[~a]
conf = joblib.load(f'{MD}/conformal.joblib')
alphas = {al: dict(q1=qhat(1 - pb[yb == 1], al), q0=qhat(pb[yb == 0], al)) for al in (0.05, 0.1, 0.2)}
gb_ = grp(tic.reindex(va.star.values[~a]).Teff.values)
groups = {g: dict(q1=qhat(1 - pb[(yb == 1) & (gb_ == g)], 0.05), q0=qhat(pb[(yb == 0) & (gb_ == g)], 0.05), n_pl=int(((yb == 1) & (gb_ == g)).sum()), n_fa=int(((yb == 0) & (gb_ == g)).sum())) for g in ('cool', 'mid', 'hot')}
conf['tess'] = dict(combiner=cc, alphas=alphas, n_calib=int((~a).sum()), groups={0.05: groups}, group_edges_teff=[5500.0, 6500.0]); joblib.dump(conf, f'{MD}/conformal.joblib')
ct = cc.predict_proba(Z(Rt))[:, 1]; q = alphas[0.05]; in1, in0 = (1 - ct) <= q['q1'], ct <= q['q0']
res = dict(test_prauc=float(ap(yt, pt)), single={k: float(ap(yt, v)) for k, v in Rt.items()}, weights=[round(float(w), 3) for w in comb['tess'].coef_[0]],
           cov_planets=float(in1[yt == 1].mean()), cov_false=float(in0[yt == 0].mean()), keep=int((in1 & ~in0).sum()), drop=int((in0 & ~in1).sum()),
           person=int(len(yt) - (in1 & ~in0).sum() - (in0 & ~in1).sum()), alphas=alphas, groups=groups)
# star-blind set with DR3
sbg = joblib.load('/home/user/tv/dr3/gb_DR3_lam0.5.joblib'); joblib.dump(sbg, f'{MD}/starblind/tess_gb.joblib')
Sv = dict(gb=gbp(sbg, va), mamba=nets(f'{MD}/starblind/tess_mamba.pt', 'mamba', va), tf=nets(f'{MD}/starblind/tess_tf.pt', 'tf', va))
St = dict(gb=gbp(sbg, te), mamba=nets(f'{MD}/starblind/tess_mamba.pt', 'mamba', te), tf=nets(f'{MD}/starblind/tess_tf.pt', 'tf', te))
sc = LogisticRegression(C=1.0).fit(Z(Sv), yv); joblib.dump({'tess': sc}, f'{MD}/starblind/combiner.joblib')
res['starblind_test_prauc'] = float(ap(yt, sc.predict_proba(Z(St))[:, 1]))
man = json.load(open(f'{MD}/manifest.json')); man['feats_extra']['tess'] = GA.FEATS3; man['gaia_release'] = {'tess': 3}; man['built_v5'] = '2026-12-07'
man['models']['tess_gb'] = dict(feats='FEATS + new checks + Gaia DR3 (transitvet/gaia.py version=3)', test_prauc=round(res['single']['gb'], 4))
man['models']['tess_combined'] = dict(test_prauc=round(res['test_prauc'], 4), coef_gb_mamba_tf=res['weights'])
man['note'] += ' v5 (7 Dec 2026): the TESS gradient-boosting model reads Gaia DR3 (adds RUWE, image-shape scores, non-single-star flag, RV-scatter test, variability); calibrator, combiner, conformal check and star-blind set refitted on the same validation stars.'
json.dump(man, open(f'{MD}/manifest.json', 'w'), indent=1)
print(json.dumps(res, indent=1, default=str)); json.dump(res, open('/home/user/tv/dr3/v5_results.json', 'w'), indent=1, default=str)
