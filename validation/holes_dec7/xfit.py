"""Cross-fitted calibration scores for TESS (fixes the hot-star gap: validation alone holds only 5 hot-star planets).
Train+val stars (never test) are cut into 5 folds by star. For fold k the whole TESS stack is refitted on the other folds
exactly as shipped (GB on DR3 inputs, 5 seeds; Mamba-2 and Transformer fine-tuned from the Kepler weights, 5 seeds each, early
stopping on an inner 15% of stars; logistic combiner on raw log-odds fitted on that inner part), and fold k is scored once.
Output: out-of-fold combined scores for every train+val signal (~1,500, 47 hot-star planets).  usage: python xfit.py K"""
import sys, os, json, numpy as np, torch, torch.nn.functional as Fn, joblib, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/user/tv/twin'); sys.path.insert(0, '/home/user/transitvet')
src = open('/home/user/tv/dr3/train_dr3.py').read(); exec(src[:src.index('tr, va, te = F.real')])
import pandas as pd
from transitvet import tv_models as M
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
torch.set_num_threads(int(os.environ.get('TV_THREADS', 2)))
K = int(sys.argv[1]); OUT = f'/home/user/tv/xfit/fold{K}.json'
MD = '/home/user/transitvet/transitvet/models'
d = pd.concat([add3(F.real('train')), add3(F.real('val'))], ignore_index=True)
y = d.label.values.astype(int); sid = d.star.values
npz = np.load('/mnt/project-files/transitvet-data/tess/transitvet_tess_toi.npz')
G = npz['global_astronet'][d.npz_ix.values].astype(np.float32); L = npz['local_astronet'][d.npz_ix.values].astype(np.float32)
u = np.array(sorted(set(sid))); np.random.RandomState(7).shuffle(u); parts = np.array_split(u, 5)
hold = set(parts[K]); rest = np.array([s for s in u if s not in hold]); np.random.RandomState(70 + K).shuffle(rest)
inner = set(rest[:int(round(len(rest) * 0.15))])
te = np.where([s in hold for s in sid])[0]; va = np.where([s in inner for s in sid])[0]; tr = np.where([(s not in hold) and (s not in inner) for s in sid])[0]
print('fold', K, len(tr), len(va), len(te), flush=True)
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
Xa = X(d, DR3)
gbs = [HGB(learning_rate=0.05, max_iter=500, early_stopping=True, random_state=s).fit(Xa[tr], y[tr]) for s in range(5)]
raw = {'gb': [np.mean([g.predict_proba(Xa[ix])[:, 1] for g in gbs], 0) for ix in (va, te)]}
def pred(m, ix):
    m.eval(); o = []
    with torch.no_grad():
        for i in range(0, len(ix), 512):
            j = ix[i:i + 512]; o.append(torch.sigmoid(m(torch.as_tensor(G[j]), torch.as_tensor(L[j]))).numpy())
    m.train(); return np.concatenate(o)
def train_net(m, steps, opt, bs=64, every=25):
    Gt, Lt, yt = torch.as_tensor(G), torch.as_tensor(L), torch.as_tensor(y.astype(np.float32)); best, state = -1, None
    for step in range(1, steps + 1):
        j = torch.as_tensor(np.random.choice(tr, bs)); loss = Fn.binary_cross_entropy_with_logits(m(Gt[j], Lt[j]), yt[j])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % every == 0:
            a = ap(y[va], pred(m, va))
            if a > best: best, state = a, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state); return m
for kind, mk, lr in (('mamba', lambda: M.PatchMamba(d=64, drop=0.2), 1e-4), ('tf', M.PatchTransformer, 3e-5)):
    pv, pt = [], []
    for seed, sd in enumerate(torch.load(f'{MD}/kepler_{kind}.pt')):
        torch.manual_seed(seed); np.random.seed(seed); m = mk(); m.load_state_dict(sd)
        m = train_net(m, 400, torch.optim.Adam(m.parameters(), lr=lr)); pv.append(pred(m, va)); pt.append(pred(m, te))
    raw[kind] = [np.mean(pv, 0), np.mean(pt, 0)]; print(kind, 'done', flush=True)
ks = ['gb', 'mamba', 'tf']
comb = LogisticRegression(C=1.0).fit(np.column_stack([lg(raw[k][0]) for k in ks]), y[va])
p = comb.predict_proba(np.column_stack([lg(raw[k][1]) for k in ks]))[:, 1]
json.dump(dict(fold=K, idx=te.tolist(), star=[int(s) for s in sid[te]], y=y[te].tolist(), p=p.tolist(), coef=comb.coef_[0].tolist(), **{k: raw[k][1].tolist() for k in ks}), open(OUT, 'w'))
print('fold', K, 'PR-AUC', round(ap(y[te], p), 4), flush=True)
