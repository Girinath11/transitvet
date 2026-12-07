"""Fine-tune the shipped TESS neural models (Mamba-2, Transformer) with or without counterfactual twins.
Twin loss: BCE on real + twin signals, plus a pairwise margin term relu(m - (z_planet - z_binary)) on each twin pair,
so the planet-shaped dip must out-score the binary-shaped dip on the same star. Control: same fine-tuning on real data only.
usage: python train_net.py KIND VARIANT(real|twin) [EPOCHS]"""
import sys, os, json, numpy as np, torch, torch.nn.functional as Fn, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/user/tv/twin'); sys.path.insert(0, '/home/user/transitvet')
import feats as F
from transitvet import tv_models as M
torch.set_num_threads(int(os.environ.get('NT', 4))); torch.manual_seed(0)
kind, var = sys.argv[1], sys.argv[2]; EP = int(sys.argv[3]) if len(sys.argv) > 3 else 3
LAM, MU, MARGIN = 1.0, 1.0, 2.0
npz = np.load('/mnt/project-files/transitvet-data/tess/transitvet_tess_toi.npz')
tr = F.real('train'); y = torch.tensor(tr.label.values, dtype=torch.float32)
G, L = torch.tensor(npz['global_astronet'][tr.npz_ix.values]), torch.tensor(npz['local_astronet'][tr.npz_ix.values])
tw = F.twins('/home/user/tv/twin/twins_*.pkl')
pl = tw[tw.label == 1].set_index('pair'); eb = tw[tw.label == 0].set_index('pair'); pc = pl.index.intersection(eb.index)
stk = lambda s: torch.tensor(np.stack(s.values).astype(np.float32))
PG, PL, EG, EL = stk(pl.loc[pc, 'global_astronet']), stk(pl.loc[pc, 'local_astronet']), stk(eb.loc[pc, 'global_astronet']), stk(eb.loc[pc, 'local_astronet'])
mk = {'mamba': lambda: M.PatchMamba(d=64, drop=0.2), 'tf': lambda: M.PatchTransformer()}[kind]
out = []
for i, sd in enumerate(torch.load(f'/home/user/transitvet/transitvet/models/tess_{kind}.pt')):
    net = mk(); net.load_state_dict(sd); opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.1)
    rng = np.random.default_rng(i)
    for ep in range(EP):
        net.train(); ri = rng.permutation(len(y)); pi = rng.permutation(len(pc)); nb = int(np.ceil(len(ri) / 64))
        for b in range(nb):
            j = ri[b * 64:(b + 1) * 64]
            loss = Fn.binary_cross_entropy_with_logits(net(G[j], L[j]), y[j])
            if var == 'twin':
                k = pi[(b * 32) % len(pc):(b * 32) % len(pc) + 32]
                zp, ze = net(PG[k], PL[k]), net(EG[k], EL[k])
                bce_t = 0.5 * (Fn.binary_cross_entropy_with_logits(zp, torch.ones_like(zp)) + Fn.binary_cross_entropy_with_logits(ze, torch.zeros_like(ze)))
                loss = loss + LAM * bce_t + MU * torch.relu(MARGIN - (zp - ze)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        print(kind, var, 'net', i, 'epoch', ep, float(loss), flush=True)
    net.eval(); out.append({k: v.clone() for k, v in net.state_dict().items()})
torch.save(out, f'/home/user/tv/twin/tess_{kind}_{var}.pt'); print('saved', flush=True)
