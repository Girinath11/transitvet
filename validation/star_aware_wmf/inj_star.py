"""Injected planets: global vs star-aware 95% check by host group (recovered planets only)."""
import json, glob, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/user/transitvet')
from transitvet import pipeline as P
import joblib
conf = joblib.load('/home/user/transitvet/transitvet/models/conformal.joblib')['tess']
tp = pd.read_csv('tic_props.csv').set_index('ID').Teff
rows = [json.loads(l) for f in sorted(glob.glob('/home/user/tv/inj/res/tess_snr_p*.jsonl')) for l in open(f)]
d = pd.DataFrame(rows); d['tic'] = d.star.str.replace('TIC ', '').astype(int)
d['teff'] = d.tic.map(tp); d['group'] = d.teff.map(P.star_group)
hosts = set(open('inj_stars.txt').read().split()) if False else None
out = dict(n=len(d), n_found=int(d.found.sum()), stars=int(d.tic.nunique()), by_group={})
f = d[d.found & d.conf_p.notna()].copy()
f['glob'] = [P.triage(p, conf)['call'] for p in f.conf_p]
f['star'] = [P.triage_star(p, conf, t)['call'] for p, t in zip(f.conf_p, f.teff)]
for g, x in f.groupby('group'):
    out['by_group'][g] = dict(stars=int(d[d.group == g].tic.nunique()), injected=int((d.group == g).sum()), found=len(x),
        glob={c: int((x.glob == c).sum()) for c in ('keep', 'drop', 'needs a human')},
        star={c: int((x.star == c).sum()) for c in ('keep', 'drop', 'needs a human')})
for k in ('glob', 'star'):
    out[k + '_total'] = {c: int((f[k] == c).sum()) for c in ('keep', 'drop', 'needs a human')}
print(json.dumps(out, indent=1)); json.dump(out, open('inj_star_summary.json', 'w'), indent=1)
