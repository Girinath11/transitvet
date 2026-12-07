"""Re-score the website's TESS showcase signals with model set v5 (Gaia DR3). Kepler models are unchanged."""
exec(open('/home/user/tv/dr3/build_v5.py').read().split("MD = '/home/user/tv/dr3/models_v5'")[0])
src = open('/home/user/tv/dr3/build_v5.py').read(); exec(src[src.index('lg = lambda'):src.index('def qhat')])
MD = '/home/user/transitvet/transitvet/models'
te = add3(F.real('test'))
npz = np.load('/mnt/project-files/transitvet-data/tess/transitvet_tess_toi.npz')
SP = '/home/user/transitvet/website-src/signals.json'; S = json.load(open(SP))
items = [s for s in S if s['mission'] == 'tess']; ix = []
for s in items:
    num = int(s['star'].split()[1]); m = np.where((te.star.values == num) & (np.abs(te.tce_period.values - s['period']) < 1e-3))[0]
    assert len(m) >= 1, s['name']; ix.append(m[0])
d = te.iloc[ix]; cal = joblib.load(f'{MD}/calibrators.joblib'); comb = joblib.load(f'{MD}/combiner.joblib')['tess']
raw = {'gb': np.mean([m.predict_proba(X(d, DR3))[:, 1] for m in joblib.load(f'{MD}/tess_gb.joblib')], 0),
       'mamba': nets(f'{MD}/tess_mamba.pt', 'mamba', d), 'tf': nets(f'{MD}/tess_tf.pt', 'tf', d)}
out = {k: cal[f'tess_{k}'].predict(v) for k, v in raw.items()}
out['combined'] = comb.predict_proba(np.column_stack([lg(raw[k]) for k in ('gb', 'mamba', 'tf')]))[:, 1]
ch = 0
for j, s in enumerate(items):
    new = {k: round(float(v[j]), 3) for k, v in out.items()}; ch += (new['combined'] >= .5) != (s['s']['combined'] >= .5); s['s'] = new
json.dump(S, open(SP, 'w'))
print('tess right:', sum((s['s']['combined'] >= .5) == s['label'] for s in items), 'of', len(items), 'calls changed:', ch)
