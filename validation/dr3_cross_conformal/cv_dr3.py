"""Tie-breaker chosen before looking: 5-fold cross-validation by star on train+val stars only (test stars untouched), DR2 vs DR3, GB, 3 seeds."""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/user/tv/dr3')
exec(open('/home/user/tv/dr3/train_dr3.py').read().split('res, preds = {}, {}')[0])
from sklearn.model_selection import GroupKFold
d2 = pd.concat([tr, va]); d3 = pd.concat([add3(tr), add3(va)])
y = d2.label.values.astype(int); g = d2.star.values
out = {'DR2': [], 'DR3': []}; pooled = {'DR2': np.zeros(len(y)), 'DR3': np.zeros(len(y))}
for k, (a, b) in enumerate(GroupKFold(5).split(d2, y, g)):
    for name, d, cols in (('DR2', d2, DR2), ('DR3', d3, DR3)):
        ms = [HGB(learning_rate=0.05, max_iter=500, early_stopping=True, random_state=s).fit(X(d.iloc[a], cols), y[a]) for s in range(3)]
        p = np.mean([m.predict_proba(X(d.iloc[b], cols))[:, 1] for m in ms], 0); pooled[name][b] = p
        out[name].append(float(ap(y[b], p)))
    print(k, {n: round(v[-1], 4) for n, v in out.items()}, flush=True)
r = {n: dict(folds=v, mean=float(np.mean(v)), pooled=float(ap(y, pooled[n]))) for n, v in out.items()}
print(json.dumps(r)); json.dump(r, open('/home/user/tv/dr3/cv_dr3.json', 'w'), indent=1)
