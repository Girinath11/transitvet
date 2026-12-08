# For every new survivor not yet checked: run indep.py (SPOC / QLP / TESS-SPOC separately) and grade it.
import json, subprocess, os, sys, csv, collections
eph = collections.defaultdict(list)
for fn, tk, dk in (('toi_eph.csv', 'tid', 'pl_trandurh'), ('ps_eph.csv', 'tic_id', 'pl_trandur')):
    for q in csv.DictReader(open(fn)):
        try: eph[str(q[tk]).split()[-1].split('.')[0]].append([float(q['pl_orbper']), float(q['pl_tranmid']) - 2457000, max(float(q[dk] or 3) / 24 * 1.3, 0.08)])
        except: pass
REDO = set(sys.argv[1:])
done = json.load(open('vetted.json')) if os.path.exists('vetted.json') else {}
rows = json.load(open('strict.json')) + json.load(open('tier2.json'))
env = dict(os.environ, SSL_CERT_FILE='/root/.ccr/ca-bundle.crt', REQUESTS_CA_BUNDLE='/root/.ccr/ca-bundle.crt')
for r in rows:
    tic = r['target'].split()[-1]; key = f"{tic}_{r['period_days']:.4f}"
    if key in done and key not in REDO: continue
    d = json.load(open(f'results/stars/TIC_{tic}.json'))
    known = [[s['period'], s['t0'], s['duration']] for row, s in zip(d['table'], d['signals']) if not row['catalogue'].startswith('not in')] + [e for e in eph[tic] if e[0] == e[0] and e[1] == e[1] and e[2] == e[2]]
    c = [s for s in d['signals'] if abs(s['period'] - r['period_days']) < 1e-3][0]
    out = subprocess.run(['timeout', '1500', 'python3', '-I', 'indep.py', tic, str(c['period']), str(c['t0']), str(c['duration']), json.dumps(known)],
                         capture_output=True, text=True, env=env).stdout
    res = [json.loads(l) for l in out.splitlines() if l.startswith('{')]
    if not res:
        print(key, 'no data (download failed?), will retry', flush=True); continue
    by = {x['author']: x for x in res}
    sp = by.get('SPOC') or (res[0] if res else None)
    ok = bool(sp) and sp['snr'] >= 7 and sum(1 for x in res if x is not sp and x['snr'] >= 5 and abs(x['mean_depth'] - sp['mean_depth']) < 0.5 * sp['mean_depth']) >= 1
    q = by.get('QLP')   # QLP is the only product made by a separate pipeline: when it has data, it must agree
    if ok and q and len(q['events']) >= 2: ok = q['snr'] >= 5 and abs(q['mean_depth'] - sp['mean_depth']) < 0.5 * sp['mean_depth']
    done[key] = dict(tic=tic, period=r['period_days'], depth=r['depth_ppm'], p=r['p_combined'], products={x['author']: [x['mean_depth'], x['err'], x['snr'], len(x['events'])] for x in res}, passes=ok)
    print(key, 'PASS' if ok else 'fail', done[key]['products'], flush=True)
    json.dump(done, open('vetted.json', 'w'), indent=1)
