import json, glob, csv, math
from astropy.time import Time
base = {r['TIC'] + '_' + r['Period_days'][:7]: r for r in csv.DictReader(open('/mnt/project-files/transitvet-paper/CTOI/TransitVet_CTOI_table.csv'))}
rows = list(csv.DictReader(open('/mnt/project-files/transitvet-paper/CTOI/TransitVet_CTOI_table.csv')))
rad = {'354944123':None}
out = []
for r in rows:
    f = [x for x in glob.glob(f"/home/user/disc/fits/{r['TIC']}_*.json") if abs(json.load(open(x))['period'][0] - float(r['Period_days'])) < 0.05]
    if not f: print('no fit', r['Star']); out.append(r); continue
    q = json.load(open(f[0]))
    e = lambda x: max(x[1], x[2])
    nx = '; '.join(f"{Time(t, format='jd').utc.iso[:16]} UTC (+-{h:.1f} h)" for t, h in q['next_bjd_err_h'][:3])
    R = float(r['Radius_Earth_approx']) * math.sqrt(q['depth_ppm'][0] / float(r['Depth_ppm']))
    out.append({'Star': r['Star'], 'TIC': r['TIC'], 'Grade': r['Grade'],
        'Period_days': f"{q['period'][0]:.6f}", 'Period_err_days': f"{e(q['period']):.6f}",
        'Epoch_BJD_TDB': f"{q['t0_bjd'][0]:.5f}", 'Epoch_err_days': f"{e(q['t0_bjd']):.5f}",
        'Depth_ppm': f"{q['depth_ppm'][0]:.0f}", 'Depth_err_ppm': f"{e(q['depth_ppm']):.0f}",
        'Duration_hours': f"{q['t14_h'][0]:.2f}", 'Duration_err_hours': f"{e(q['t14_h']):.2f}",
        'Radius_Earth_approx': f"{R:.1f}", 'Transits_fitted': q['n_events'], 'Next_transits': nx, 'Note': r['Note']})
keys = list(out[0].keys()) if 'Period_err_days' in out[0] else None
w = csv.DictWriter(open('/mnt/project-files/transitvet-paper/CTOI/TransitVet_CTOI_table.csv', 'w', newline=''), fieldnames=[k for k in max(out, key=len).keys()])
w.writeheader(); [w.writerow(x) for x in out]
print(len(out))
