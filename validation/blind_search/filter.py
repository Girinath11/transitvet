# Keep signals that match no known TOI / confirmed planet on the same star, then apply strict vetting.
import json, glob, csv, collections
toi = collections.defaultdict(list)
for r in csv.DictReader(open('/home/user/disc/toi.csv')):
    if r['pl_orbper']: toi[int(r['tid'])].append(float(r['pl_orbper']))
for r in csv.DictReader(open('/home/user/disc/ps.csv')):
    try: toi[int(r['tic_id'].split()[-1])].append(float(r['pl_orbper']))
    except: pass
eph = collections.defaultdict(list)
for fn, tk, dk, scale in (('toi_eph.csv', 'tid', 'pl_trandurh', 1 / 24), ('ps_eph.csv', 'tic_id', 'pl_trandur', 1 / 24)):
    for r in csv.DictReader(open('/home/user/disc/' + fn)):
        try: eph[int(str(r[tk]).split()[-1])].append((float(r['pl_orbper']), float(r['pl_tranmid']) - 2457000, float(r[dk] or 3) * scale))
        except: pass
def same_times(row, tic):
    """True if most of the signal's dips fall on transits of a known planet (known planet found at a wrong period)."""
    P, t0, D = row['period_days'], row['t0'], row['duration_hours'] / 24
    hits = 0; first_hit = False
    for k in range(3):
        t = t0 + k * P
        for kp, kt, kd in eph[tic]:
            if kp <= 0: continue
            if abs(((t - kt) / kp + 0.5) % 1 - 0.5) * kp < 0.5 * (D + kd) + 0.05:
                hits += 1; first_hit |= (k == 0); break
    return hits >= 2 or first_hit

def matches(p, known):
    for k in known:
        for f in (1, 2, 3, 0.5, 1/3, 1.5, 2/3):
            if abs(p - k*f) / (k*f) < 0.01: return True
    return False
new, allsig, stars = [], 0, 0
for fn in sorted(glob.glob('/home/user/disc/results/stars/*.json')):
    d = json.load(open(fn)); stars += 1
    if d.get('status') != 'ok': continue
    tic = int(d['target'].split()[-1])
    for row in d['table']:
        allsig += 1
        if not (row.get('catalogue') or '').startswith('not in'): continue
        if matches(row['period_days'], toi[tic]) or same_times(row, tic): continue
        new.append(row)
strict = [r for r in new if r['verdict'] == 'candidate' and r['trust_check_95'] == 'keep' and r['n_transits'] >= 3
          and abs(r['odd_even_sigma'] or 0) < 3 and abs(r['secondary_sigma'] or 0) < 3 and (r['planet_size_earth_radii'] or 99) < 16
          and 'unlike' not in (r.get('flags') or '')]
print(f'stars {stars}, signals {allsig}, unknown signals {len(new)}, strict survivors {len(strict)}')
for r in sorted(strict, key=lambda r: -r['p_combined']):
    print(f"{r['target']:>15} P={r['period_days']:9.4f} d  depth={r['depth_ppm']:7.0f} ppm  SNR={r['bls_snr']:5.1f}  n={r['n_transits']:3d}  Rp={r['planet_size_earth_radii']:5.2f}  p={r['p_combined']:.3f}  blind={r['star_blind_score'] or 0:.2f}  flags={r['flags']}")
json.dump(strict, open('/home/user/disc/strict.json', 'w'), indent=1, default=str)
# Tier 2: signals a person should look at (uncertain only because the score is in the grey zone or ExoMiner++ disagrees)
tier2 = []
for fn in sorted(glob.glob('/home/user/disc/results/stars/*.json')):
    d = json.load(open(fn))
    if d.get('status') != 'ok': continue
    tic = int(d['target'].split()[-1])
    for row, s in zip(d['table'], d['signals']):
        if not (row.get('catalogue') or '').startswith('not in') or matches(row['period_days'], toi[tic]) or same_times(row, tic) or row in strict: continue
        fl = row.get('flags') or ''
        bad = any(k in fl for k in ('fewer than 3', 'single dips', 'odd and even', 'neighbour', 'second', 'dense'))
        if not bad and row['n_transits'] >= 3 and row['bls_snr'] >= 8 and (s.get('dips_alike') or 0) >= 3 and row['p_combined'] >= 0.5 \
           and abs(row['secondary_sigma'] or 0) < 3 and (row['planet_size_earth_radii'] or 99) < 16:
            tier2.append(row)
print(f'tier 2 (look by eye): {len(tier2)}')
for r in sorted(tier2, key=lambda r: -r['p_combined']):
    print(f"  {r['target']:>15} P={r['period_days']:9.4f} depth={r['depth_ppm']:6.0f} SNR={r['bls_snr']:5.1f} n={r['n_transits']:3d} Rp={r['planet_size_earth_radii']:5.2f} p={r['p_combined']:.3f} {r['verdict']}/{r['trust_check_95']} | {(r['flags'] or '')[:90]}")
json.dump(tier2, open('/home/user/disc/tier2.json', 'w'), indent=1, default=str)
