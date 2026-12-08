import sys, json, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/user/transitvet')
from transitvet import tv_pixel as X
tic, sig = sys.argv[1], int(sys.argv[2])
d = json.load(open(f'/home/user/disc/results/stars/TIC_{tic}.json'))
s = d['signals'][sig - 1]
tpfs = X.download_tpfs(f'TIC {tic}', 'tess')
print('pixel files', len(tpfs))
r = X.check_signals(tpfs, [dict(period=s['period'], t0=s['t0'], duration=s['duration'])], 'tess')[0]
print(json.dumps({k: v for k, v in r.items()}, default=str)[:3000])
