"""Write the ten example CSV light curves (examples/upload/*.csv) also as
   - FITS: one binary table in the layout of a MAST light-curve file (TIME, PDCSAP_FLUX, PDCSAP_FLUX_ERR, QUALITY;
           TELESCOP and KEPLERID/TICID in the header), so the upload reads it like a file downloaded from MAST;
   - TXT : the same numbers as plain text: '#' comment lines, a 'time flux flux_err' header line, columns separated by spaces.
The data are exactly those in the CSV files, so every format gives the same result.

Run: python make_formats.py OUT_DIR
"""
import glob, os, re, sys
import numpy as np
import pandas as pd
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
out = sys.argv[1]
os.makedirs(os.path.join(out, 'fits'), exist_ok=True)
os.makedirs(os.path.join(out, 'txt'), exist_ok=True)
for path in sorted(glob.glob(os.path.join(SRC, '*.csv'))):
    name = os.path.splitext(os.path.basename(path))[0]
    head = [l.rstrip('\n') for l in open(path) if l.startswith('#')]
    df = pd.read_csv(path, comment='#')
    m = re.match(r'(KIC|TIC) (\d+)', name)
    kind, num = m.group(1), int(m.group(2))
    kepler = kind == 'KIC'
    # FITS
    cols = [fits.Column(name='TIME', format='D', unit='BKJD' if kepler else 'BTJD', array=df['time'].values),
            fits.Column(name='PDCSAP_FLUX', format='E', array=df['flux'].values.astype(np.float32)),
            fits.Column(name='PDCSAP_FLUX_ERR', format='E', array=df['flux_err'].values.astype(np.float32)),
            fits.Column(name='QUALITY', format='J', array=np.zeros(len(df), np.int32))]
    p = fits.PrimaryHDU()
    p.header['TELESCOP'] = 'Kepler' if kepler else 'TESS'
    p.header['OBJECT'] = name
    p.header['KEPLERID' if kepler else 'TICID'] = num
    p.header['COMMENT'] = 'Example file for the TransitVet upload. Same data as the CSV file of the same name.'
    for l in head:
        p.header['COMMENT'] = l.lstrip('# ')[:72]
    t = fits.BinTableHDU.from_columns(cols, name='LIGHTCURVE')
    fits.HDUList([p, t]).writeto(os.path.join(out, 'fits', name + '.fits'), overwrite=True)
    # TXT
    with open(os.path.join(out, 'txt', name + '.txt'), 'w') as fh:
        fh.write('\n'.join(head) + '\n# columns separated by spaces\ntime flux flux_err\n')
        for a, b, c in df[['time', 'flux', 'flux_err']].itertuples(index=False):
            fh.write(f'{a:.7f} {b:.7f} {c:.7f}\n')
    print('wrote', name)
