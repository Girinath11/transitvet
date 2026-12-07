"""Uploaded files in the many shapes people really have (7 Dec 2026 upload fix). Each variant must load to the
same light curve as a plain 'time,flux' CSV, or fail with a plain message."""
import io, gzip
import numpy as np
import pandas as pd
import pytest
from transitvet import pipeline as P
from conftest import transit_lc


def _base(cadence_min=30.0, offset=1400.0):
    t, f = transit_lc(days=20, cadence_min=cadence_min)
    return pd.DataFrame({'time': t + offset, 'flux': f, 'flux_err': np.full(t.size, 3e-4)})


def _same(segs, ref):
    t = np.concatenate([s[0] for s in segs]); f = np.concatenate([s[1] for s in segs])
    assert t.size == ref[0].size
    assert np.allclose(t, ref[0], atol=1e-6)
    # relative flux: compare after dividing by the median
    assert np.allclose(f / np.median(f), ref[1] / np.median(ref[1]), atol=2e-6)


@pytest.fixture(scope='module')
def ref():
    d = _base()
    segs, meta = P.load_file('TIC 1234567.csv', d.to_csv(index=False).encode(), None)
    assert meta['mission'] == 'tess' and meta['target'] == 'TIC 1234567'
    return np.concatenate([s[0] for s in segs]), np.concatenate([s[1] for s in segs])


VARIANTS = {
    'noheader.csv': lambda d: d.to_csv(index=False, header=False),
    'tab.txt': lambda d: d.to_csv(index=False, sep='\t'),
    'aligned.txt': lambda d: d.to_string(index=False),
    'hash header.txt': lambda d: '# time flux flux_err\n' + d.to_csv(index=False, header=False, sep=' '),
    'semicolon.csv': lambda d: d.to_csv(index=False, sep=';'),
    'decimal comma.csv': lambda d: d.to_csv(index=False, sep=';', decimal=','),
    'bom.csv': lambda d: '﻿' + d.to_csv(index=False),
    'crlf.csv': lambda d: d.to_csv(index=False).replace('\n', '\r\n'),
    'upper mast columns.csv': lambda d: d.rename(columns={'time': 'TIME', 'flux': 'PDCSAP_FLUX', 'flux_err': 'PDCSAP_FLUX_ERR'}).assign(QUALITY=0).to_csv(index=False),
    'flux first.csv': lambda d: d[['flux', 'time']].to_csv(index=False),
    'units in header.csv': lambda d: d.rename(columns={'time': 'Time (BTJD)', 'flux': 'Flux (normalised)'}).to_csv(index=False),
    'text label column.csv': lambda d: d.rename(columns={'time': 'BJD_TDB', 'flux': 'rel_flux_T1'}).assign(Label='x')[['Label', 'BJD_TDB', 'rel_flux_T1']].to_csv(index=False),
    'with index.csv': lambda d: d.to_csv(),
    'full bjd.csv': lambda d: d.assign(time=d.time + 2457000).to_csv(index=False),
    'mjd.csv': lambda d: d.rename(columns={'time': 'mjd'}).assign(mjd=d.time + 2457000 - 2400000.5).to_csv(index=False),
    'electrons.csv': lambda d: d.assign(flux=d.flux * 5000).to_csv(index=False),
    'ppm around zero.csv': lambda d: d.assign(flux=(d.flux - 1) * 1e6).to_csv(index=False),
    'fraction around zero.csv': lambda d: d.assign(flux=d.flux - 1).to_csv(index=False),
    'magnitudes.csv': lambda d: d.rename(columns={'flux': 'mag'}).assign(mag=10 - 2.5 * np.log10(d.flux)).to_csv(index=False),
}


@pytest.mark.parametrize('name', list(VARIANTS))
def test_text_variants_load_the_same_curve(name, ref):
    d = _base()
    segs, meta = P.load_file('TIC 1234567 ' + name, VARIANTS[name](d).encode(), None)
    assert meta['mission'] == 'tess' and meta['target'] == 'TIC 1234567'
    _same(segs, ref)


def test_gzip_text_and_bad_cells(ref):
    d = _base().astype(object)
    d.loc[3, 'flux'] = '--'; d.loc[4, 'flux'] = ''; d.loc[5, 'time'] = 'nan'
    segs, _ = P.load_file('TIC 1234567.csv.gz', gzip.compress(d.to_csv(index=False).encode()), None)
    assert sum(s[0].size for s in segs) == ref[0].size - 3


def test_mission_is_worked_out_without_an_id():
    tess = _base(cadence_min=2.0)                    # TESS 2-min data, no star number in the name
    segs, meta = P.load_file('my star.csv', tess.to_csv(index=False).encode(), None)
    assert meta['mission'] == 'tess' and abs(np.median(np.diff(segs[0][0])) * 1440 - 30) < 0.5
    kep = _base(cadence_min=29.4, offset=300.0)      # Kepler long cadence in BKJD
    _, meta = P.load_file('my star.csv', kep.to_csv(index=False).encode(), None)
    assert meta['mission'] == 'kepler'


def test_kepler_short_cadence_is_binned():
    d = _base(cadence_min=1.0, offset=300.0)
    segs, meta = P.load_file('KIC 7654321.csv', d.to_csv(index=False).encode(), None)
    assert meta['mission'] == 'kepler' and abs(np.median(np.diff(segs[0][0])) * 1440 - 29.4) < 0.5


def test_mast_file_names_give_the_star():
    assert P.star_from_name('kplr003847138-2010078095331_llc.fits') == ('KIC 3847138', 'kepler')
    assert P.star_from_name('tess2018206045859-s0001-0000000261136679-0120-s_lc.fits') == ('TIC 261136679', 'tess')
    assert P.star_from_name('KIC 3847138.csv') == ('KIC 3847138', 'kepler')
    assert P.star_from_name('my_star.csv') == (None, None)


def _fits_bytes(d, header):
    from astropy.io import fits
    cols = [fits.Column(name='TIME', format='D', array=d.time.values), fits.Column(name='PDCSAP_FLUX', format='D', array=d.flux.values * 1e4),
            fits.Column(name='QUALITY', format='J', array=np.zeros(len(d), int))]
    h0 = fits.PrimaryHDU(); h0.header.update(header)
    buf = io.BytesIO(); fits.HDUList([h0, fits.BinTableHDU.from_columns(cols)]).writeto(buf); return buf.getvalue()


def test_fits_plain_gzipped_and_header_id(ref):
    b = _fits_bytes(_base(), {'TELESCOP': 'TESS', 'TICID': 1234567})
    for name, data in (('a.fits', b), ('a.fits.gz', gzip.compress(b))):
        segs, meta = P.load_file(name, data, None)
        assert meta['target'] == 'TIC 1234567' and meta['mission'] == 'tess'
        _same(segs, ref)
    segs, meta = P.load_file('x.fits', _fits_bytes(_base(), {'TELESCOP': 'TESS', 'OBJECT': '1234567'}), None)
    assert meta['target'] == 'TIC 1234567'


@pytest.mark.parametrize('data,msg', [
    (b'', 'empty'),
    (b'PK\x03\x04rest', 'ZIP'),
    (b'a,b\nx,y\nz,w\n', 'time column'),
    (b'time,flux\n1,1\n2,1\n', 'Too few'),
    (b'SIMPLE  =                    T / not really', 'FITS'),
])
def test_unusable_files_say_why(data, msg):
    with pytest.raises(ValueError, match=msg):
        P.load_file('bad.csv' if not data.startswith(b'SIMPLE') else 'bad.fits', data, None)


def test_star_number_typed_by_the_user_wins():
    d = _base()
    segs, meta = P.load_file('my star.csv', d.to_csv(index=False).encode(), None, star='tic 1234567')
    assert meta['target'] == 'TIC 1234567' and meta['mission'] == 'tess'
    with pytest.raises(ValueError, match='not a star number'):
        P.load_file('my star.csv', d.to_csv(index=False).encode(), None, star='pi Men')
