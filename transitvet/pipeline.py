"""TransitVet pipeline: light curve -> dip search -> model inputs -> calibrated scores -> verdict.

Steps (each is a standard signal-processing step):
 1. load      Kepler / TESS light curve from MAST (by star ID) or from an uploaded file
 2. clean     keep good-quality, finite points; normalise each segment; TESS binned to 30 min
 3. detrend   biweight filter (for the search) and the AstroNet spline (for the model views)
 4. search    Box Least Squares (BLS): find the strongest repeating dip, mask it, repeat
 5. fold      global view (whole orbit, 2001 bins) and local view (dip, 201 bins) + check numbers
 6. classify  gradient boosting, Mamba-2 and Transformer, each calibrated on validation stars, then combined
 7. verdict   candidate / false alarm / uncertain
Outputs are planet CANDIDATES, never confirmed planets.
"""
import math, re
import io, json, os, time, warnings
import numpy as np

from . import tv_kepler as tv

MISSIONS = ('kepler', 'tess')
SEARCH_DURATIONS = np.array([0.04, 0.06, 0.08, 0.12, 0.17, 0.25, 0.35])   # days
MIN_PERIOD, MAX_SIGNALS, MIN_SNR, MAX_PERIOD = 0.6, 5, 7.1, 500.0


def max_period(span):
    """Longest orbit searched: at least 3 dips must fit in the data, and never above MAX_PERIOD days."""
    return max(MIN_PERIOD * 2, min(span / 3.0, MAX_PERIOD))
# light-position warning: (min sigma, min source offset in arcsec). Chosen on TRAINING signals so that the warning
# hits <1% of Kepler planet candidates (0.8%) and 9% of Kepler false alarms. On TESS no setting separated planets
# from false alarms (big 21-arcsec pixels), so no warning there; the models still use the numbers.
LIGHT_OFFSET_WARN = {'kepler': (10.0, 30.0), 'tess': None}
# pixel-level (difference image) warning: (min sigma, min offset of the dip's source from the target, arcsec).
# Chosen on VALIDATION signals; see validation/PIXEL_CHECK.md.
PIXEL_WARN = {'kepler': None, 'tess': (5.0, 10.0)}   # TESS: 2.0% of validation planets, 24% of validation false alarms;
# Kepler: not validated yet, so the numbers are shown but no warning is raised


# ------------------------------------------------------------------ 1-2. load and clean

def _bin(t, f, minutes=30.0):
    w = minutes / 1440.0
    k = np.floor((t - t[0]) / w).astype(int)
    n = np.bincount(k); good = n > 0
    return np.bincount(k, t)[good] / n[good], np.bincount(k, f)[good] / n[good]


def _clean_segment(t, f, q=None, mission='kepler'):
    ok = np.isfinite(t) & np.isfinite(f)
    if q is not None:
        ok &= (q == 0) if mission == 'tess' else np.ones_like(ok)
    t, f = np.asarray(t, float)[ok], np.asarray(f, float)[ok]
    if t.size < 50:
        return None
    o = np.argsort(t); t, f = t[o], f[o]
    if np.median(np.diff(t)) < 0.015:     # short-cadence data (TESS 20 s / 2 min, Kepler 1 min) -> 30 min, as in training
        t, f = _bin(t, f, 30.0 if mission == 'tess' else 29.4)
    return t, f


def _cen_segment(t, f, cx, cy, q, mission):
    """(t, f, cx, cy) for the light-position check: good-quality points, TESS binned to 30 min (as in training)."""
    t, f, cx, cy = (np.asarray(a, float) for a in (t, f, cx, cy))
    ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(cx) & np.isfinite(cy)
    if q is not None:
        ok &= (np.asarray(q) == 0)
    t, f, cx, cy = t[ok], f[ok], cx[ok], cy[ok]
    if t.size < 50:
        return None
    o = np.argsort(t); t, f, cx, cy = t[o], f[o], cx[o], cy[o]
    if mission == 'tess' and np.median(np.diff(t)) < 0.015:
        k = np.floor((t - t[0]) / (30.0 / 1440.0)).astype(int); n = np.bincount(k); g = n > 0
        t, f, cx, cy = [np.bincount(k, a)[g] / n[g] for a in (t, f, cx, cy)]
    return t, f, cx, cy


def load_star(target, mission=None):
    """target like 'KIC 11442793', 'TIC 261136679', 'Kepler-90', or a plain number (mission then required)."""
    import lightkurve as lk
    target = str(target).strip()
    if target.isdigit():
        if mission is None:
            raise ValueError('Give the mission for a plain number, or write KIC/TIC before it.')
        target = ('KIC ' if mission == 'kepler' else 'TIC ') + target
    if mission is None:
        mission = 'tess' if target.upper().startswith(('TIC', 'TOI')) else 'kepler'
    if mission == 'kepler':
        sr = lk.search_lightcurve(target, author='Kepler', exptime=1800)
    else:
        sr = lk.search_lightcurve(target, author='SPOC', exptime=120)
    if len(sr) == 0:
        raise ValueError(f'No {mission} light curves found on MAST for {target}.')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lcs = sr.download_all(quality_bitmask='default')
    segs, cen = [], []
    for lc in lcs:
        flux = lc.pdcsap_flux if 'pdcsap_flux' in lc.colnames else lc.flux
        q = np.asarray(lc.quality.value if hasattr(lc.quality, 'value') else lc.quality) if 'quality' in lc.colnames else None
        s = _clean_segment(lc.time.value, np.asarray(flux.value, float), q, mission)
        if s is not None:
            segs.append(s)
        if 'centroid_col' in lc.colnames and 'centroid_row' in lc.colnames:
            c = _cen_segment(lc.time.value, np.asarray(flux.value, float), np.asarray(lc.centroid_col.value, float),
                             np.asarray(lc.centroid_row.value, float), q, mission)
            if c is not None:
                cen.append(c)
    return segs, dict(target=target, mission=mission, n_files=len(lcs), source='MAST via Lightkurve', _cen=cen)


def star_from_name(name):
    """'KIC 3847138.csv', 'kic_3847138_lc.csv', 'TIC-261136679.txt', and NASA MAST file names such as
    'kplr003847138-2010078095331_llc.fits' or 'tess2018206045859-s0001-0000000261136679-0120-s_lc.fits'
    -> ('KIC 3847138', 'kepler'); else (None, None).
    Lets an uploaded file get the same star context (size, crowding, Gaia, catalogue match) as a star-ID run."""
    b = os.path.basename(str(name)).lower()
    m = re.search(r'(?<![a-z])(kic|tic)[\s_\-]*0*(\d{3,})', b)
    if m:
        return f'{m.group(1).upper()} {m.group(2)}', ('kepler' if m.group(1) == 'kic' else 'tess')
    m = re.search(r'kplr0*(\d{3,})', b)
    if m:
        return f'KIC {m.group(1)}', 'kepler'
    m = re.search(r'tess\d{13}-s\d{4}-0*(\d{3,})-', b) or re.search(r'hlsp_\w+_tess_\w+_s\d+[-_]0*(\d{3,})', b)
    if m:
        return f'TIC {m.group(1)}', 'tess'
    return None, None


# ---- reading uploaded tables (CSV / TXT / DAT in many layouts)

_COMMENT = ('#', '%', '\\', '|', '!', ';')
_TIME_NAMES = ('time', 'btjd', 'bkjd', 'bjd', 'bjd_tdb', 'hjd', 'mjd', 'jd', 't', 'date', 'days')
_FLUX_NAMES = ('pdcsap_flux', 'kspsap_flux', 'flux', 'rel_flux', 'f', 'norm_flux', 'det_flux', 'sap_flux', 'mag', 'magnitude')
_NOT_FLUX = ('err', 'sig', 'unc', 'std', 'qual', 'flag', 'centr', 'bkg', 'background', 'pos_', 'mom_', 'cadence', 'sky', 'width', 'airmass', 'x', 'y')


class UploadError(ValueError):
    """A file we cannot read: the message says what was expected, in plain words."""


def _decode(data):
    if data[:2] == b'\x1f\x8b':
        import gzip
        data = gzip.decompress(data)
    for enc in ('utf-8-sig', 'utf-16', 'latin-1'):
        try:
            txt = data.decode(enc)
            if enc != 'utf-16' or '\x00' not in txt:
                return txt
        except UnicodeDecodeError:
            continue
    return data.decode('latin-1', errors='replace')


def _is_num(s):
    try:
        float(s.replace(',', '.') if s.count(',') == 1 and '.' not in s else s); return True
    except ValueError:
        return False


def read_table(data):
    """Bytes of a text table -> (DataFrame of numbers, header text). Handles comma / semicolon / tab / space
    (also aligned columns), a header line or none, a header written as a comment ('# time flux'), decimal commas,
    a byte-order mark, Windows line ends, gzip, and text cells such as '--' or 'NaN' (they become missing)."""
    import pandas as pd
    txt = _decode(data)
    lines = txt.replace('\r\n', '\n').replace('\r', '\n').split('\n')
    comments, body = [], []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        (comments if s.startswith(_COMMENT) and not body else body).append(s)
    body = [s for s in body if not s.startswith(_COMMENT)]
    if not body:
        raise UploadError('The file has no data lines.')
    sample = body[1:60] if len(body) > 1 else body
    if all(';' in s for s in sample):
        sep = ';'
    elif all('\t' in s for s in sample):
        sep = '\t'
    elif all(',' in s for s in sample):
        sep = ','
    else:
        sep = r'\s+'
    split = (lambda s: re.split(r'\s+', s.strip())) if sep == r'\s+' else (lambda s: [c.strip().strip('"\'') for c in s.split(sep)])
    first = split(body[0])
    has_header = not all(_is_num(c) or c.lower() in ('nan', '', '--', 'null', 'none', 'inf', '-inf') for c in first)
    names = None
    if has_header:
        names = first; rows = body[1:]
    else:
        rows = body
        # a header written as the last comment line, e.g. '# time flux flux_err'
        for c in reversed(comments):
            cand = split(c.lstrip(''.join(_COMMENT)).strip()) if sep != ',' else [x.strip() for x in c.lstrip(''.join(_COMMENT)).split(',')]
            if len(cand) == len(first) and not any(_is_num(x) for x in cand):
                names = cand
            break
    n = len(split(rows[0])) if rows else 0
    if names is None or len(names) != n:
        names = (names or []) + [f'col{i + 1}' for i in range(len(names or []), n)]
        names = names[:n]
    names = [str(x).strip().strip('"\'') or f'col{i + 1}' for i, x in enumerate(names)]
    seen = {}
    for i, x in enumerate(names):        # repeated names get a number, so every column stays
        if x.lower() in seen:
            names[i] = f'{x}_{i + 1}'
        seen[x.lower()] = 1
    df = pd.read_csv(io.StringIO('\n'.join(rows)), sep=sep, header=None, names=names, engine='python',
                     dtype=str, skipinitialspace=True, on_bad_lines='skip', index_col=False)
    comma_dec = sep in (';', '\t', r'\s+') and df.head(200).apply(lambda c: c.str.contains(r'^\s*-?\d+,\d+\s*$', na=False)).to_numpy().mean() > 0.3
    out = pd.DataFrame(index=df.index)
    for c in df.columns:
        col = df[c].str.strip()
        if comma_dec:
            col = col.str.replace(',', '.', regex=False)
        out[c] = pd.to_numeric(col, errors='coerce')
    return out, '\n'.join(comments)


def _pick_cols(df):
    """Choose the time, flux and quality columns by name (any case, units in brackets allowed), else by content."""
    def key(c):
        return re.sub(r'\s*[\(\[].*?[\)\]]\s*', '', str(c)).strip().lower().replace(' ', '_').replace('-', '_')
    k = {c: key(c) for c in df.columns}
    good = [c for c in df.columns if df[c].notna().mean() > 0.5]
    def by_name(names, extra=None):
        for nm in names:
            for c in good:
                if k[c] == nm:
                    return c
        for nm in names:
            if len(nm) < 3:
                continue
            for c in good:
                if (k[c].startswith(nm) or nm in k[c]) and (extra is None or extra(c)):
                    return c
        return None
    tcol = by_name(_TIME_NAMES)
    if tcol is None:      # first column that mostly increases
        for c in good:
            v = df[c].dropna().to_numpy()
            if v.size > 10 and np.mean(np.diff(v) > 0) > 0.9:
                tcol = c; break
    if tcol is None:
        raise UploadError('Could not find a time column. Name the columns in a first line, e.g. "time,flux".')
    is_flux = lambda c: c != tcol and not any(b in k[c] for b in _NOT_FLUX if len(b) > 1) and k[c] not in ('x', 'y')
    fcol = by_name(_FLUX_NAMES, is_flux)
    if fcol is None or fcol == tcol:
        rest = [c for c in good if is_flux(c) and not re.search(r'(^|_)(err|e|sig|unc)', k[c])]
        fcol = rest[0] if rest else None
    if fcol is None:
        raise UploadError('Could not find a flux (brightness) column. Name the columns in a first line, e.g. "time,flux".')
    qcol = next((c for c in df.columns if k[c] in ('quality', 'sap_quality', 'qual', 'quality_flag')), None)
    return tcol, fcol, qcol, k[fcol]


def _to_relative_flux(f, fname):
    """Flux in any common unit -> brightness around 1 (relative scale only matters).
    Magnitudes are turned into flux; numbers scattered around 0 (ppm, ppt, or flux - 1) get 1 added."""
    v = f[np.isfinite(f)]
    if v.size == 0:
        return f, 'no flux values'
    med = float(np.median(v)); sd = float(1.4826 * np.median(np.abs(v - med))) or float(np.std(v))
    if 'mag' in fname:
        return 10 ** (-0.4 * (f - med)), 'magnitudes turned into flux'
    if abs(med) < 5 * sd or abs(med) < 1e-3:
        scale = (1e-6 if 'ppm' in fname else 1e-3 if 'ppt' in fname else 1e-2 if ('pct' in fname or 'percent' in fname) else
                 1e-6 if sd >= 5 else 1e-3 if sd >= 0.02 else 1.0)
        unit = {1e-6: 'ppm', 1e-3: 'parts per thousand', 1e-2: 'percent', 1.0: 'fraction'}[scale]
        return 1.0 + f * scale, f'flux values sit around 0, read as change in {unit}'
    if med < 0:
        return -f, 'flux values are negative: sign flipped'
    return f, ''


def _guess_mission(t, hint=''):
    """kepler or tess, from words in the file, the time values and the time between points."""
    h = hint.lower()
    if 'tess' in h and 'kepler' not in h:
        return 'tess'
    if 'kepler' in h and 'tess' not in h:
        return 'kepler'
    t = t[np.isfinite(t)]
    if t.size < 3:
        return 'kepler'
    med = float(np.median(t))
    if med > 2.4e6:                            # full Julian date
        return 'kepler' if med < 2456500 else 'tess'
    if 4e4 < med < 1e5:                        # modified Julian date
        return 'kepler' if med < 56500 else 'tess'
    cad = float(np.median(np.diff(np.sort(t)))) * 1440
    if med < 1300:
        return 'kepler'
    if med > 1650:
        return 'tess'
    return 'kepler' if (abs(cad - 29.4) < 0.4 or abs(cad - 0.98) < 0.05) else 'tess'


def _to_mission_time(t, mission, tname=''):
    """Full BJD/JD, MJD or reduced JD -> the mission's own day count (Kepler BKJD = BJD - 2454833, TESS BTJD = BJD - 2457000),
    so the catalogue match, pixel check and predicted dip times line up."""
    off = {'kepler': 2454833.0, 'tess': 2457000.0}[mission]
    med = float(np.nanmedian(t))
    if med > 2.4e6:
        return t - off, 'time given as full Julian date: changed to the mission\'s day count'
    if 4e4 < med < 1e5:
        add = 2400000.0 if '2400000' in tname else 2400000.5
        return t + add - off, 'time given as modified Julian date: changed to the mission\'s day count'
    return t, ''


def _split_clean(t, f, q, m):
    """Sort, split at gaps over 2 days (each part normalised on its own) and clean every part."""
    ok = np.isfinite(t)
    t, f = t[ok], f[ok]; q = None if q is None else q[ok]
    o = np.argsort(t, kind='stable'); t, f = t[o], f[o]; q = None if q is None else q[o]
    cuts = np.where(np.diff(t) > 2.0)[0] + 1
    qs = np.split(q, cuts) if q is not None else [None] * (len(cuts) + 1)
    return [s for s in (_clean_segment(a, b, c, m) for a, b, c in zip(np.split(t, cuts), np.split(f, cuts), qs)) if s is not None]


def _load_fits(name, data, mission):
    from astropy.io import fits
    if data[:2] == b'\x1f\x8b':
        import gzip
        data = gzip.decompress(data)
    try:
        h = fits.open(io.BytesIO(data), memmap=False)
    except Exception as e:
        raise UploadError(f'This is not a readable FITS file ({e}).')
    with h:
        hdr = h[0].header
        tab = next((x for x in h[1:] if getattr(x, 'columns', None) is not None and 'TIME' in [c.upper() for c in x.columns.names]), None)
        if tab is None:
            raise UploadError('This FITS file has no light-curve table (a table with a TIME column). '
                              'Use a light-curve file (…_lc.fits / …_llc.fits), not a pixel file (…_tp.fits).')
        d = tab.data; cols = {c.upper(): c for c in d.columns.names}
        thdr = tab.header
        tel = (str(hdr.get('TELESCOP', '')) + ' ' + str(thdr.get('TELESCOP', ''))).lower()
        m = mission if mission in MISSIONS else ('tess' if 'tess' in tel else 'kepler' if 'kepler' in tel else None)
        fkey = next((c for c in ('PDCSAP_FLUX', 'KSPSAP_FLUX', 'FLUX', 'SAP_FLUX', 'DET_FLUX') if c in cols), None)
        if fkey is None:
            raise UploadError(f'This FITS table has no flux column (looked for PDCSAP_FLUX, FLUX, SAP_FLUX); it has {", ".join(cols)}.')
        tt = np.asarray(d[cols['TIME']], float); ff = np.asarray(d[cols[fkey]], float)
        q = np.asarray(d[cols['QUALITY']]) if 'QUALITY' in cols else None
        if m is None:
            m = _guess_mission(tt)
        ff, note = _to_relative_flux(ff, fkey.lower())
        segs = _split_clean(tt, ff, q, m)
        cen = None
        if 'MOM_CENTR1' in cols and 'MOM_CENTR2' in cols:
            cen = _cen_segment(tt, ff, d[cols['MOM_CENTR1']], d[cols['MOM_CENTR2']], q, m)
        kid = hdr.get('KEPLERID') or thdr.get('KEPLERID')
        tid = hdr.get('TICID') or thdr.get('TICID')
    if kid:
        obj = f'KIC {int(kid)}'
    elif tid:
        obj = f'TIC {int(tid)}'
    else:
        obj = str(hdr.get('OBJECT', '') or '').strip()
        if obj.isdigit():
            obj = ('KIC ' if m == 'kepler' else 'TIC ') + obj
        sid, _ = star_from_name(name)
        if not obj.upper().startswith(('KIC', 'TIC')) and sid:
            obj = sid
        obj = obj or os.path.splitext(os.path.basename(name))[0]
    return segs, dict(target=obj, mission=m, n_files=1, source=f'uploaded {name}', _cen=[cen] if cen else [],
                      notes=[x for x in (note,) if x])


def load_file(name, data, mission=None, star=None):
    """Uploaded file: a Kepler/TESS light-curve FITS file (also .fits.gz), or a text table (CSV, TXT, DAT, TSV)
    with a time and a flux column. mission: 'kepler', 'tess', or None/'auto' to work it out.
    A KIC or TIC number in the file name sets the star (its catalogue context is then used) and the mission.
    star: optional 'KIC n' / 'TIC n' typed by the user; it wins over the file name and the file's header.
    Raises UploadError with a plain message when the file cannot be used."""
    if isinstance(data, str):
        data = data.encode()
    data = bytes(data)
    if not data:
        raise UploadError('The file is empty.')
    star_id, name_mission = star_from_name(name)
    if star and str(star).strip():
        sid, smis = star_from_name(' '.join(str(star).split()))
        if sid is None:
            raise UploadError(f'"{star}" is not a star number: write it like "TIC 261136679" or "KIC 3847138".')
        star_id, name_mission = sid, smis
    lname = name.lower()
    mission = mission if mission in MISSIONS else None
    is_fits = data[:9] == b'SIMPLE  =' or (data[:2] == b'\x1f\x8b' and lname.endswith(('.fits.gz', '.fit.gz', '.fz', '.gz')) and not lname.endswith(('.csv.gz', '.txt.gz')))
    if is_fits or lname.endswith(('.fits', '.fit', '.fits.gz', '.fit.gz')):
        segs, meta = _load_fits(name, data, name_mission or mission)
        if star_id and star and str(star).strip():
            meta['target'] = star_id
    else:
        if data[:4] == b'PK\x03\x04':
            raise UploadError('This is a ZIP file. Upload ZIP files in the Batch tab.')
        df, head = read_table(data)
        tcol, fcol, qcol, fname = _pick_cols(df)
        t = df[tcol].to_numpy(float); f = df[fcol].to_numpy(float)
        q = df[qcol].fillna(0).to_numpy() if qcol else None
        m = name_mission or mission or _guess_mission(t, head + ' ' + os.path.basename(name))
        f, note1 = _to_relative_flux(f, fname)
        t, note2 = _to_mission_time(t, m, str(tcol).lower())
        segs = _split_clean(t, f, q, m)
        meta = dict(target=star_id or os.path.splitext(os.path.basename(name))[0], mission=m, n_files=1,
                    source=f'uploaded {name}', notes=[x for x in (f'time = column "{tcol}", flux = column "{fcol}"', note1, note2) if x])
    if not segs:
        raise UploadError('Too few usable points: each stretch of data (between gaps over 2 days) needs at least 50 points '
                          'with a finite time and flux.')
    return segs, meta


# ------------------------------------------------------------------ 3-4. detrend and search

def flatten_for_search(segs):
    from wotan import flatten
    T, F = [], []
    for t, f in segs:
        f = f / np.nanmedian(f)
        fl = flatten(t, f, method='biweight', window_length=1.0, break_tolerance=0.5, edge_cutoff=0)
        ok = np.isfinite(fl)
        T.append(t[ok]); F.append(fl[ok])
    t, f = np.concatenate(T), np.concatenate(F)
    o = np.argsort(t); t, f = t[o], f[o]
    sd = 1.4826 * np.median(np.abs(f - np.median(f)))
    up = f > np.median(f) + 5 * sd            # remove upward spikes only (dips are kept)
    return t[~up], f[~up]


def _bls_chunk(args):
    from astropy.timeseries import BoxLeastSquares
    t, f, sd, periods = args[:4]
    ov = args[4] if len(args) > 4 else 10
    r = BoxLeastSquares(t, f, dy=np.full(t.size, sd)).power(periods, SEARCH_DURATIONS, objective='snr', oversample=ov)
    return (np.asarray(r.period), np.asarray(r.power), np.asarray(r.depth), np.asarray(r.depth_snr),
            np.asarray(r.duration), np.asarray(r.transit_time))


class _R:   # minimal stand-in for astropy's BLS result, merged from chunks
    def __init__(self, parts):
        (self.period, self.power, self.depth, self.depth_snr, self.duration, self.transit_time) = [np.concatenate(x) for x in zip(*parts)]


def cpus():
    """CPU cores this process may really use: respects container limits (cgroup quota, CPU affinity),
    which os.cpu_count() ignores. Hosted dashboards often see the whole machine's cores but get only one or two."""
    n = os.cpu_count() or 1
    try:
        n = min(n, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    try:
        q, per = open('/sys/fs/cgroup/cpu.max').read().split()[:2]
        if q != 'max':
            n = min(n, max(1, int(-(-int(q) // int(per)))))
    except (OSError, ValueError):
        pass
    return max(1, n)


def _power(t, f, sd, periods, workers=None, on_chunk=None, oversample=10):
    """BLS power, split over CPU cores by period chunks (same result as one call).
    on_chunk(parts_so_far) is called after each chunk, for the live view (results are identical)."""
    workers = workers or int(os.environ.get('TV_BLS_WORKERS', max(1, min(8, cpus()))))
    if on_chunk is None and (workers == 1 or periods.size < 20000):
        return _R([_bls_chunk((t, f, sd, periods, oversample))])
    chunks = np.array_split(periods, max(8, workers * 2))
    parts = []
    if workers == 1:
        for c in chunks:
            parts.append(_bls_chunk((t, f, sd, c, oversample)))
            if on_chunk: on_chunk(parts)
        return _R(parts)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        for part in ex.map(_bls_chunk, [(t, f, sd, c, oversample) for c in chunks]):
            parts.append(part)
            if on_chunk: on_chunk(parts)
    return _R(parts)


def _second_dip(tt, ff, sd, g, sig):
    """The new signal repeats an earlier one (same period, half or double). Its dips fall at some phases of
    the earlier signal's orbit; if one of them is clearly apart from the first dip and is a real, significant
    dip in the remaining data, return (phase, depth_ppm) of that second dip, else None.
    (At half the period, the dips of the new signal alternate between phase 0 and the second dip.)"""
    P0, D0 = g['period'], g['duration']
    n = max(1, int(round(P0 / sig['period'])))
    best = None
    for k in range(n):
        ph = ((sig['t0'] + k * sig['period'] - g['t0']) / P0) % 1.0
        phd = min(ph, 1 - ph)            # 0 = same place as the first dip, 0.5 = half an orbit away
        if phd * P0 <= 1.5 * D0:
            continue
        dt = (tt - (g['t0'] + ph * P0) + 0.5 * P0) % P0 - 0.5 * P0
        inn = np.abs(dt) < 0.5 * D0
        near = (np.abs(dt) > D0) & (np.abs(dt) < 3 * D0)
        if inn.sum() < 3 or near.sum() < 3:
            continue
        depth = np.median(ff[near]) - np.mean(ff[inn])
        snr = depth / (sd / np.sqrt(inn.sum()))
        if snr >= MIN_SNR and (best is None or depth > best[1]):
            best = (float(phd), float(depth * 1e6))
    return best


def _half_period(tt, ff, sd, sig):
    """BLS often locks onto half the true period (for example when the true period is longer than the search
    range, or only a few dips were seen). Then every second folded 'dip' is empty. Compare the dips at odd and
    even orbit numbers: if one set is a clear dip and the other is flat (no dip at all), the true period is
    twice as long. Returns (new_period, new_t0, sigma of the difference, depth_ppm of the real dips) or None.
    An eclipsing binary with a shallower second eclipse still shows a dip in both sets, so it is not changed."""
    P, T0, D = sig['period'], sig['t0'], sig['duration']
    n = np.round((tt - T0) / P)
    inn = np.abs(tt - T0 - n * P) < 0.5 * D
    res = {}
    for par in (0, 1):
        m = inn & (n % 2 == par)
        if m.sum() < 3:
            return None
        res[par] = (-np.mean(ff[m]) + np.median(ff), sd / np.sqrt(m.sum()), np.unique(n[m]).size)
    deep, flat = (0, 1) if res[0][0] >= res[1][0] else (1, 0)
    d_deep, e_deep, n_deep = res[deep]; d_flat, e_flat, _ = res[flat]
    sigma = (d_deep - d_flat) / np.hypot(e_deep, e_flat)
    if n_deep >= 3 and d_deep / e_deep >= MIN_SNR and d_flat / e_flat < 3 and sigma >= 5:
        return 2 * P, T0 + deep * P, float(sigma), float(d_deep * 1e6)
    return None


def dip_depths(t, f, sig, min_in=3):
    """Depth of each single dip: mean of the points in the middle 80% of the dip, against the median of the points
    0.75-3 durations away from its centre, in the same orbit. Returns [(orbit number, depth ppm, depth / its error)]."""
    P_, t0, d = sig['period'], sig['t0'], sig['duration']
    e = np.round((t - t0) / P_); x = t - t0 - e * P_
    out = []
    for n in np.unique(e[np.abs(x) < d]):
        m = e == n
        inn, ring = m & (np.abs(x) < 0.4 * d), m & (np.abs(x) > 0.75 * d) & (np.abs(x) < 3 * d)
        if inn.sum() < min_in or ring.sum() < 2 * min_in:
            continue
        base = np.median(f[ring]); sd = 1.4826 * np.median(np.abs(f[ring] - base))
        if not sd > 0:
            continue
        dep = (base - np.mean(f[inn])) * 1e6
        out.append((int(n), float(dep), float(dep / (sd * 1e6 / np.sqrt(inn.sum())))))
    return out


def dips_alike(dd):
    """How many single dips look like the typical one: seen at 3 sigma or more and within 50% of the median depth."""
    if not dd:
        return 0
    med = float(np.median([x[1] for x in dd]))
    if med <= 0:
        return 0
    return int(sum(1 for _, dep, snr in dd if snr >= 3 and abs(dep - med) <= 0.5 * med))


MAX_JUNK = 6          # at most this many unlike-dip signals are masked and skipped during the search
FEW_DIPS = 6          # the dips-alike rule only applies to signals with this many dips or fewer


def transit_timing(t, f, sig, min_pts=4):
    """Time of every single dip, to see whether the dips arrive on a regular clock.
    Each dip is matched with a box of the signal's depth and duration slid in time (grid of 1/40 of a duration);
    its error is where the fit gets worse by 1 in chi-square. A straight-line ephemeris is then fitted to the dip
    times. Big leftovers = transit-timing variations (TTVs, usually pulls from other planets); they also make
    odd and even dips look different when the dips are stacked on a fixed clock.
    Returns dict(n, epochs, oc_min, err_min, chi2, dof, sigma) or None if fewer than 3 dips can be timed."""
    from scipy import stats
    P, t0, D, dep = sig['period'], sig['t0'], sig['duration'], sig['depth_ppm'] * 1e-6
    if not (dep > 0 and D > 0):
        return None
    sd = 1.4826 * np.median(np.abs(f - np.median(f)))
    cad = float(np.median(np.diff(t))) if t.size > 1 else 0.02
    tau = min(0.5 * D, max(cad, D * np.sqrt(dep)))          # ingress time: about duration x (planet/star size)
    def model(x):                                            # trapezoid dip: flat bottom, straight ingress/egress
        a = np.abs(x)
        return -dep * np.clip((0.5 * D - a) / tau + 0.5, 0, 1)
    e = np.round((t - t0) / P)
    grid = np.linspace(-0.6 * D, 0.6 * D, 121)
    ep, tt, er = [], [], []
    for n in np.unique(e[np.abs(t - t0 - e * P) < 1.5 * D]):
        m = (e == n) & (np.abs(t - t0 - n * P) < 2.0 * D)
        x, y = t[m] - (t0 + n * P), f[m] - 1
        nin = int((np.abs(x) < 0.5 * D).sum())
        if nin < min_pts:
            continue
        chi = np.array([np.sum((y - model(x - g)) ** 2) for g in grid]) / sd ** 2
        j = int(np.argmin(chi))
        if j in (0, len(grid) - 1):
            continue                       # best time at the edge of the window: not a usable timing
        c0, c1, c2 = chi[j - 1], chi[j], chi[j + 1]
        h = grid[1] - grid[0]; den = c0 - 2 * c1 + c2
        best = grid[j] + (0.5 * h * (c0 - c2) / den if den > 0 else 0.0)
        # timing error: the larger of the chi-square width and the textbook estimate (Carter et al. 2008)
        Q = np.sqrt(nin) * dep / sd
        carter = D / max(Q, 1e-9) * np.sqrt(tau / (2 * D))
        ok = grid[chi <= c1 + 1]
        ep.append(n); tt.append(t0 + n * P + best); er.append(max((ok.max() - ok.min()) / 2, carter, cad / 10))
    if len(ep) < 3:
        return None
    ep, tt, er = np.array(ep), np.array(tt), np.array(er)
    A = np.vstack([np.ones_like(ep), ep]).T
    w = 1 / er ** 2
    coef = np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * tt))
    oc = tt - A @ coef
    z = oc / er
    dof = len(ep) - 2
    # robust scatter of the dip times in units of their errors (a few bad dips, e.g. at data gaps, should not decide it)
    ratio = float(1.4826 * np.median(np.abs(z - np.median(z)))) if len(z) >= 5 else float(np.sqrt(np.sum(z ** 2) / max(dof, 1)))
    chi2 = float(dof * ratio ** 2)
    p = stats.chi2.sf(chi2, dof)
    sigma = float(stats.norm.isf(max(p, 1e-300) / 2)) if p < 0.5 else 0.0
    return dict(n=int(len(ep)), epochs=ep.astype(int).tolist(), oc_min=(oc * 1440).round(2).tolist(), err_min=(er * 1440).round(2).tolist(),
                scatter_ratio=round(ratio, 2), wanders=bool(len(ep) >= 4 and ratio >= 3 and sigma >= 5),
                chi2=round(chi2, 2), dof=int(dof), sigma=round(sigma, 2))


N_PERIODS_MAX, COARSE_OVERSAMPLE = 150000, 3


def period_grid(span, max_p):
    """Trial periods for the BLS search. Returns (periods, long_data).
    Short data sets (TESS, a few sectors): log-spaced periods so a dip drifts by <= ~0.03 d over the whole span.
    Long data sets (Kepler, years), where that would need more than N_PERIODS_MAX periods: the periods are spaced
    evenly in P^(-1/3) instead (Ofir 2014). A transit lasts longer at longer periods (duration ~ P^(1/3)), so the
    allowed drift grows with period: the grid is finer than before below ~9 d and coarser at long periods, where
    each trial costs most. Same number of periods, about 3x less work on a 4-year Kepler light curve."""
    n_need = span * np.log(max_p / MIN_PERIOD) / 0.03
    if n_need <= N_PERIODS_MAX:
        n = int(max(n_need, 20000))
        return np.exp(np.linspace(np.log(MIN_PERIOD), np.log(max_p), n)), False
    x = np.linspace(MIN_PERIOD ** (-1 / 3), max_p ** (-1 / 3), N_PERIODS_MAX)
    return np.sort(x ** -3), True


def bls_search(t, f, max_signals=MAX_SIGNALS, min_snr=MIN_SNR, progress=None, on_chunk=None):
    """Box Least Squares, repeated: find the best dip, record it, remove its points, search again."""
    found, keep, periodograms = [], np.ones(t.size, bool), []
    span = t.max() - t.min()
    max_p = max_period(span)   # need >= 3 dips
    junk_left = MAX_JUNK
    k = -1
    while sum(not g.get('unlike_dips') for g in found) < max_signals:
        k += 1
        tt, ff = t[keep], f[keep]
        if tt.size < 100:
            break
        sd = 1.4826 * np.median(np.abs(ff - np.median(ff)))
        periods, long_ = period_grid(span, max_p)
        r = _power(tt, ff, sd, periods, on_chunk=(lambda parts, k=k: on_chunk(k, parts, periods.size)) if on_chunk else None,
                   oversample=COARSE_OVERSAMPLE if long_ else 10)
        snr = np.asarray(r.depth_snr)
        coarse = (np.asarray(r.period), np.asarray(r.power))
        # take the strongest peak that has at least 3 separate dips with data (rejects one-off glitches)
        order = np.argsort(np.nan_to_num(np.asarray(r.power), nan=-1))[::-1]
        i = int(order[0])
        for cand in order[:200]:
            P_, T0_, D_ = r.period[cand], r.transit_time[cand], r.duration[cand]
            ph = np.abs((tt - T0_ + 0.5 * P_) % P_ - 0.5 * P_) < 0.5 * D_
            if np.unique(np.round((tt[ph] - T0_) / P_)).size >= 3 and r.depth[cand] > 0:
                i = int(cand); break
        # refine the period around the chosen peak with a much finer grid
        j_ = int(np.clip(np.searchsorted(periods, r.period[i]), 1, periods.size - 1))
        step = np.log(periods[j_] / periods[j_ - 1])          # local grid step around the peak
        fine = r.period[i] * np.exp(np.linspace(-3 * step, 3 * step, 600))
        rf = _power(tt, ff, sd, fine, workers=1); j = int(np.nanargmax(rf.power))
        if rf.power[j] >= r.power[i] and rf.depth[j] > 0:
            r, i, snr = rf, j, np.asarray(rf.depth_snr)
        sig = dict(period=float(r.period[i]), t0=float(r.transit_time[i]), duration=float(r.duration[i]),
                   depth_ppm=float(r.depth[i] * 1e6), bls_snr=float(snr[i]))
        st_ = max(1, len(coarse[0]) // 4000)
        periodograms.append(dict(period=coarse[0][::st_], power=coarse[1][::st_]))
        hp = _half_period(tt, ff, sd, sig) if sig['depth_ppm'] > 0 else None
        if hp:          # every second dip is empty: the true period is twice as long
            sig.update(period=hp[0], t0=hp[1], depth_ppm=hp[3], period_doubled=True, half_period_sigma=hp[2])
        if progress:
            progress(k, sig)
        if not np.isfinite(sig['bls_snr']) or sig['bls_snr'] < min_snr or sig['depth_ppm'] <= 0:
            break
        # a few-dip signal whose single dips do not look alike (often one glitch or a data-gap edge folded at a long
        # period): it is still reported (the dips-alike rule makes it 'uncertain' at most), but it does not use up a
        # signal slot and cannot stop the search. Before this, four such ~370-day 'signals' on Kepler-910 ended the
        # search before its real 2.36-day planet (BLS SNR 23) was reached.
        try:
            dd = dip_depths(tt, ff, sig)
        except Exception:
            dd = None
        if dd is not None and len(dd) <= FEW_DIPS and dips_alike(dd) < 3 and junk_left > 0:
            junk_left -= 1
            sig['unlike_dips'] = True
            if any(abs(sig['period'] * h - g['period']) / g['period'] < 0.02 for g in found for h in (1, 2, 0.5)):
                periodograms.pop()
            else:
                found.append(sig)
            keep &= ~tv.in_transit_mask(t, [(sig['period'], sig['t0'], sig['duration'])], width_factor=3.0)
            continue
        # the same period again means the first signal was not fully removed (common for eclipsing
        # binaries and pulsating stars): report it once and stop searching this star
        dup = [g for g in found if any(abs(sig['period'] * h - g['period']) / g['period'] < 0.02 for h in (1, 2, 0.5))]
        if dup:
            g = dup[0]
            sec = _second_dip(tt, ff, sd, g, sig)
            if sec:
                # a second, separate dip at the same period: typical of an eclipsing binary (secondary eclipse)
                g['second_dip_phase'], g['second_dip_ppm'] = sec
            break   # either way, stop searching this star
        found.append(sig)
        mask = tv.in_transit_mask(t, [(sig['period'], sig['t0'], sig['duration'])], width_factor=3.0)
        keep &= ~mask
    return found, periodograms


# ------------------------------------------------------------------ 5-7. views, scores, verdict

class Scorer:
    def __init__(self, model_dir=os.path.join(os.path.dirname(__file__), 'models')):
        import joblib, torch
        from . import tv_models as M
        torch.set_num_threads(max(1, min(4, cpus())))
        self.M, self.torch = M, torch
        from .fetch_models import ensure
        ensure(model_dir)                 # the two big CNN files come from the GitHub release on first use
        self.cal = joblib.load(os.path.join(model_dir, 'calibrators.joblib'))
        self.manifest = json.load(open(os.path.join(model_dir, 'manifest.json')))
        self.feats = self.manifest['feats']
        self.gb, self.nets = {}, {}
        cf = os.path.join(model_dir, 'conformal.joblib')
        self.conf = joblib.load(cf) if os.path.exists(cf) else {}
        cp = os.path.join(model_dir, 'combiner.joblib')
        self.comb = joblib.load(cp) if os.path.exists(cp) else {}
        self.model_dir = model_dir
        lazy = os.environ.get('TV_LAZY_MODELS') == '1'   # dashboard: load a mission's networks only when first needed (saves memory)
        for m in MISSIONS:
            self.gb[m] = joblib.load(os.path.join(model_dir, f'{m}_gb.joblib'))
            if not lazy:
                self._load_nets(m)

    NET_CLASSES = {'cnn': lambda M: M.AstroNet(), 'tf': lambda M: M.PatchTransformer(), 'mamba': lambda M: M.PatchMamba(d=64, drop=0.2)}

    @property
    def net_kinds(self):          # which neural models this model set uses (v3: Mamba + Transformer; older sets: CNN + Transformer)
        return self.manifest.get('nets', ['cnn', 'tf'])

    @property
    def combine_kinds(self):
        return self.manifest.get('combine', ['gb', 'cnn', 'tf'])

    def _load_nets(self, m):
        for kind in self.net_kinds:
            cls = lambda kind=kind: self.NET_CLASSES[kind](self.M)
            if (m, kind) in self.nets:
                continue
            nets = []
            path = os.path.join(self.model_dir, f'{m}_{kind}.pt')
            try:      # memory-map the weights: they stay in the file instead of being copied into RAM twice
                sds, assign = self.torch.load(path, map_location='cpu', mmap=True, weights_only=True), True
            except (TypeError, RuntimeError):
                sds, assign = self.torch.load(path, map_location='cpu'), False
            for sd in sds:
                net = cls(); net.load_state_dict(sd, assign=assign) if assign else net.load_state_dict(sd); net.eval(); nets.append(net)
            del sds
            self.nets[(m, kind)] = nets

    def feats_for(self, mission):
        """Inputs of this mission's gradient-boosting model (v4: TESS also reads Gaia numbers, see gaia.py)."""
        return self.feats + self.manifest.get('feats_extra', {}).get(mission, [])

    def feature_row(self, rec, mission=None):
        x = np.array([float(rec.get(k, np.nan)) if rec.get(k) is not None else np.nan for k in self.feats_for(mission)], float)
        for j in [0, 1, 3, 4, 6, 7, 8]:     # same signed log as training (tv_common.feature_matrix)
            x[j] = np.sign(x[j]) * np.log1p(np.abs(x[j]))
        return x

    def score(self, recs, mission):
        torch = self.torch
        X = np.stack([self.feature_row(r, mission) for r in recs])
        g = torch.tensor(np.stack([r['global_astronet'] for r in recs]))
        l = torch.tensor(np.stack([r['local_astronet'] for r in recs]))
        self._load_nets(mission)
        raw = {'gb': np.mean([m.predict_proba(X)[:, 1] for m in self.gb[mission]], 0)}
        with torch.no_grad():
            for kind in self.net_kinds:
                raw[kind] = np.mean([torch.sigmoid(n(g, l)).numpy() for n in self.nets[(mission, kind)]], 0)
        out = {k: self.cal[f'{mission}_{k}'].predict(v) for k, v in raw.items()}
        sb = self.star_blind(X, g, l, mission)
        if sb is not None:
            out['_star_blind'] = sb
        if mission in self.comb:      # combined score: logistic regression on the three models' log-odds
            z = np.column_stack([np.log(np.clip(raw[k], 1e-4, 1 - 1e-4) / (1 - np.clip(raw[k], 1e-4, 1 - 1e-4))) for k in self.combine_kinds])
            out['combined'] = self.comb[mission].predict_proba(z)[:, 1]
            if mission in self.conf:   # separate combiner used only for the conformal guarantee
                out['_conformal_p'] = self.conf[mission]['combiner'].predict_proba(z)[:, 1]
                cx = self.conf[mission].get('cross')
                if cx:                 # steadier 95% check: the K fold combiners of the cross-conformal calibration
                    out['_cross_p'] = np.column_stack([c.predict_proba(z)[:, 1] for c in cx['combs']])
        return out


    def star_blind(self, X, g, l, mission):
        """Second opinion from the star-blind model set (models/starblind; TESS only): the same three models and combiner,
        retrained with counterfactual twins (the same star with a planet-shaped or a binary-shaped dip of the same period
        and depth) so the score follows the dip rather than the host star. Display only; never changes the verdict."""
        d = os.path.join(self.model_dir, 'starblind')
        if not os.path.exists(os.path.join(d, f'{mission}_gb.joblib')):
            return None
        if not hasattr(self, '_sb'):
            self._sb = {}
        if mission not in self._sb:
            import joblib
            nets = {}
            for kind in ('mamba', 'tf'):
                nets[kind] = []
                for sd in self.torch.load(os.path.join(d, f'{mission}_{kind}.pt'), map_location='cpu'):
                    n = self.NET_CLASSES[kind](self.M); n.load_state_dict(sd); n.eval(); nets[kind].append(n)
            self._sb[mission] = dict(gb=joblib.load(os.path.join(d, f'{mission}_gb.joblib')), nets=nets,
                                     comb=joblib.load(os.path.join(d, 'combiner.joblib'))[mission])
        m = self._sb[mission]; torch = self.torch
        lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
        with torch.no_grad():
            z = [lg(np.mean([q.predict_proba(X)[:, 1] for q in m['gb']], 0))] + \
                [lg(np.mean([torch.sigmoid(n(g, l)).numpy() for n in m['nets'][k]], 0)) for k in ('mamba', 'tf')]
        return m['comb'].predict_proba(np.column_stack(z))[:, 1]

    def explain(self, recs, mission):
        """What drove each score, for the live view (display only, never changes a result).
        Neural models: hide one patch of the folded views at a time (set it to the flat level, 0) and measure how much the
        model's log-odds drop, averaged over its copies. Gradient boosting: the same, swapping one check number at a time
        for its typical value among the training signals (models/gb_reference.json). Combined score: the weight of each model and its log-odds, so the sum can be shown."""
        torch, M = self.torch, self.M
        lgt = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
        ng, nl = M.G_PAD // M.G_PATCH, M.L_PAD // M.L_PATCH
        out = []
        X = np.stack([self.feature_row(r, mission) for r in recs])
        feats = self.feats_for(mission)
        gbs = self.gb[mission]
        try:
            with open(os.path.join(self.model_dir, 'gb_reference.json')) as fh:
                ref = [np.nan if v is None else v for v in json.load(fh)[mission]]
        except (OSError, KeyError):
            ref = []
        ref = (ref + [np.nan] * len(feats))[:len(feats)]
        raw_gb = np.mean([m.predict_proba(X)[:, 1] for m in gbs], 0)
        for i, r in enumerate(recs):
            g0 = torch.tensor(np.asarray(r['global_astronet'], np.float32)); l0 = torch.tensor(np.asarray(r['local_astronet'], np.float32))
            G = g0.repeat(1 + ng + nl, 1); L = l0.repeat(1 + ng + nl, 1)
            for j in range(ng):
                G[1 + j, j * M.G_PATCH:(j + 1) * M.G_PATCH] = 0
            for j in range(nl):
                L[1 + ng + j, j * M.L_PATCH:(j + 1) * M.L_PATCH] = 0
            e = dict(n_global=ng, n_local=nl, g_patch=M.G_PATCH, l_patch=M.L_PATCH, nets={})
            with torch.no_grad():
                for kind in self.net_kinds:
                    z = np.mean([n(G, L).numpy() for n in self.nets[(mission, kind)]], 0)
                    p = float(np.mean([torch.sigmoid(n(G[:1], L[:1])).numpy()[0] for n in self.nets[(mission, kind)]]))
                    e['nets'][kind] = dict(raw=p, importance=(z[0] - z[1:]).round(4).tolist())
            def val(k):
                v = r.get(k)
                return float(v) if v is not None and np.isfinite(float(v)) else None
            Xh = np.repeat(X[i:i + 1], 1 + X.shape[1], 0)
            for j in range(X.shape[1]):
                Xh[1 + j, j] = ref[j]          # swap in the typical value of the training signals
            zg = np.mean([lgt(m.predict_proba(Xh)[:, 1]) for m in gbs], 0)
            imp = zg[0] - zg[1:]
            e['gb'] = dict(raw=float(raw_gb[i]), inputs=[(feats[j], val(feats[j]), round(float(imp[j]), 4)) for j in np.argsort(-np.abs(imp))])
            raws = {'gb': float(raw_gb[i]), **{k: v['raw'] for k, v in e['nets'].items()}}
            if mission in self.comb:
                c = self.comb[mission]
                e['combine'] = dict(kinds=list(self.combine_kinds), weights=[float(w) for w in c.coef_[0]], intercept=float(c.intercept_[0]),
                                    logodds=[float(lgt(raws[k])) for k in self.combine_kinds])
            if mission in self.conf:
                a = self.conf[mission]['alphas']; a = a.get(CONFORMAL_ALPHA) or a[min(a, key=lambda k: abs(k - CONFORMAL_ALPHA))]
                e['conformal'] = dict(q0=float(a['q0']), q1=float(a['q1']))
            e['calibrated'] = {k: float(self.cal[f'{mission}_{k}'].predict([v])[0]) for k, v in raws.items()}
            e['raw'] = raws
            out.append(e)
        return out


# best model per mission in our own tests (E2 for Kepler, E4 for TESS)
MAIN_MODEL_V1 = {'kepler': 'cnn', 'tess': 'gb'}
MAIN_MODEL = {'kepler': 'combined', 'tess': 'combined'}    # v2 (3 Nov 2026), if the combiner file is present
MODEL_NAMES = {'gb': 'Gradient boosting', 'cnn': 'AstroNet CNN', 'tf': 'Transformer', 'mamba': 'Mamba-2', 'combined': 'Combined score'}


CONFORMAL_ALPHA = float(os.environ.get('TV_CONFORMAL_ALPHA', 0.05))


def triage(p, conf, alpha=0.05):
    """Conformal triage (label-conditional split conformal, calibrated on half of the validation stars).
    Guarantee (for stars like the calibration stars): at least (1 - alpha) of real planets keep 'planet' in their
    set, so at most alpha of real planets are called 'sure false alarm'; same for false alarms.
    Returns 'keep' (false alarm ruled out), 'drop' (planet ruled out) or 'needs a human'."""
    a = conf['alphas'].get(alpha) or conf['alphas'][min(conf['alphas'], key=lambda k: abs(k - alpha))]
    has_planet, has_false = (1 - p) <= a['q1'], p <= a['q0']
    if has_planet and not has_false:
        return dict(call='keep', text='keep: a false alarm is ruled out', alpha=alpha, p=p)
    if has_false and not has_planet:
        return dict(call='drop', text='drop: a planet is ruled out', alpha=alpha, p=p)
    return dict(call='needs a human', alpha=alpha, p=p, text='needs a human: ' + ('both answers are still possible' if has_planet else 'neither answer fits well'))


def star_group(teff, edges=(5500.0, 6500.0)):
    """Star group for the star-aware 95% check, from the TIC temperature: cool, mid (also when unknown) or hot."""
    try:
        teff = float(teff)
    except (TypeError, ValueError):
        return 'mid'
    if not math.isfinite(teff):
        return 'mid'
    return 'cool' if teff < edges[0] else ('hot' if teff >= edges[1] else 'mid')


def triage_star(p, conf, teff, alpha=0.05):
    """Star-aware 95% check (class-conditional split conformal calibrated separately for cool, mid and hot stars on
    the same calibration half). Where a group has too few calibration signals of a class, that class can never be ruled
    out there, so the call is 'needs a human' rather than a guess. Returns None for model sets without group cut-offs."""
    g = conf.get('groups', {}).get(alpha)
    if not g:
        return None
    grp = star_group(teff, conf.get('group_edges_teff', (5500.0, 6500.0)))
    q = g[grp]
    has_planet, has_false = (1 - p) <= q['q1'], p <= q['q0']
    call = 'keep' if has_planet and not has_false else ('drop' if has_false and not has_planet else 'needs a human')
    return dict(call=call, group=grp, alpha=alpha, p=p)


def cross_pvalues(pk, cx, group=None):
    """Class p-values of the cross-conformal check (Vovk 2015). pk: this signal's planet probability from each of the K
    fold combiners; cx['cal'][k] holds the calibration scores of the validation stars left out of fold k's combiner
    (s1 = 1 - p for planets, s0 = p for false alarms). With group, only calibration signals from that star group count."""
    c1 = c0 = n1 = n0 = 0
    for p, c in zip(pk, cx['cal']):
        s1, s0 = np.asarray(c['s1']), np.asarray(c['s0'])
        if group is not None:
            s1, s0 = s1[np.asarray(c['g1']) == group], s0[np.asarray(c['g0']) == group]
        c1 += int((s1 >= 1 - p).sum()); c0 += int((s0 >= p).sum()); n1 += len(s1); n0 += len(s0)
    return (c1 + 1) / (n1 + 1), (c0 + 1) / (n0 + 1)


def triage_cross(pk, conf, alpha=0.05, teff=None, star_aware=False):
    """95% check by class-conditional cross-conformal prediction over 5 folds of validation stars. It uses all validation
    stars for calibration instead of one half, so the number of signals sent to a person changes far less with the luck
    of the split (TESS test: 216-245 over 20 fold draws, against 67-542 for the half split). The guarantee is a little
    weaker in theory than split conformal (Vovk 2015); on TESS test stars coverage was 96.9% (planets), 95.9% (false alarms)."""
    cx = conf['cross']
    grp = star_group(teff, conf.get('group_edges_teff', (5500.0, 6500.0))) if star_aware else None
    p1, p0 = cross_pvalues(pk, cx, grp)
    has_planet, has_false = p1 > alpha, p0 > alpha
    call = 'keep' if has_planet and not has_false else ('drop' if has_false and not has_planet else 'needs a human')
    text = {'keep': 'keep: a false alarm is ruled out', 'drop': 'drop: a planet is ruled out'}.get(
        call, 'needs a human: ' + ('both answers are still possible' if has_planet else 'neither answer fits well'))
    out = dict(call=call, text=text, alpha=alpha, p=float(np.mean(pk)), p_planet=float(p1), p_false=float(p0), method='cross-conformal')
    if star_aware:
        out['group'] = grp
    return out


def triage_xfit(p, pk, conf, alpha=0.05, teff=None):
    """TESS 95% check (models v5, 7 Dec 2026). Planet side: star-aware, calibrated on cross-fitted scores. The whole TESS
    model stack was refitted 5 times on train+validation stars, so every one of those signals got an out-of-fold score
    (about 1,500 signals with 35+ hot-star planets, against 5 in the validation stars alone); the planet p-value of the
    released combined score p is computed within its star group (cool / mid / hot by TIC temperature).
    False-alarm side: the cross-conformal p-value (triage_cross), from the 5 fold combiners pk.
    Test stars: planets kept 98.3% (hot stars 93.2%, was 84.1%), false alarms 95.9%."""
    x = conf['xfit']
    grp = star_group(teff, conf.get('group_edges_teff', (5500.0, 6500.0)))
    s1 = np.asarray(x['s1'])[np.asarray(x['g1']) == grp]
    p1 = (1 + int((s1 >= 1 - p).sum())) / (1 + len(s1))
    _, p0 = cross_pvalues(pk, conf['cross'])
    has_planet, has_false = p1 > alpha, p0 > alpha
    call = 'keep' if has_planet and not has_false else ('drop' if has_false and not has_planet else 'needs a human')
    text = {'keep': 'keep: a false alarm is ruled out', 'drop': 'drop: a planet is ruled out'}.get(
        call, 'needs a human: ' + ('both answers are still possible' if has_planet else 'neither answer fits well'))
    return dict(call=call, text=text, group=grp, alpha=alpha, p=float(p), p_planet=float(p1), p_false=float(p0), method='cross-fitted, star-aware')


def verdict(p_main, others):
    """candidate if the main model's calibrated probability >= 0.5, false alarm if < 0.5;
    'uncertain' if it is within 0.35-0.65 or the other two models both disagree with it."""
    side = p_main >= 0.5
    disagree = all((p >= 0.5) != side for p in others)
    if 0.35 <= p_main <= 0.65 or disagree:
        return 'uncertain'
    return 'candidate' if side else 'false alarm'


def few_dips_unlike(rec):
    n = rec.get('n_transits', 99)
    return rec.get('dips_alike') is not None and n is not None and n <= FEW_DIPS and rec['dips_alike'] < 3


def pixel_warning(rec):
    lim = PIXEL_WARN.get(rec.get('mission_', 'kepler'))
    ps, po = rec.get('px_sigma', np.nan), rec.get('px_offset_arcsec', np.nan)
    return bool(lim and ps is not None and np.isfinite(ps) and ps > lim[0] and np.isfinite(po) and po > lim[1])


def flags(rec):
    out = []
    if rec.get('period_doubled'):
        out.append(f"the search first found half this period, but every second dip was empty ({rec.get('half_period_sigma', 0):.0f} sigma), so the period was doubled")
    tv_ = rec.get('ttv') or {}
    if tv_.get('wanders'):
        out.append(f"the dips do not arrive on a regular clock (timing variations, {tv_['sigma']:.0f} sigma, {tv_['n']} dips timed): "
                   'common when other planets tug on this one; it also makes odd and even dips look different')
    if np.isfinite(rec.get('odd_even_sigma', np.nan)) and rec['odd_even_sigma'] > 3:
        out.append(f"odd and even dips differ ({rec['odd_even_sigma']:.1f} sigma): possible eclipsing binary, or the period is half the true one, or the dip times wander")
    if (np.isfinite(rec.get('secondary_sigma', np.nan)) and rec['secondary_sigma'] > 5
            and rec.get('secondary_ppm', 0) > 0.1 * max(rec.get('depth_ppm', 0), 1)):
        out.append(f"dip at half phase ({rec['secondary_sigma']:.1f} sigma): possible eclipsing binary")
    if np.isfinite(rec.get('depth_ppm', np.nan)) and rec['depth_ppm'] > 30000:
        out.append('very deep dip (> 3%): too deep for most planets')
    if rec.get('n_transits', 99) < 3:
        out.append('fewer than 3 dips seen: period is less certain')
    if few_dips_unlike(rec):
        out.append(f"only {rec['dips_alike']} of the single dips look like the typical one (seen at 3 sigma and within 50% of its depth): "
                   'the signal may come from one or two odd events, not a repeating dip')
    rp = rec.get('rp_est_re', np.nan)
    if np.isfinite(rp) and rp > 2 * 11.2:
        out.append(f"estimated size {rp:.0f} Earth radii (> 2 Jupiters): too big for a planet, likely a star")
    cs, co = rec.get('cen_sigma', np.nan), rec.get('cen_offset_arcsec', np.nan)
    lw = LIGHT_OFFSET_WARN[rec.get('mission_', 'kepler')]
    if lw and np.isfinite(cs) and cs > lw[0] and np.isfinite(co) and co > lw[1]:
        out.append(f"the star's light moves during the dip ({cs:.1f} sigma; source about {co:.0f} arcsec away): "
                   "the dip may come from a nearby star")
    if pixel_warning(rec):
        src = rec.get('px_source') or {}
        out.append(f"camera images: the dip comes from about {rec['px_offset_arcsec']:.0f} arcsec away from the target "
                   f"({rec['px_sigma']:.1f} sigma): likely a nearby star"
                   + (f" (closest catalogue star: TIC {src['tic']}, T mag {src['tmag']:.1f})" if src.get('tic') else ''))
    ft = rec.get('fit') or {}
    if ft.get('fit_ok') and ft.get('grazing'):
        out.append(f"V-shaped / grazing dip (impact {ft['b']:.2f}, size ratio {ft['rp_rs']:.2f}): common for eclipsing binaries")
    if ft.get('fit_ok') and 'rho_star_cat' in ft and ft['rho_star_cat'] > 0:
        ratio = ft['rho_star_fit'] / ft['rho_star_cat']
        if ratio > 5 or ratio < 0.2:
            out.append(f"the dip's shape implies a star {ratio:.1f}x as dense as the catalogue says: "
                       "maybe not a planet on this star, an eccentric orbit, or a wrong period")
    ex = rec.get('exominer') or {}
    pm = rec.get('scores', {}).get(rec.get('main_model', ''), np.nan)
    if ex.get('score', np.nan) == ex.get('score', np.nan) and abs(ex['score'] - pm) > 0.5:
        out.append(f"NASA's ExoMiner++ disagrees (its score {ex['score']:.2f}, ours {pm:.2f}): look closely at this one")
    if 'second_dip_phase' in rec:
        out.append(f"a second, separate dip at the same period ({rec['second_dip_ppm']:.0f} ppm, {rec['second_dip_phase']:.2f} of an orbit away): "
                   "looks like an eclipsing binary")
    return out


def run(segs, meta, scorer, progress=print, stage=None):
    """stage(name, **data), if given, receives each step's real intermediate data for the live view."""
    t_start = time.time()
    stage = stage or (lambda *a, **k: None)
    if not segs:
        raise ValueError('No usable data points in this light curve.')
    progress('Detrending for the search (biweight)...')
    t, f = flatten_for_search(segs)
    stage('flatten', t=t, f=f)
    progress(f'Searching for repeating dips with BLS on {t.size:,} points...')
    def _found(k, s):
        progress(f"  search {k + 1}: period {s['period']:.4f} d, depth {s['depth_ppm']:.0f} ppm, BLS SNR {s['bls_snr']:.1f}")
        if s.get('period_doubled'):
            progress(f"    every second dip was empty ({s['half_period_sigma']:.0f} sigma), so the period was doubled")
        stage('peak', k=k, sig=s)
    sigs, pgrams = bls_search(t, f, progress=_found, on_chunk=lambda k, parts, n: stage('search', k=k, parts=parts, n=n))
    out = dict(meta=meta, n_points=int(t.size), time_span_days=float(t.max() - t.min()), signals=[],
               search_curve=(t, f), periodograms=pgrams)
    stage('searched', sigs=sigs)
    if not sigs:
        out['seconds'] = time.time() - t_start
        return out
    progress(f'Found {len(sigs)} signal(s). Building the folded views (spline fit) and check numbers...')
    rows = [dict(tce_period=s['period'], tce_time0bk=s['t0'], tce_duration=s['duration']) for s in sigs]
    recs = tv.process_star([s[0] for s in segs], [s[1] for s in segs], rows)
    stage('fold', sigs=sigs, recs=recs)
    progress('Light-position check, star size and catalogue match...')
    from . import extras as E, tv_centroid as C
    if '_star' in meta:            # star properties given by the caller (tests, offline use)
        star = meta['_star']
    else:
        star = E.star_props(meta['target'], meta['mission']) if meta['target'].upper().startswith(('KIC', 'TIC')) else {}
    out['star'] = star
    if '_gaia' in meta:
        gaia = meta['_gaia']
    elif meta['mission'] == 'tess' and np.isfinite(star.get('ra', np.nan)):
        rel = int(getattr(scorer, 'manifest', {}).get('gaia_release', {}).get('tess', 2))   # v5 models read Gaia DR3
        progress(f'Gaia DR{rel}: the star\'s wobble and its neighbours ...')
        from . import gaia as GA
        ra, dec = GA.to_gaia_epoch(star['ra'], star['dec'], star.get('pmra', np.nan), star.get('pmdec', np.nan), years=16.0 if rel == 3 else 15.5)
        gaia = GA.star_features(round(ra, 6), round(dec, 6), rel)
    else:
        gaia = {}
    out['gaia'] = gaia
    span = float(t.max() - t.min())
    for s, r in zip(sigs, recs):
        others = [(o['period'], o['t0'], o['duration']) for o in sigs if o is not s]
        sh = C.segment_shifts(meta.get('_cen', []), s['period'], s['t0'], s['duration'], others)
        r['cen_sigma'], r['cen_offset_arcsec'] = C.combine(sh, r.get('depth_ppm', np.nan), meta['mission'])
        r['contratio'] = star.get('contratio', np.nan); r['star_rad'] = star.get('star_rad', np.nan)
        r['rp_est_re'] = E.planet_radius(r.get('depth_ppm', np.nan), r['star_rad'])
        if gaia:
            from . import gaia as GA
            r.update(gaia); r['g_log_nb_depth'] = GA.nb_depth(r.get('depth_ppm', np.nan), gaia)
        r['known'] = E.known_match(meta['target'], meta['mission'], s['period'])
        r['exominer'] = E.exominer_match(meta['target'], meta['mission'], s['period'])
        try:
            r['ttv'] = transit_timing(t, f, s)
        except Exception:
            r['ttv'] = None
        try:
            r['dips'] = dip_depths(t, f, s); r['dips_alike'] = dips_alike(r['dips'])
        except Exception:
            r['dips'], r['dips_alike'] = [], None
        from .fit import fit_transit
        r['fit'] = fit_transit(t, f, s['period'], s['t0'], s['duration'], s['depth_ppm'], r['star_rad'],
                               star.get('star_logg', np.nan), meta['mission'])
        fp = r['fit'] if r['fit'] and r['fit']['fit_ok'] else None
        r['next_dips'] = E.next_dips(fp['period'] if fp else s['period'], fp['t0'] if fp else s['t0'],
                                     meta['mission'], span, s['duration'])
        stage('check', i=sigs.index(s), sig=s, rec=r, star=star)
    if meta.get('_pixel') and meta['target'].upper().startswith(('KIC', 'TIC')):
        progress('Pixel check: downloading camera images (Target Pixel Files) and making difference images...')
        try:
            stage('pixel_start')
            pixel_check(meta, sigs, recs, star, keep_files=meta.get('_keep_files', True))
            stage('pixel', recs=recs)
        except Exception as e:      # the pixel check is optional: never fail the whole run because of it
            progress(f'  pixel check skipped: {e}')
    progress('Scoring with the three models and the combined score...')
    probs = scorer.score(recs, meta['mission'])
    try:
        expl = scorer.explain(recs, meta['mission'])
    except Exception as e:          # display only: never fail the run because of it
        progress(f'  (explanations skipped: {e})'); expl = [None] * len(recs)
    main = MAIN_MODEL[meta['mission']] if meta['mission'] in scorer.comb else MAIN_MODEL_V1[meta['mission']]
    for i, (s, r) in enumerate(zip(sigs, recs)):
        p = {k: float(v[i]) for k, v in probs.items() if not k.startswith('_')}
        if '_cross_p' in probs:
            cf = scorer.conf[meta['mission']]
            if 'xfit' in cf:      # main check: star-aware planet side (cross-fitted), cross-conformal false-alarm side
                r['triage'] = triage_xfit(float(probs['combined'][i]), probs['_cross_p'][i], cf, CONFORMAL_ALPHA, star.get('star_teff'))
                r['triage_star'] = None     # the main check is already star-aware
            else:
                r['triage'] = triage_cross(probs['_cross_p'][i], cf, CONFORMAL_ALPHA)
                r['triage_star'] = triage_cross(probs['_cross_p'][i], cf, CONFORMAL_ALPHA, star.get('star_teff'), star_aware=True)
        elif '_conformal_p' in probs:
            r['triage'] = triage(float(probs['_conformal_p'][i]), scorer.conf[meta['mission']], CONFORMAL_ALPHA)
            r['triage_star'] = triage_star(float(probs['_conformal_p'][i]), scorer.conf[meta['mission']], star.get('star_teff'), CONFORMAL_ALPHA)
        r.update(s); r['scores'] = p; r['main_model'] = main; r['mission_'] = meta['mission']
        if '_star_blind' in probs:
            r['star_blind'] = float(probs['_star_blind'][i])
        if expl[i]:
            r['explain'] = expl[i]
        r['verdict'] = verdict(p[main], [p[k] for k in p if k != main])
        # (with the combined score, 'others' are the three single models: uncertain only if all three disagree)
        r['flags'] = flags(r)
        tr = r.get('triage')
        if tr and ((tr['call'] == 'keep' and r['verdict'] == 'false alarm') or (tr['call'] == 'drop' and r['verdict'] == 'candidate')):
            # the 95% check and the score point different ways: send it to a person (only widens the set, so the guarantee still holds)
            r['triage'] = dict(tr, call='needs a human', text='needs a human: the score and the 95% check disagree')
        if r['verdict'] == 'candidate' and (r.get('n_transits', 99) < 3 or 'second_dip_phase' in r or pixel_warning(r) or few_dips_unlike(r)):
            r['verdict'] = 'uncertain'   # too few dips to trust the period, eclipsing-binary sign, the dip comes from a neighbour,
                                         # or (6 dips or fewer) fewer than 3 single dips look like the typical one (validation/DIPS_ALIKE.md)
        out['signals'].append(r)
    out['seconds'] = time.time() - t_start
    stage('verdict', signals=out['signals'])
    return out


def pixel_check(meta, sigs, recs, star, keep_files=True):
    """Difference-image check for every signal (see tv_pixel). Adds px_* fields to each record."""
    from . import tv_pixel as X
    tpfs = X.download_tpfs(meta['target'], meta['mission'])
    meta['n_pixel_files'] = len(tpfs)
    res = X.check_signals(tpfs, [dict(period=s['period'], t0=s['t0'], duration=s['duration']) for s in sigs], meta['mission'])
    for r, x in zip(recs, res):
        r.update(x)
        lim = PIXEL_WARN.get(meta['mission'])
        if lim and np.isfinite(x['px_sigma']) and x['px_sigma'] > lim[0] and x['px_offset_arcsec'] > lim[1] and np.isfinite(star.get('ra', np.nan)):
            used = [g for g in x['px_segments'] if g.get('used')]
            if used:
                w = np.array([1 / g['err'] ** 2 for g in used])
                e = float(np.sum(w * [g['east'] for g in used]) / w.sum()); n = float(np.sum(w * [g['north'] for g in used]) / w.sum())
                r['px_source'] = X.nearby_source(star['ra'], star['dec'], e, n, meta['mission'])
    if not keep_files:
        for tp in tpfs:
            try:
                os.remove(tp.path)
            except Exception:
                pass


def summary_table(result):
    import pandas as pd
    rows = []
    for i, r in enumerate(result['signals']):
        rows.append({'target': result['meta']['target'], 'mission': result['meta']['mission'], 'signal': i + 1,
                     'verdict': r['verdict'], 'main_model': MODEL_NAMES[r['main_model']],
                     'p_main': round(r['scores'][r['main_model']], 3),
                     'p_gradient_boosting': round(r['scores']['gb'], 3), 'p_mamba': round(r['scores'].get('mamba', np.nan), 3), 'p_transformer': round(r['scores']['tf'], 3),
                     'p_combined': round(r['scores'].get('combined', np.nan), 3),
                     'trust_check_95': (r.get('triage') or {}).get('call', ''),
                     'star_blind_score': r.get('star_blind', float('nan')),
                     'star_aware_check_95': ((r.get('triage_star') or {}).get('call', '') + (f" ({r['triage_star']['group']} star)" if r.get('triage_star') else '')),
                     'period_days': round(r['period'], 5), 't0': round(r['t0'], 5), 'duration_hours': round(24 * r['duration'], 2),
                     'depth_ppm': round(r['depth_ppm'], 1), 'bls_snr': round(r['bls_snr'], 1),
                     'n_transits': r.get('n_transits'), 'odd_even_sigma': round(float(r.get('odd_even_sigma', np.nan)), 2),
                     'secondary_sigma': round(float(r.get('secondary_sigma', np.nan)), 2),
                     'planet_size_earth_radii': round(float(r.get('rp_est_re', np.nan)), 2),
                     'light_shift_sigma': round(float(r.get('cen_sigma', np.nan)), 2),
                     'source_offset_arcsec': round(float(r.get('cen_offset_arcsec', np.nan)), 1),
                     'pixel_offset_arcsec': round(float(r.get('px_offset_arcsec', np.nan)), 1),
                     'pixel_sigma': round(float(r.get('px_sigma', np.nan)), 2),
                     'nasa_exominer_pp': round(float((r.get('exominer') or {}).get('score', np.nan)), 3),
                     'catalogue': r.get('known', {}).get('status', ''), 'catalogue_name': r.get('known', {}).get('name', ''),
                     'next_dip_utc': (r.get('next_dips') or [{}])[0].get('utc', ''),
                     'flags': '; '.join(r['flags'])})
        if 'cnn' in r['scores']:      # older model sets only
            rows[-1]['p_cnn'] = round(r['scores']['cnn'], 3)
    return pd.DataFrame(rows)


def manifest(result, scorer):
    import platform, sklearn, torch, astropy
    return dict(tool='TransitVet', run_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), target={k: v for k, v in result['meta'].items() if not k.startswith('_')}, star=result.get('star', {}),
                n_points=result['n_points'], time_span_days=result['time_span_days'], seconds=result.get('seconds'),
                search=dict(method='BLS (astropy)', durations_days=SEARCH_DURATIONS.tolist(), min_period_days=MIN_PERIOD,
                            max_signals=MAX_SIGNALS, min_snr=MIN_SNR),
                models=scorer.manifest, versions=dict(python=platform.python_version(), numpy=np.__version__,
                                                      sklearn=sklearn.__version__, torch=torch.__version__, astropy=astropy.__version__))


def report_card(rec):
    """Plain-words list of every check for one signal: (check, what we found, status).
    status: 'pass' (looks like a planet), 'warn' (points to a false alarm), 'n/a' (could not check)."""
    f = lambda k: float(rec.get(k, np.nan)) if rec.get(k) is not None else np.nan
    rows = []
    def add(check, ok, text):
        rows.append((check, text, 'n/a' if ok is None else ('pass' if ok else 'warn')))
    tr = rec.get('triage')
    if tr:
        add(f"Trust check ({100 * (1 - tr['alpha']):.0f}% guarantee)", None if tr['call'] == 'needs a human' else tr['call'] == 'keep', tr['text'])
    n = rec.get('n_transits')
    add('Repeats', None if n is None else n >= 3, f'{n} dips seen' if n is not None else 'unknown')
    oe = f('odd_even_sigma')
    tv_ = rec.get('ttv') or {}
    wander = bool(tv_.get('wanders'))
    if wander and np.isfinite(oe) and oe > 3:
        add('Odd and even dips alike', None, f'difference {oe:.1f} sigma, but the dip times wander, which can cause it')
    else:
        add('Odd and even dips alike', None if not np.isfinite(oe) else oe <= 3, f'difference {oe:.1f} sigma' if np.isfinite(oe) else 'not measured')
    if tv_:
        rms = float(np.sqrt(np.mean(np.square(tv_['oc_min']))))
        add('Dips arrive on a regular clock', None if wander else True,
            f"{tv_['n']} dips timed, scatter {rms:.0f} min ({tv_['scatter_ratio']:.1f}x the expected)" + (f', timing variations {tv_["sigma"]:.0f} sigma (often a sign of other planets)' if wander else ''))
    if rec.get('dips'):
        dd = rec['dips']
        al = rec.get('dips_alike') or 0
        add('Single dips look alike', True if al >= 3 else (None if rec.get('n_transits', 99) > FEW_DIPS else False),
            f"{al} of {len(dd)} measured dips within 50% of the typical depth ({np.median([x[1] for x in dd]):.0f} ppm)")
    ss = f('secondary_sigma')
    add('No dip half an orbit later', None if not np.isfinite(ss) else ss <= 5, f'{ss:.1f} sigma' if np.isfinite(ss) else 'not measured')
    if 'second_dip_phase' in rec:
        add('No second dip at the same period', False, f"second dip {rec['second_dip_ppm']:.0f} ppm, {rec['second_dip_phase']:.2f} of an orbit away")
    else:
        add('No second dip at the same period', True, 'none found')
    cs, co = f('cen_sigma'), f('cen_offset_arcsec')
    lim = LIGHT_OFFSET_WARN[rec.get('mission_', 'kepler')]
    if lim is None:
        add('Light stays on the target star', None, 'not reliable on TESS (pixels 21 arcsec wide); the models still use it')
    elif np.isfinite(cs):
        bad = cs > lim[0] and np.isfinite(co) and co > lim[1]
        add('Light stays on the target star', not bad, f'shift {cs:.1f} sigma, source about {co:.0f} arcsec away' if np.isfinite(co) else f'shift {cs:.1f} sigma')
    else:
        add('Light stays on the target star', None, 'no position data in the files')
    if 'px_sigma' in rec:
        n = rec.get('px_n_segments', 0)
        if not n:
            add('Dip comes from the target (camera images)', None, 'dip too faint in the camera images, or no images')
        else:
            add('Dip comes from the target (camera images)', not pixel_warning(rec),
                f"source {rec['px_offset_arcsec']:.0f} arcsec from the target, {rec['px_sigma']:.1f} sigma ({n} segment{'s' if n > 1 else ''})")
    ft = rec.get('fit') or {}
    rp = ft.get('planet_radius_re', f('rp_est_re'))
    if np.isfinite(rp):
        err = ft.get('planet_radius_err')
        add('Size fits a planet', rp <= 2 * 11.2, f'about {rp:.1f}' + (f' ± {err:.1f}' if err and np.isfinite(err) else '') + ' Earth radii'
            + (f' ({rp / 11.2:.1f} Jupiters)' if rp > 6 else ''))
    else:
        add('Size fits a planet', None, 'star radius unknown')
    if ft.get('fit_ok'):
        add('Dip shape (U, not V)', not ft['grazing'], f"impact {ft['b']:.2f}, size ratio {ft['rp_rs']:.3f}")
        if 'rho_star_cat' in ft and ft['rho_star_cat'] > 0:
            r = ft['rho_star_fit'] / ft['rho_star_cat']
            add('Dip matches the star', 0.2 <= r <= 5, f'implied star density {r:.1f}x the catalogue value')
    else:
        add('Dip shape (U, not V)', None, 'transit fit failed')
    return rows
