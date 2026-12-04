"""Name the place nearest to a latitude/longitude, offline.

Data: GeoNames places with 1,000+ people (cities1000, CC BY 4.0, www.geonames.org), as packed in the
reverse_geocoder project; stored as data/places_xy.npz (positions) and data/places_names.txt.gz (one 'name|district|region|country code' line
per place, read only when needed, to keep memory low; about 145,000 places).
"""
import os
import numpy as np

_XY = os.path.join(os.path.dirname(__file__), 'data', 'places_xy.npz')
_NAMES = os.path.join(os.path.dirname(__file__), 'data', 'places_names.txt.gz')
_R_EARTH_KM = 6371.0
_cache = {}


def _unit(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def _load():
    if 'tree' not in _cache:
        from scipy.spatial import cKDTree
        with np.load(_XY) as z:
            _cache['tree'] = cKDTree(_unit(z['lat'].astype(float), z['lon'].astype(float)).astype(np.float32))
    return _cache['tree']


def _row(i):
    import gzip, itertools
    with gzip.open(_NAMES, 'rt', encoding='utf-8') as f:
        line = next(itertools.islice(f, int(i), None))
    return (line.rstrip('\n').split('|') + ['', '', '', ''])[:4]


def _country(cc):
    try:
        import pytz
        return pytz.country_names.get(cc.lower(), cc)
    except Exception:
        return cc


def nearest(lat, lon):
    """dict(name, district, region, country, km) of the nearest listed place, or None if the input is not usable."""
    if not (np.isfinite(lat) and np.isfinite(lon)):
        return None
    tree = _load()
    dist, i = tree.query(_unit(lat, lon))
    km = 2 * _R_EARTH_KM * np.arcsin(min(dist / 2, 1.0))
    name, adm2, adm1, cc = _row(i)
    return dict(name=name, district=adm2, region=adm1, country=_country(cc), km=float(km))


def describe(lat, lon):
    """Short plain description, e.g. 'near Perur, Coimbatore, Tamil Nadu, India'."""
    try:
        p = nearest(lat, lon)
    except Exception:
        return ''
    if not p:
        return ''
    parts = [p['name']] + [x for x in (p['district'], p['region'], p['country']) if x and x != p['name']]
    where = ', '.join(dict.fromkeys(parts))
    if p['km'] < 25:
        return f'near {where}'
    if p['km'] < 300:
        return f"about {p['km']:.0f} km from {where}"
    return f"far from any town (nearest: {where}, {p['km']:.0f} km away)"
