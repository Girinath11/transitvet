import numpy as np
from transitvet import tv_kepler as tv, pipeline as P
from conftest import transit_lc


def _rec(**kw):
    t, f = transit_lc(**kw)
    row = dict(tce_period=kw.get('period', 3.3), tce_time0bk=kw.get('t0', 1.0), tce_duration=kw.get('duration', 0.12))
    return tv.process_star([t], [f], [row])[0]


def test_views_have_astronet_shapes():
    r = _rec()
    assert r['global_astronet'].shape == (2001,) and r['local_astronet'].shape == (201,)
    assert np.isfinite(r['global_astronet']).all() and np.isfinite(r['local_astronet']).all()
    assert r['local_astronet'].min() < -0.5          # the dip is visible in the zoomed view


def test_odd_even_difference_is_detected():
    assert _rec(odd_even=0.0)['odd_even_sigma'] < 3
    assert _rec(odd_even=0.4, depth=0.005)['odd_even_sigma'] > 3


def test_secondary_check():
    assert _rec(secondary=0.003, depth=0.01, period=2.7)['secondary_sigma'] > 5


def test_verdict_rules():
    assert P.verdict(0.9, [0.8, 0.9, 0.7]) == 'candidate'
    assert P.verdict(0.1, [0.2, 0.1, 0.3]) == 'false alarm'
    assert P.verdict(0.5, [0.9, 0.9, 0.9]) == 'uncertain'          # middle band
    assert P.verdict(0.9, [0.1, 0.2, 0.3]) == 'uncertain'          # all single models disagree


def test_triage_calls():
    conf = dict(alphas={0.05: dict(q1=0.6, q0=0.3)})
    assert P.triage(0.9, conf)['call'] == 'keep'       # 1-p=0.1<=0.6 planet possible; p=0.9>0.3 false alarm ruled out
    assert P.triage(0.1, conf)['call'] == 'drop'       # 1-p=0.9>0.6 planet ruled out
    assert P.triage(0.35, conf)['call'] == 'needs a human'


def test_star_aware_triage():
    inf = float('inf')
    g = {0.05: dict(cool=dict(q1=0.6, q0=0.3), mid=dict(q1=0.5, q0=0.2), hot=dict(q1=inf, q0=0.1))}
    conf = dict(alphas={0.05: dict(q1=0.6, q0=0.3)}, groups=g, group_edges_teff=[5500.0, 6500.0])
    assert P.star_group(5000) == 'cool' and P.star_group(6000) == 'mid' and P.star_group(7000) == 'hot'
    assert P.star_group(None) == 'mid' and P.star_group(float('nan')) == 'mid'
    assert P.triage_star(0.9, conf, 5000)['call'] == 'keep'
    assert P.triage_star(0.1, conf, 6000)['call'] == 'drop'
    r = P.triage_star(0.9, conf, 7000)     # too few hot planets to calibrate: planet can never be ruled out
    assert r['group'] == 'hot' and r['call'] == 'keep'
    assert P.triage_star(0.05, conf, 7000)['call'] == 'needs a human'
    assert P.triage_star(0.5, dict(alphas={}), 5000) is None


def test_pixel_warning_rule():
    lim = P.PIXEL_WARN['tess']
    assert P.pixel_warning(dict(mission_='tess', px_sigma=lim[0] + 1, px_offset_arcsec=lim[1] + 5))
    assert not P.pixel_warning(dict(mission_='tess', px_sigma=lim[0] + 1, px_offset_arcsec=lim[1] - 5))
    assert not P.pixel_warning(dict(mission_='tess', px_sigma=float('nan'), px_offset_arcsec=99.0))
    assert not P.pixel_warning(dict(mission_='kepler', px_sigma=40.0, px_offset_arcsec=99.0))   # not validated on Kepler


def test_star_blind_second_opinion():
    import numpy as np, torch
    sc = P.Scorer()
    X = np.zeros((2, len(sc.feats_for('tess')))); X[:] = np.nan
    from transitvet import tv_models as M
    g = torch.zeros(2, 2001); l = torch.zeros(2, 201)
    p = sc.star_blind(X, g, l, 'tess')
    assert p is not None and p.shape == (2,) and np.all((p >= 0) & (p <= 1))
    assert sc.star_blind(X, g, l, 'kepler') is None          # trained for TESS only


def test_cross_conformal_check():
    """The shipped TESS model set carries a 5-fold cross-conformal check; a clear planet score is kept, a clear false alarm dropped."""
    import joblib, os
    from transitvet import pipeline as P
    cf = joblib.load(os.path.join(os.path.dirname(P.__file__), 'models', 'conformal.joblib'))['tess']
    assert 'cross' in cf and len(cf['cross']['combs']) == 5
    hi, lo = P.triage_cross([0.99] * 5, cf), P.triage_cross([0.01] * 5, cf)
    assert hi['call'] == 'keep' and lo['call'] == 'drop'
    assert 0 < hi['p_planet'] <= 1 and hi['method'] == 'cross-conformal'
    s = P.triage_cross([0.5] * 5, cf, teff=7000, star_aware=True)
    assert s['group'] == 'hot' and s['call'] in ('keep', 'drop', 'needs a human')


def test_unlike_dip_signals_do_not_use_up_the_search():
    """A long-period 'signal' made of one big glitch must not stop the search before a real short-period dip is reached."""
    import numpy as np
    from transitvet import pipeline as P
    rng = np.random.default_rng(3)
    t = np.arange(0, 400, 0.02); f = 1 + 60e-6 * rng.standard_normal(t.size)
    f[np.abs(((t - 1.0 + 1.25) % 2.5) - 1.25) < 0.05] -= 300e-6          # real 2.5-day dips
    for c in (50.0, 170.0, 290.0):                                       # three unlike events at a 120-day spacing
        f[np.abs(t - c) < 0.06] -= (3000e-6 if c == 50.0 else 150e-6)
    found, _ = P.bls_search(t, f, max_signals=1)
    assert any(abs(s['period'] - 2.5) < 0.01 and not s.get('unlike_dips') for s in found)


def test_cross_fitted_star_aware_check():
    """The TESS check uses cross-fitted calibration scores with enough hot-star planets to rule out a planet there."""
    import joblib, os
    from transitvet import pipeline as P
    cf = joblib.load(os.path.join(os.path.dirname(P.__file__), 'models', 'conformal.joblib'))['tess']
    assert (cf['xfit']['g1'] == 'hot').sum() >= 30
    lo = P.triage_xfit(0.01, [0.01] * 5, cf, teff=7000)
    hi = P.triage_xfit(0.99, [0.99] * 5, cf, teff=7000)
    assert lo['call'] == 'drop' and hi['call'] == 'keep' and lo['group'] == 'hot'
