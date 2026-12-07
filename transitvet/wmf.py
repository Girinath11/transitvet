"""Whitened matched-filter transit search with a CFAR threshold (TransitVet's own signal-processing detector).

Why: box least squares (BLS) treats the noise as white and the dip as a box. Real light curves keep correlated
noise after detrending (granulation, spots, pulsation, instrument drifts), so BLS peaks can come from noise, and a
fixed SNR cut (7.1) gives a different false-alarm rate on every star. This module follows classical detection theory:

 1. Noise model.   Fit an autoregressive model AR(p) to the detrended light curve (Burg-free Yule-Walker with gaps,
                   order by AIC). Its inverse is a whitening filter  e[n] = x[n] - sum_k a_k x[n-k].
 2. Matched filter. The template is a limb-darkened transit of unit depth and duration D. Data and template pass the
                   same whitening filter; the correlation N[n] = sum_m e[n+m] h_w[m] and the template energy
                   E[n] = sum_m v[n+m] h_w[m]^2 (v = 1 where data exist) give the single-event statistic
                   SES[n] = N[n] / (sigma_e sqrt(E[n])) and the depth estimate N[n] / E[n].
 3. Folding.       For period P and epoch t0, the multiple-event statistic adds the events coherently:
                   MES(P, t0) = sum_k N[t0 + kP] / (sigma_e sqrt(sum_k E[t0 + kP])).
                   With white Gaussian noise, MES is N(0, 1) at a wrong (P, t0) and has mean delta*sqrt(sum E)/sigma_e
                   at the true one: the generalised likelihood-ratio test for a known shape and unknown depth.
 4. CFAR.          The periodogram MES_max(P) is compared with a threshold that adapts to its own background, as in a
                   cell-averaging CFAR radar detector: T(P) = med + kappa * 1.4826 MAD over neighbouring period cells
                   (guard cells left out). kappa is set once, for a target false-alarm probability, from inverted
                   light curves (where no real dips exist).

All arrays are on a uniform time grid; gaps carry zero weight. Pure numpy/scipy, no training, no machine learning.
"""
import numpy as np
from scipy.linalg import solve_toeplitz

DURATIONS = np.array([0.04, 0.06, 0.08, 0.12, 0.17, 0.25, 0.35])   # days, same trial durations as the BLS search
U1, U2 = 0.40, 0.25                                                 # quadratic limb darkening (typical, as in the injections)


# ------------------------------------------------------------------ 0. uniform grid
def to_grid(t, x):
    """Put samples on a uniform grid of the median cadence. Returns (t_grid, x_grid, valid)."""
    dt = float(np.median(np.diff(t)))
    n = np.round((t - t[0]) / dt).astype(int)
    N = n[-1] + 1
    xg = np.zeros(N); v = np.zeros(N, bool)
    xg[n] = x; v[n] = True
    return t[0] + dt * np.arange(N), xg, v, dt


# ------------------------------------------------------------------ 1. noise model and whitening filter
def autocov(x, v, maxlag):
    """Autocovariance with gaps: average of x[n] x[n+k] over pairs where both samples exist."""
    xv = np.where(v, x, 0.0); vv = v.astype(float)
    nfft = 1 << int(np.ceil(np.log2(2 * len(x))))
    Fx, Fv = np.fft.rfft(xv, nfft), np.fft.rfft(vv, nfft)
    num = np.fft.irfft(Fx * np.conj(Fx), nfft)[:maxlag + 1]
    cnt = np.fft.irfft(Fv * np.conj(Fv), nfft)[:maxlag + 1]
    return num / np.maximum(np.round(cnt), 1)


def fit_ar(x, v, max_order=24):
    """AR coefficients a_1..a_p (Yule-Walker), order chosen by AIC. Dips and spikes are clipped first, so the noise
    model describes the noise, not the transits."""
    s = 1.4826 * np.median(np.abs(x[v] - np.median(x[v])))
    xc = np.clip(x, -4 * s, 4 * s)
    r = autocov(xc, v, max_order)
    n_eff = v.sum()
    best = (np.log(r[0]) , np.zeros(0))
    for p in range(1, max_order + 1):
        try:
            a = solve_toeplitz(r[:p], r[1:p + 1])
        except np.linalg.LinAlgError:
            break
        var = r[0] - a @ r[1:p + 1]
        if not var > 0:
            break
        aic = np.log(var) + 2 * p / n_eff
        if aic < best[0]:
            best = (aic, a)
    return best[1]


def whiten(x, v, a):
    """e[n] = x[n] - sum_k a_k x[n-k]; valid only where x[n-p..n] all exist (the filter restarts after gaps)."""
    p = len(a)
    e = np.where(v, x, 0.0).copy()
    for k in range(1, p + 1):
        e[k:] -= a[k - 1] * np.where(v, x, 0.0)[:-k]
    ok = v.copy()
    for k in range(1, p + 1):
        ok[k:] &= v[:-k]
    ok[:p] = False
    return np.where(ok, e, 0.0), ok


# ------------------------------------------------------------------ 2. matched filter
def template(D, dt):
    """Unit-depth limb-darkened transit of duration D on the grid (central transit, small planet), negative = dip."""
    m = max(1, int(np.ceil(D / dt)))
    tau = (np.arange(m) - (m - 1) / 2) * dt / (D / 2)
    mu = np.sqrt(np.clip(1 - tau ** 2, 0, 1))
    prof = (1 - U1 * (1 - mu) - U2 * (1 - mu) ** 2) / (1 - U1 / 3 - U2 / 6)
    return -prof / prof.max()


def matched_filter(e, ok, a, D, dt):
    """N[n] (correlation with the whitened template centred at n) and E[n] (its energy over the samples present)."""
    h = template(D, dt)
    p = len(a)
    hw = np.concatenate([h, np.zeros(p)])
    for k in range(1, p + 1):                       # the template through the same whitening filter
        hw[k:] -= a[k - 1] * np.concatenate([h, np.zeros(p)])[:-k]
    L = len(hw); c = (len(h) - 1) // 2
    nfft = 1 << int(np.ceil(np.log2(len(e) + L)))
    Fh, Fh2 = np.fft.rfft(hw[::-1], nfft), np.fft.rfft((hw ** 2)[::-1], nfft)
    Nn = np.fft.irfft(np.fft.rfft(e, nfft) * Fh, nfft)[L - 1:L - 1 + len(e)]
    En = np.fft.irfft(np.fft.rfft(ok.astype(float), nfft) * Fh2, nfft)[L - 1:L - 1 + len(e)]
    # index n of Nn is the template starting at n; shift so it is centred on the dip
    Nn = np.concatenate([np.zeros(c), Nn[:len(e) - c]]); En = np.concatenate([np.zeros(c), En[:len(e) - c]])
    En[En < 1e-12] = 0.0
    return Nn, En


# ------------------------------------------------------------------ 3. folding into the multiple-event statistic
def period_grid(span, dt_eff, pmin=0.6, pmax=None):
    pmax = pmax or span / 3.0
    # a transit drifts by less than one (decimated) sample over the whole span
    step = dt_eff / span
    return np.exp(np.arange(np.log(pmin), np.log(pmax), step))


def fold_mes(Nn, En, sig_e, dt, D, t0_grid, pmin=0.6, pmax=None, min_events=3, drift=0.03, chunk=128):
    """MES periodogram for one duration. Returns periods, MES_max(P), best epoch, best depth.
    The filter output is smooth on the scale of D, so it is decimated to steps of about D/3. Trial periods are spaced so
    that a dip drifts by at most max(step, `drift` days) over the whole span (the same tolerance as the BLS grid).
    Periods are processed in chunks with one bincount each (vectorised phase folding)."""
    q = max(1, int(D / (3 * dt)))
    Nd, Ed = Nn[::q], En[::q]; dq = dt * q
    keep = Ed > 0
    idx = np.nonzero(keep)[0]; Nd, Ed = Nd[keep], Ed[keep]
    tt = idx * dq
    span = len(Nn) * dt
    P = period_grid(span, max(dq, drift), pmin, pmax)
    mes = np.full(P.size, -np.inf); ep = np.zeros(P.size); dep = np.zeros(P.size)
    n = tt.size
    for c0 in range(0, P.size, chunk):
        Pc = P[c0:c0 + chunk]; M = Pc.size
        nb = int(np.ceil(Pc.max() / dq)) + 1
        b = np.floor(np.mod(tt[None, :], Pc[:, None]) / dq).astype(np.int64) + nb * np.arange(M)[:, None]
        b = b.ravel()
        sN = np.bincount(b, np.tile(Nd, M), M * nb).reshape(M, nb)
        sE = np.bincount(b, np.tile(Ed, M), M * nb).reshape(M, nb)
        cnt = np.bincount(b, None, M * nb).reshape(M, nb)
        with np.errstate(divide='ignore', invalid='ignore'):
            m = sN / (sig_e * np.sqrt(sE))
        m[(cnt < min_events) | ~(sE > 0)] = -np.inf
        jj = np.argmax(m, 1); r = np.arange(M)
        mes[c0:c0 + M] = m[r, jj]; ep[c0:c0 + M] = t0_grid + (jj + 0.5) * dq
        dep[c0:c0 + M] = sN[r, jj] / np.maximum(sE[r, jj], 1e-30)
    return P, mes, ep, dep


# ------------------------------------------------------------------ 4. CFAR threshold
def cfar(P, mes, window=301, guard=10):
    """Cell-averaging CFAR along log-period: background level and spread from neighbouring cells (guard cells
    around the cell under test left out). Returns (median, robust sigma) for each cell."""
    n = mes.size; med = np.empty(n); sd = np.empty(n)
    x = np.where(np.isfinite(mes), mes, np.nan)
    stride = max(1, n // 4000)                        # evaluate the background on a coarser set of cells, then interpolate
    cells = np.arange(0, n, stride)
    mm, ss = [], []
    for i in cells:
        lo, hi = max(0, i - window // 2), min(n, i + window // 2 + 1)
        ref = np.concatenate([x[lo:max(lo, i - guard)], x[min(hi, i + guard + 1):hi]])
        ref = ref[np.isfinite(ref)]
        if ref.size < 10:
            mm.append(np.nan); ss.append(np.nan); continue
        m = np.median(ref); mm.append(m); ss.append(1.4826 * np.median(np.abs(ref - m)))
    med = np.interp(np.arange(n), cells, np.nan_to_num(mm, nan=np.nanmedian(mm)))
    sd = np.interp(np.arange(n), cells, np.nan_to_num(ss, nan=np.nanmedian(ss)))
    return med, np.maximum(sd, 1e-6)


# ------------------------------------------------------------------ the whole search
def search(t, x, durations=DURATIONS, max_order=24, pmin=0.6, pmax=None, kappa=None, mes_min=None, max_signals=5):
    """Whitened matched-filter search on a detrended light curve x(t) (relative flux minus 1).
    A signal is reported when its MES passes the CFAR threshold (kappa) and/or a fixed MES floor (mes_min).
    Returns a list of dicts with period, t0, duration, depth_ppm, mes, cfar_z (= (MES - med) / sd) and AR order."""
    tg, xg, v, dt = to_grid(np.asarray(t, float), np.asarray(x, float))
    a = fit_ar(xg, v, max_order)
    e, ok = whiten(xg, v, a)
    sig_e = 1.4826 * np.median(np.abs(e[ok] - np.median(e[ok])))
    found = []
    mask = np.ones(len(e), bool)
    for _ in range(max_signals):
        best = None
        for D in durations:
            Nn, En = matched_filter(np.where(mask, e, 0.0), ok & mask, a, D, dt)
            P, mes, ep, dep = fold_mes(Nn, En, sig_e, dt, D, tg[0], pmin, pmax)
            med, sd = cfar(P, mes)
            z = (mes - med) / sd
            stat = z if kappa is not None else mes
            i = int(np.nanargmax(np.where(np.isfinite(stat), stat, -np.inf)))
            cand = dict(period=float(P[i]), t0=float(ep[i]), duration=float(D), depth_ppm=float(dep[i] * 1e6),
                        mes=float(mes[i]), cfar_z=float(z[i]), ar_order=len(a))
            key = cand['cfar_z'] if kappa is not None else cand['mes']
            if best is None or key > (best['cfar_z'] if kappa is not None else best['mes']):
                best = cand
        passed = (kappa is None or best['cfar_z'] >= kappa) and (mes_min is None or best['mes'] >= mes_min)
        if not passed or best['depth_ppm'] <= 0:
            found.append(dict(best, detected=False)); break
        found.append(dict(best, detected=True))
        ph = np.abs((tg - best['t0'] + 0.5 * best['period']) % best['period'] - 0.5 * best['period'])
        mask &= ph > 1.5 * best['duration']
    return found


def top_peaks(t, x, durations=DURATIONS, max_order=24, pmin=0.6, pmax=None):
    """One pass over all durations. For each duration the top MES peak is standardised by the periodogram's own median and
    robust spread (a CFAR normalisation: the background is estimated from all period cells, which a single planet barely
    moves). Returns the best peak by MES, the best by CFAR z, and the AR order. x = relative flux minus 1."""
    tg, xg, v, dt = to_grid(np.asarray(t, float), np.asarray(x, float))
    a = fit_ar(xg, v, max_order)
    e, ok = whiten(xg, v, a)
    sig_e = 1.4826 * np.median(np.abs(e[ok] - np.median(e[ok])))
    bm = bz = None
    for D in durations:
        Nn, En = matched_filter(e, ok, a, D, dt)
        P, mes, ep, dep = fold_mes(Nn, En, sig_e, dt, D, tg[0], pmin, pmax)
        fin = np.isfinite(mes)
        if not fin.any():
            continue
        med = np.median(mes[fin]); sd = 1.4826 * np.median(np.abs(mes[fin] - med))   # CFAR: this star's own noise floor
        i = int(np.argmax(np.where(fin, mes, -np.inf))); z = (mes[i] - med) / max(sd, 1e-6)
        c = dict(period=float(P[i]), t0=float(ep[i]), duration=float(D), mes=float(mes[i]), z=float(z), depth_ppm=float(dep[i] * 1e6))
        if bm is None or c['mes'] > bm['mes']:
            bm = c
        if bz is None or c['z'] > bz['z']:
            bz = c
    return bm, bz, len(a)
