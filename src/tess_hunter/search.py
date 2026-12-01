"""Box Least Squares (BLS) transit search.

BLS (Kovacs et al. 2002) tries every (period, duration, phase) combination, folds
the light curve, and asks: how much better does a flat line with a rectangular dip
fit the data than a flat line alone? A real transit gives a strong peak in that
"power" at the true period, plus weaker peaks at aliases (P/2, 2P, 3P, ...).
"""
from dataclasses import dataclass, field

import numpy as np
from astropy.timeseries import BoxLeastSquares

from .clean import clean, robust_std, values

# Trial transit durations in days (~43 min to ~6.7 h). M-dwarf planets have short
# transits (small star); Sun-like stars with longer periods have longer ones.
DEFAULT_DURATIONS = np.array([0.03, 0.045, 0.06, 0.08, 0.10, 0.13, 0.17, 0.22, 0.28])


@dataclass
class Signal:
    period: float
    t0: float            # mid-transit time (BTJD = BJD - 2457000)
    duration: float      # days
    depth: float         # fractional (BLS box depth: slightly below the true max depth)
    depth_err: float
    snr: float           # depth / depth_err
    sde: float           # signal detection efficiency: how much the peak stands out
    n_transits: int      # transits that actually have data
    index: int = 1       # 1 = strongest signal in this star, 2 = next after masking #1, ...
    flat: object = field(default=None, repr=False)       # LightCurve that was searched
    bls: object = field(default=None, repr=False)        # BoxLeastSquares instance
    periods: object = field(default=None, repr=False)    # periodogram x
    power: object = field(default=None, repr=False)      # periodogram y


def period_grid(time, min_period, max_period, min_duration, oversample=3):
    """Periods spaced so that, across the whole baseline, adjacent trials drift by at
    most min_duration/oversample. A wrong period by dP shifts the k-th transit by
    k*dP, so longer baselines need finer grids. Uniform steps in log(frequency)
    satisfy this at every period and are ~10x smaller than astropy's autoperiod,
    which assumes the worst case everywhere."""
    baseline = np.ptp(time)
    step = min_duration / (oversample * baseline)
    fmin, fmax = 1 / max_period, 1 / min_period
    n = int(np.ceil(np.log(fmax / fmin) / np.log1p(step)))
    return np.sort(1 / (fmin * (1 + step) ** np.arange(n + 1)))


def in_transit(time, period, t0, duration, factor=1.5):
    """Boolean mask of points within factor*duration/2 of any transit center."""
    phase = (np.asarray(time) - t0 + 0.5 * period) % period - 0.5 * period
    return np.abs(phase) < 0.5 * factor * duration


def _local_maxima(power, k):
    """Indices of the k highest local maxima of the periodogram."""
    p = np.nan_to_num(power, nan=-np.inf)
    peaks = np.where((p[1:-1] >= p[:-2]) & (p[1:-1] >= p[2:]))[0] + 1
    return peaks[np.argsort(p[peaks])[::-1][:k]]


def bls_search(flat, min_period=0.5, max_period=None, durations=DEFAULT_DURATIONS, oversample=3,
               max_grid=50_000, n_refine=25, min_transits=2):
    """BLS over a period grid; returns the best Signal with >= min_transits observed.

    Laptop trick for sectors years apart: the drift criterion can demand millions
    of trial periods. Then we search a coarse grid of max_grid periods (each sector
    still lines up internally, so real signals still make peaks), and re-search a
    fine grid around the n_refine strongest coarse peaks.
    """
    t = values(flat.time)
    y = values(flat.flux)
    # Use the robust scatter as every point's uncertainty: pipeline flux_err values
    # are often mis-estimated, and this makes depth/depth_err an honest SNR.
    dy = np.full_like(y, robust_std(y))
    if max_period is None:
        max_period = min(np.ptp(t) / 2, 30.0)
    durations = durations[durations < min_period]
    bls = BoxLeastSquares(t, y, dy)

    fine = period_grid(t, min_period, max_period, durations.min(), oversample)
    if len(fine) <= max_grid:
        res = bls.power(fine, durations)
        periods, power = np.asarray(res.period), np.asarray(res.power)
        candidates = [(i, res) for i in _local_maxima(power, n_refine)]
    else:
        coarse = np.geomspace(min_period, max_period, max_grid)
        res = bls.power(coarse, durations)
        periods, power = np.asarray(res.period), np.asarray(res.power)
        ratio = coarse[1] / coarse[0]
        candidates = []
        for i in _local_maxima(power, n_refine):
            lo, hi = coarse[i] / ratio, coarse[i] * ratio
            local = fine[(fine >= lo) & (fine <= hi)]
            if len(local) == 0:
                continue
            r = bls.power(local, durations)
            candidates.append((int(np.nanargmax(r.power)), r))

    candidates.sort(key=lambda c: -c[1].power[c[0]])
    sde_scale = (np.nanmean(power), np.nanstd(power))
    best = None
    for i, r in candidates:
        P, t0, dur = r.period[i], r.transit_time[i], r.duration[i]
        n_tr = int(np.sum(bls.compute_stats(P, dur, t0)["per_transit_count"] > 0))
        if best is None:
            best = (i, r, n_tr)
        if n_tr >= min_transits:
            best = (i, r, n_tr)
            break
    i, r, n_tr = best
    return Signal(
        period=float(r.period[i]), t0=float(r.transit_time[i]), duration=float(r.duration[i]),
        depth=float(r.depth[i]), depth_err=float(r.depth_err[i]), snr=float(r.depth_snr[i]),
        sde=float((r.power[i] - sde_scale[0]) / sde_scale[1]), n_transits=n_tr,
        flat=flat, bls=bls, periods=periods, power=power,
    )


def _same_period(p1, p2, tol=0.01):
    return any(abs(p1 / (p2 * r) - 1) < tol for r in (1, 2, 0.5, 3, 1 / 3))


def find_signals(raw_lc, max_signals=3, min_snr=7.0, window_days=1.0, **search_kw):
    """Iterative search: find the strongest signal, mask its transits, search again.

    Each signal gets two passes: the first locates transits; the second re-flattens
    the RAW light curve with all known transits masked (so the trend filter doesn't
    eat them) and refines. A star's first signal is always returned (so the summary
    table has a row per star); later ones only if SNR >= min_snr.

    This matters for hunting: in a star with a known planet, the known planet
    dominates the periodogram. Masking it is how you find a second, smaller planet.
    """
    time = values(raw_lc.time)
    signals = []
    found_mask = np.zeros(len(time), bool)

    def search(mask):
        flat = clean(raw_lc, window_days=window_days, mask=mask if mask.any() else None)
        keep = np.ones(len(flat), bool)
        for s in signals:
            keep &= ~in_transit(values(flat.time), s.period, s.t0, s.duration)
        return bls_search(flat[keep], **search_kw)

    for k in range(max_signals):
        first = search(found_mask)
        refined = search(found_mask | in_transit(time, first.period, first.t0, first.duration))
        refined.index = k + 1
        if k > 0 and refined.snr < min_snr:
            break
        if any(_same_period(refined.period, s.period) for s in signals):
            # Masking the transits didn't remove it: a smooth periodic signal
            # (rotation, pulsation, ellipsoidal binary) rather than a transit.
            break
        signals.append(refined)
        if refined.snr < min_snr:
            break
        found_mask |= in_transit(time, refined.period, refined.t0, refined.duration)
    return signals
