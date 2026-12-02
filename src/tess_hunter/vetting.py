"""Vetting: is a BLS signal plausibly a planet, or an impostor?

Most periodic dips in TESS data are NOT planets. The usual impostors:

* Eclipsing binary (EB): two stars eclipsing each other. Clues:
  - Odd/even depth difference. If the two stars differ, the primary and secondary
    eclipses have different depths. BLS often locks onto HALF the true period,
    folding both eclipses together, and then odd and even "transits" differ.
  - Secondary eclipse at phase 0.5. When the companion passes BEHIND the primary,
    light drops again. A planet's own light is far too faint to show this in TESS
    for nearly all cases, so a significant secondary means a self-luminous companion.
  - V shape. A planet is small next to its star, so once it's fully on the disk the
    light curve is flat-ish (U shape, curved by limb darkening). Two similar-size
    stars, or a grazing geometry, give a V. Caveat: grazing planets are V-shaped too.
* Background/nearby EB blended into the same TESS pixels (21" each). The star's
  "contamination ratio" from the TIC and the cross-match against nearby known
  signals help; truly ruling it out needs pixel-level analysis (centroids).
* Stellar variability / systematics: if a sinusoid fits as well as a box, it's
  likely spots/pulsation, not a transit.
* Too big: if depth implies a companion > ~2 Jupiter radii, it's a star.
"""
import numpy as np
from scipy.optimize import curve_fit

from .clean import robust_std, values

R_SUN_IN_R_EARTH = 109.1
R_JUP_IN_R_EARTH = 11.21

ODD_EVEN_SIGMA = 3.0
SECONDARY_SIGMA = 3.0
VARIABILITY_RATIO = 3.0  # raw scatter / flattened scatter, at the same cadence
DURATION_FACTOR = 2.0   # observed box may exceed the physical maximum by this much
MAX_NOISE = 0.01         # 1% per-bin scatter: data quality too poor to trust
MIN_SDE = 7.0           # periodogram peak must stand clear of the periodogram's own noise
SHAPE_MIN_SNR = 12.0     # below this a shape fit is mostly noise
V_SHAPE_FLAT_FRACTION = 0.2
U_SHAPE_FLAT_FRACTION = 0.4


def max_transit_duration(period_d, rstar, mstar=None):
    """Longest possible transit (central, circular orbit), in days.

    Kepler's third law gives the orbit size: a^3 = G M P^2 / 4 pi^2, i.e.
    a [R_sun] = 215 * (M [M_sun] * (P [yr])^2)^(1/3). The planet crosses the
    full stellar diameter in at most T = (P / pi) * arcsin(R_star / a).
    For M dwarfs mass ~ radius in solar units, a fair fallback when mass is unknown.
    """
    mstar = mstar or rstar
    a = 215.0 * (mstar * (period_d / 365.25) ** 2) ** (1 / 3)
    return period_d / np.pi * np.arcsin(np.minimum(1.0, 1.1 * rstar / a))  # 1.1: allow for planet size


def duration_too_long(duration_d, period_d, rstar, mstar=None, shortest_trial=0.03):
    """True if a box this long can't be a transit. BLS durations come from a coarse
    grid, so never flag a duration that is the shortest trial available."""
    if not rstar or not np.isfinite(rstar):
        return False
    limit = max(DURATION_FACTOR * max_transit_duration(period_d, rstar, mstar), 1.01 * shortest_trial)
    return duration_d > limit


def trapezoid(t, depth, t14, ingress_frac, dt=0.0, exposure=0.0):
    """Trapezoid transit model centered at dt. ingress_frac = T12/T14 (0..0.5):
    0 means a box (flat-bottomed), 0.5 means a pure V. Averaged over the exposure
    time, because long exposures smear sharp ingress/egress into a V-like shape."""
    offsets = np.linspace(-0.5, 0.5, 7) * exposure if exposure > 0 else np.zeros(1)
    tt = np.abs(np.asarray(t)[:, None] + offsets[None, :] - dt)
    t12 = ingress_frac * t14
    half = 0.5 * t14
    dip = np.clip((half - tt) / max(t12, 1e-6), 0, 1) * depth
    return 1 - dip.mean(axis=1)


def fit_shape(signal):
    """Fit a trapezoid to the phase-folded transit. Returns (flat_fraction, params)."""
    t = values(signal.flat.time)
    y = values(signal.flat.flux)
    P, t0, dur = signal.period, signal.t0, signal.duration
    phase = (t - t0 + 0.5 * P) % P - 0.5 * P
    win = np.abs(phase) < 2.0 * dur
    x, yy = phase[win], y[win]
    exposure = float(np.nanmedian(np.diff(t)))
    p0 = [max(signal.depth, 1e-5), dur, 0.15, 0.0]
    bounds = ([0, 0.3 * dur, 0.0, -0.3 * dur], [5 * max(signal.depth, 1e-4), 3 * dur, 0.5, 0.3 * dur])
    try:
        popt, _ = curve_fit(lambda tt, d, a, b, c: trapezoid(tt, d, a, b, c, exposure),
                            x, yy, p0=p0, bounds=bounds, maxfev=5000)
    except Exception:
        return np.nan, None
    depth, t14, ingress_frac, dt = popt
    return float(1 - 2 * ingress_frac), {"depth": depth, "t14": t14, "ingress_frac": ingress_frac,
                                         "dt": dt, "exposure": exposure}


def variability_ratio(raw_lc, flat):
    """How much the star itself varies compared with the white noise. Large values
    (spotted/young stars, pulsators, ellipsoidal binaries) mean detrending is hard,
    so depths and shapes are less trustworthy."""
    cadence = float(np.nanmedian(np.diff(values(flat.time))))
    raw = raw_lc.bin(time_bin_size=cadence) if cadence > 1.5 * np.nanmedian(np.diff(values(raw_lc.time))) else raw_lc
    return float(robust_std(values(raw.flux)) / robust_std(values(flat.flux)))


def vet(signal, star=None, raw_lc=None):
    """Return a dict of vetting metrics plus a list of human-readable flags."""
    star = star or {}
    stats = signal.bls.compute_stats(signal.period, signal.duration, signal.t0)
    flags = []

    (d_odd, e_odd), (d_even, e_even) = stats["depth_odd"], stats["depth_even"]
    odd_even_sigma = abs(d_odd - d_even) / np.hypot(e_odd, e_even)
    if odd_even_sigma > ODD_EVEN_SIGMA:
        flags.append("odd_even_mismatch")

    d_sec, e_sec = stats["depth_phased"]   # depth at phase 0.5 (secondary eclipse)
    secondary_sigma = d_sec / e_sec if e_sec > 0 else np.nan
    if secondary_sigma > SECONDARY_SIGMA:
        flags.append("secondary_eclipse")

    # Positive delta log-likelihood: a sine wave explains the data better than a box.
    if stats["harmonic_delta_log_likelihood"] > 0:
        flags.append("sinusoidal_variability")

    noise = robust_std(values(signal.flat.flux))
    if noise > MAX_NOISE:
        flags.append("very_noisy")

    if duration_too_long(signal.duration, signal.period, star.get("rad"), star.get("mass")):
        flags.append("duration_too_long")

    if signal.sde < MIN_SDE:
        flags.append("low_sde")

    if signal.n_transits < 3:
        flags.append("fewer_than_3_transits")

    # Transits that fall at the edge of a data gap are only partly observed; edges of
    # sectors and momentum dumps are where systematics live, so be suspicious.
    t = values(signal.flat.time)
    cadence = float(np.nanmedian(np.diff(t)))
    counts = np.asarray(stats["per_transit_count"])
    counts = counts[counts > 0]
    coverage = counts / max(signal.duration / cadence, 1)
    if len(coverage) and np.mean(coverage < 0.5) >= 1 / 3:
        flags.append("partial_transits")

    flat_fraction, shape_fit = fit_shape(signal)
    if signal.snr < SHAPE_MIN_SNR or not np.isfinite(flat_fraction):
        shape = "low_snr"
    elif flat_fraction < V_SHAPE_FLAT_FRACTION:
        shape = "V"
        flags.append("v_shaped")
    elif flat_fraction > U_SHAPE_FLAT_FRACTION:
        shape = "U"
    else:
        shape = "ambiguous"

    rp_earth = None
    rstar = star.get("rad")
    if rstar:
        depth = shape_fit["depth"] if shape_fit else signal.depth
        rp_earth = float(np.sqrt(max(depth, 0)) * rstar * R_SUN_IN_R_EARTH)
        if rp_earth > 2 * R_JUP_IN_R_EARTH:
            flags.append("too_large_for_planet")
    if (star.get("contratio") or 0) > 0.2:
        flags.append("contaminated_aperture")

    var_ratio = variability_ratio(raw_lc, signal.flat) if raw_lc is not None else np.nan
    if var_ratio > VARIABILITY_RATIO:
        flags.append("strongly_variable_star")

    return {
        "variability_ratio": var_ratio,
        "noise_ppm": float(noise * 1e6),
        "odd_even_sigma": float(odd_even_sigma),
        "secondary_sigma": float(secondary_sigma),
        "flat_fraction": flat_fraction,
        "shape": shape,
        "rp_earth": rp_earth,
        "flags": flags,
        "shape_fit": shape_fit,
        "stats": stats,
    }


def sector_consistency(raw_lc, period, t0, duration, gap_days=5.0, window_days=1.0):
    """Measure the transit depth separately in each observing segment (sector).

    A real transit must appear in every sector, at a consistent depth. A noise
    pattern that only lines up when all sectors are combined usually fails this.
    Returns one dict per segment plus a summary: chi-square p-value of the depths
    agreeing with their weighted mean, and how many segments show a >2 sigma dip.
    """
    from scipy.stats import chi2

    from .clean import clean
    from .search import in_transit

    t = values(raw_lc.time)
    breaks = np.where(np.diff(t) > gap_days)[0] + 1
    segments = np.split(np.arange(len(t)), breaks)
    rows = []
    for idx in segments:
        seg = raw_lc[idx]
        ts = values(seg.time)
        if np.ptp(ts) < 2:
            continue
        flat = clean(seg, window_days=window_days, mask=in_transit(ts, period, t0, duration))
        tf, f = values(flat.time), values(flat.flux)
        it = in_transit(tf, period, t0, duration, factor=0.8)
        oot = ~in_transit(tf, period, t0, duration, factor=2.0)
        if it.sum() < 3:
            continue
        depth = 1 - np.nanmean(f[it]) / np.nanmedian(f[oot])
        err = robust_std(f[oot]) / np.sqrt(it.sum())
        rows.append({"start": float(ts.min()), "end": float(ts.max()), "n_in": int(it.sum()),
                     "depth": float(depth), "err": float(err), "sigma": float(depth / err)})
    if len(rows) < 2:
        return rows, {"n_segments": len(rows), "p_consistent": np.nan, "n_detected": sum(r["sigma"] > 2 for r in rows)}
    d = np.array([r["depth"] for r in rows])
    e = np.array([r["err"] for r in rows])
    w = 1 / e ** 2
    mean = np.sum(w * d) / np.sum(w)
    chi = np.sum(((d - mean) / e) ** 2)
    return rows, {"n_segments": len(rows), "weighted_depth": float(mean),
                  "p_consistent": float(chi2.sf(chi, len(rows) - 1)),
                  "n_detected": int(sum(r["sigma"] > 2 for r in rows)),
                  "n_negative": int(sum(r["depth"] < 0 for r in rows))}
