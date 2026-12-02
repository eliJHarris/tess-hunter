"""Detrending ("flattening") a light curve.

Stars vary on hours-to-days timescales (spots rotating in and out of view, flares,
pulsations), and the spacecraft adds its own slow systematics. Transits last ~0.5-6 h.
We divide out a smooth trend that follows the slow variations but (ideally) not the
transits. Lesson from validating on WASP-126: unless known transits are masked, the
filter partly follows them and shrinks their depth, so always re-flatten with a mask.
"""
import numpy as np


def clean(lc, window_days=1.0, mask=None, bin_minutes=10, sigma_upper=4.0, gap_days=0.5):
    """Flatten, clip upward outliers, and bin.

    mask: boolean array over lc.time, True = exclude from the trend fit (in-transit).
    Upward outliers (flares, cosmic rays) are removed; downward points are kept
    because transits are downward.

    Each continuous chunk of data (split at gaps > gap_days) is flattened on its
    own, with a window computed from ITS cadence. Stitched TESS data mixes 30-min,
    10-min and 200-s sectors; one window in cadences for all of them is ~1 day in
    one sector and ~9 days in another, and lightkurve then "fits" short chunks
    exactly, erasing them (flux == 1).
    """
    import lightkurve as lk

    t = values(lc.time)
    mask = np.zeros(len(t), bool) if mask is None else np.asarray(mask, bool)
    breaks = np.where(np.diff(t) > gap_days)[0] + 1
    pieces = []
    for idx in np.split(np.arange(len(t)), breaks):
        if len(idx) < 10:
            continue
        seg = lc[idx]
        cadence = np.nanmedian(np.diff(t[idx]))
        window = max(int(window_days / cadence) | 1, 5)  # savgol needs an odd length
        longest_odd = len(idx) - 1 if (len(idx) - 1) % 2 else len(idx) - 2
        window = min(window, longest_odd)  # window must be shorter than the chunk
        m = mask[idx]
        if m.mean() > 0.5:
            m = None  # masking most of the data leaves the trend fit nothing to fit
        try:
            pieces.append(seg.flatten(window_length=window, mask=m))
        except ValueError:
            pieces.append(seg.flatten(window_length=window))  # a chunk was entirely masked
    flat = lk.LightCurveCollection(pieces).stitch(corrector_func=lambda x: x)
    flat = flat.remove_outliers(sigma_upper=sigma_upper, sigma_lower=np.inf)
    cadence = np.nanmedian(np.diff(values(flat.time)))
    if bin_minutes and cadence < 0.9 * bin_minutes / 1440:
        flat = flat.bin(time_bin_size=bin_minutes / 1440)
    return flat.remove_nans()


def robust_std(x):
    """Standard deviation estimated from the median absolute deviation (ignores outliers/transits)."""
    x = np.asarray(x, float)
    return 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x)))


def values(column):
    """Plain float ndarray from a LightCurve column (Time, Quantity or Masked), NaN where masked."""
    v = getattr(column, "value", column)
    if hasattr(v, "filled"):
        v = v.filled(np.nan)
    return np.asarray(v, dtype=float)
