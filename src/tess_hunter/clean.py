"""Detrending ("flattening") a light curve.

Stars vary on hours-to-days timescales (spots rotating in and out of view, flares,
pulsations), and the spacecraft adds its own slow systematics. Transits last ~0.5-6 h.
We divide out a smooth trend that follows the slow variations but (ideally) not the
transits. Lesson from validating on WASP-126: unless known transits are masked, the
filter partly follows them and shrinks their depth, so always re-flatten with a mask.
"""
import numpy as np


def clean(lc, window_days=1.0, mask=None, bin_minutes=10, sigma_upper=4.0):
    """Flatten, clip upward outliers, and bin.

    mask: boolean array over lc.time, True = exclude from the trend fit (in-transit).
    Upward outliers (flares, cosmic rays) are removed; downward points are kept
    because transits are downward.
    """
    cadence = np.nanmedian(np.diff(lc.time.value))
    window = max(int(window_days / cadence) | 1, 5)  # savgol needs an odd length
    if mask is not None and np.mean(mask) > 0.5:
        mask = None  # masking most of the data leaves the trend fit nothing to fit
    try:
        flat = lc.flatten(window_length=window, mask=mask)
    except ValueError:
        if mask is None:
            raise
        flat = lc.flatten(window_length=window)  # a segment was entirely masked
    flat = flat.remove_outliers(sigma_upper=sigma_upper, sigma_lower=np.inf)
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
