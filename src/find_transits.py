"""Starter: download a TESS light curve, flatten it, run BLS, save plots.

Usage:
    python src/find_transits.py "WASP-126" --max-sectors 3
"""
import argparse
from pathlib import Path

import lightkurve as lk
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.timeseries import BoxLeastSquares

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--max-sectors", type=int, default=3)
    args = ap.parse_args()

    # 1. Download: SPOC 2-minute cadence light curves (PDCSAP flux).
    search = lk.search_lightcurve(args.target, mission="TESS", author="SPOC", exptime=120)
    print(search)
    lcs = search[: args.max_sectors].download_all(download_dir=str(ROOT / "data"))
    lc = lcs.stitch().remove_nans()

    # 2. Flatten: remove stellar variability with a ~1 day sliding filter,
    #    then clip upward outliers only (transits are downward).
    cadence = np.nanmedian(np.diff(lc.time.value))
    window = int(1.0 / cadence) | 1
    flat = lc.flatten(window_length=window).remove_outliers(sigma_upper=4, sigma_lower=np.inf)
    flat = flat.bin(time_bin_size=10 / 1440)  # 10-min bins: faster BLS, no loss for >1 h transits
    flat = flat.remove_nans()

    # 3. BLS search.
    t, y = flat.time.value, flat.flux.value
    bls = BoxLeastSquares(t, y)
    durations = np.array([0.04, 0.06, 0.08, 0.12, 0.16, 0.2])
    periods = bls.autoperiod(durations, minimum_period=0.5, maximum_period=15, frequency_factor=1.0)
    res = bls.power(periods, durations)
    i = np.argmax(res.power)
    P, t0, dur, depth = res.period[i], res.transit_time[i], res.duration[i], res.depth[i]
    print(f"Best period {P:.5f} d, t0 {t0:.4f}, duration {dur*24:.2f} h, depth {depth*1e6:.0f} ppm")

    # 4. Plots.
    out = ROOT / "results" / args.target.replace(" ", "_")
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(3, 1, figsize=(10, 10))
    flat.plot(ax=ax[0], marker=".", lw=0, ms=2)
    ax[1].plot(res.period, res.power, lw=0.5)
    ax[1].set_xlabel("Period [d]")
    folded = flat.fold(period=P, epoch_time=t0)
    folded.scatter(ax=ax[2], s=2)
    ax[2].set_xlim(-3 * dur, 3 * dur)
    fig.tight_layout()
    fig.savefig(out / "diagnostics.png", dpi=120)
    print("Saved", out / "diagnostics.png")


if __name__ == "__main__":
    main()
