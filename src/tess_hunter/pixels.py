"""Pixel-level vetting: is the transit really on the target star?

A TESS pixel is 21" wide, so the photometric aperture usually contains light from
several stars. A faint eclipsing binary one pixel away, diluted by the target's
light, can mimic a small planet ("nearby eclipsing binary", NEB). The light curve
alone can't tell; the pixels can, because they show WHERE light disappears.

Tests, per sector, using TESScut cutouts of the Full-Frame Images:

1. Own photometry: the dip must appear in an aperture we build ourselves.
2. Centroid shift: compare the flux-weighted image centre (within 3 px of the
   target) in transit vs just outside. If a source at position x_s dims by a fraction d of the total flux,
   the centroid moves by  dc ~ d * (c_out - x_s),  so  x_s = c_out - dc / d.
   This "transit source location" should coincide with the target.
3. Difference image: mean(out of transit) - mean(in transit). Light only goes
   missing where the eclipsing source is, so it should peak on the target.
4. Which neighbours could even do it? Diluted by the target, a neighbour fainter
   by more than dm_max = -2.5 log10(d / (1 - d)) could not produce depth d even
   if it vanished completely.

Everything is measured transit-by-transit against a local baseline, so slow
drifts (pointing, scattered light) cancel. Errors come from the scatter between
transits, which is honest about systematics.
"""
import json
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u

from .paths import CATALOG_CACHE, LC_CACHE

PIXEL_ARCSEC = 21.0
CENTROID_RADIUS_PX = 3.0
# Transit-to-transit scatter misses systematics shared by every transit (pointing
# drift, pixel response). Calibrated on WASP-126 b, a confirmed on-target planet,
# which showed up to 3.7" (0.18 px) apparent offsets in TESScut sectors 1-2.
SYSTEMATIC_FLOOR_PX = 0.2
# With ~121 pixels in a cutout, the noisiest one reaches ~3 sigma by chance, so a
# difference-image peak below this says nothing about where the source is.
DIFF_PEAK_MIN_SNR = 5.0
TESS_EPOCH_ZERO_JD = 2457000.0


def get_cutouts(target, sectors=None, size=11):
    """TESScut FFI cutouts, cached as FITS under data/lightcurves/tesscut."""
    import lightkurve as lk

    out_dir = LC_CACHE / "tesscut"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = str(target).replace(" ", "_")
    tpfs = []
    sr = None
    for sector in sectors or [None]:
        path = out_dir / f"{name}_s{sector}_{size}px.fits"
        if sector is not None and path.exists():
            tpfs.append(lk.read(str(path)))
            continue
        sr = sr or lk.search_tesscut(target)
        sub = sr if sector is None else sr[[int(m.split()[-1]) == sector for m in sr.mission]]
        for i in range(len(sub)):
            tpf = sub[i].download(cutout_size=size, download_dir=str(out_dir))
            sec = int(tpf.sector)
            tpf.to_fits(str(out_dir / f"{name}_s{sec}_{size}px.fits"), overwrite=True)
            tpfs.append(tpf)
    return tpfs


def neighbours(ra, dec, radius_arcsec=150):
    """TIC stars around the target (cached). Columns: tic_id, ra, dec, Tmag, pmRA, pmDEC."""
    import pandas as pd

    cache = CATALOG_CACHE / "neighbours" / f"{ra:.5f}_{dec:.5f}_{radius_arcsec}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    from astroquery.mast import Catalogs

    t = Catalogs.query_region(SkyCoord(ra, dec, unit="deg"), radius=radius_arcsec * u.arcsec, catalog="TIC")
    df = t["ID", "ra", "dec", "Tmag", "pmRA", "pmDEC"].to_pandas().rename(columns={"ID": "tic_id"})
    df["tic_id"] = df["tic_id"].astype("int64")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def _pixel_positions(tpf, df):
    """Catalogue positions -> cutout pixel coords, moved by proper motion to the sector's
    epoch (nearby M dwarfs can move several arcsec between TIC's epoch 2000 and now)."""
    mid_jd = float(np.nanmedian(tpf.time.value)) + TESS_EPOCH_ZERO_JD
    years = (mid_jd - 2451545.0) / 365.25
    pmra = np.nan_to_num(df["pmRA"].to_numpy(float))
    pmdec = np.nan_to_num(df["pmDEC"].to_numpy(float))
    dec = df["dec"].to_numpy(float) + pmdec * years / 3.6e6
    ra = df["ra"].to_numpy(float) + pmra * years / 3.6e6 / np.cos(np.radians(dec))
    col, row = tpf.wcs.world_to_pixel(SkyCoord(ra, dec, unit="deg"))
    return np.asarray(col), np.asarray(row)


def _background_subtract(flux, n_dim=40):
    """Per-cadence background = median of the faintest n_dim pixels (FFIs aren't
    background-subtracted, and scattered light changes through each orbit)."""
    flat = flux.reshape(len(flux), -1)
    bkg = np.nanmedian(np.sort(flat, axis=1)[:, :n_dim], axis=1)
    return flux - bkg[:, None, None]


def analyse_sector(tpf, period, t0, duration, target_xy, depth_hint=None):
    """Run the per-transit centroid / difference-image analysis on one cutout."""
    good = np.asarray(tpf.quality) == 0
    t = np.asarray(tpf.time.value, float)[good]
    flux = _background_subtract(np.asarray(tpf.flux.value, float)[good])
    keep = np.isfinite(flux).all(axis=(1, 2))
    t, flux = t[keep], flux[keep]

    # Aperture: pixels within 1.5 px of the target's position whose median flux is
    # well above the background. (A fixed small aperture on the target keeps the
    # test sensitive to light from neighbours.)
    med = np.nanmedian(flux, axis=0)
    rows, cols = np.indices(med.shape)
    tx, ty = target_xy
    near = np.hypot(cols - tx, rows - ty) <= 1.5
    noise = 1.4826 * np.nanmedian(np.abs(med - np.nanmedian(med)))
    aperture = near & (med > 3 * noise)
    if aperture.sum() < 2:
        aperture = near

    phot = flux[:, aperture].sum(axis=1)
    # Centroids use a wider window than the aperture: the source-location formula
    # x_s = c_out - dc/d only holds if the dimming star's whole image is inside the
    # window (a small aperture clips a neighbour's light and biases x_s toward the
    # target). d must then be the depth in that same window.
    window = np.hypot(cols - tx, rows - ty) <= CENTROID_RADIUS_PX
    w = np.clip(flux, 0, None) * window
    tot = w.sum(axis=(1, 2))
    cx = (w * cols).sum(axis=(1, 2)) / tot
    cy = (w * rows).sum(axis=(1, 2)) / tot

    epochs = np.round((t - t0) / period)
    dt = t - (t0 + epochs * period)
    in_tr = np.abs(dt) < 0.4 * duration
    out_tr = (np.abs(dt) > 0.75 * duration) & (np.abs(dt) < 2.5 * duration)

    per = []
    diff_images = []
    for e in np.unique(epochs[in_tr]):
        i_in = in_tr & (epochs == e)
        i_out = out_tr & (epochs == e)
        if i_in.sum() < 2 or i_out.sum() < 4:
            continue
        f_out = np.median(phot[i_out])
        per.append({
            "epoch": int(e),
            "depth": 1 - np.mean(phot[i_in]) / f_out,
            "wdepth": 1 - np.mean(tot[i_in]) / np.median(tot[i_out]),
            "dcx": np.mean(cx[i_in]) - np.median(cx[i_out]),
            "dcy": np.mean(cy[i_in]) - np.median(cy[i_out]),
            "cx_out": np.median(cx[i_out]), "cy_out": np.median(cy[i_out]),
        })
        diff_images.append((np.median(flux[i_out], axis=0) - np.mean(flux[i_in], axis=0)) / f_out)

    res = {"sector": int(tpf.sector), "n_transits": len(per), "aperture": aperture, "mean_image": med,
           "target_xy": (float(tx), float(ty))}
    if len(per) < 2:
        res["error"] = "fewer than 2 usable transits in this sector"
        return res

    def mean_err(key):
        v = np.array([p[key] for p in per])
        return float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v)))

    depth, depth_err = mean_err("depth")
    dcx, dcx_err = mean_err("dcx")
    dcy, dcy_err = mean_err("dcy")
    cx_out = float(np.mean([p["cx_out"] for p in per]))
    cy_out = float(np.mean([p["cy_out"] for p in per]))

    wdepth, _ = mean_err("wdepth")

    # Where is the source that dims? x_s = c_out - dc / d (see module docstring),
    # with d the depth in the centroid window.
    d = wdepth if wdepth > 0 else np.nan
    src_x, src_y = cx_out - dcx / d, cy_out - dcy / d
    src_err = np.hypot(np.hypot(dcx_err, dcy_err) / d, SYSTEMATIC_FLOOR_PX)
    offset_px = float(np.hypot(src_x - tx, src_y - ty))

    diff = np.mean(diff_images, axis=0)
    # Each pixel's noise in the same units. Bright pixels fluctuate more, so the
    # LARGEST difference tends to sit on the noisiest bright star; the most
    # SIGNIFICANT one is what points at the eclipsing source. Per-cadence noise
    # comes from point-to-point scatter (insensitive to slow trends).
    point_noise = 1.4826 * np.nanmedian(np.abs(np.diff(flux, axis=0)), axis=0) / np.sqrt(2)
    n_in = int(np.sum(in_tr & np.isin(epochs, [p["epoch"] for p in per])))
    f_ref = np.median(phot[out_tr])
    diff_snr = diff / (point_noise * np.sqrt(1 / max(n_in, 1) + 1 / max(out_tr.sum(), 1)) / f_ref)
    py, px = np.unravel_index(np.nanargmax(diff_snr), diff.shape)
    ity, itx = int(round(ty)), int(round(tx))
    target_snr = float(diff_snr[ity, itx]) if 0 <= ity < diff.shape[0] and 0 <= itx < diff.shape[1] else np.nan

    res.update({
        "depth": depth, "depth_err": depth_err, "depth_sigma": depth / depth_err if depth_err else np.nan,
        "dcx": dcx, "dcx_err": dcx_err, "dcy": dcy, "dcy_err": dcy_err,
        # Same systematic floor as the source position (a shift of floor * depth),
        # so two transits that happen to agree can't yield an absurd significance.
        "centroid_shift_sigma": float(np.hypot(dcx / np.hypot(dcx_err, SYSTEMATIC_FLOOR_PX * abs(wdepth)),
                                               dcy / np.hypot(dcy_err, SYSTEMATIC_FLOOR_PX * abs(wdepth)))
                                      / np.sqrt(2)),
        "few_transits": len(per) < 3,
        "source_xy": (float(src_x), float(src_y)), "source_err_px": float(src_err),
        "source_offset_px": offset_px, "source_offset_arcsec": offset_px * PIXEL_ARCSEC,
        "source_offset_sigma": offset_px / src_err if src_err else np.nan,
        "diff_image": diff, "diff_snr": diff_snr, "diff_peak_xy": (int(px), int(py)),
        "diff_peak_snr": float(diff_snr[py, px]), "diff_target_snr": target_snr,
        "diff_peak_offset_px": float(np.hypot(px - tx, py - ty)),
    })
    return res


def max_delta_mag(depth):
    """Faintest neighbour (magnitudes fainter than the target) that could cause `depth`
    even if it were totally eclipsed: d = F_n / (F_t + F_n)  =>  dm = -2.5 log10(d / (1 - d))."""
    return float(-2.5 * np.log10(depth / (1 - depth)))


def pixel_vet(tic_id, period, t0, duration, depth, sectors=None, size=11, out_dir=None):
    """Full pixel-level check for one candidate. Returns (per-sector results, suspects table)."""
    from .download import star_info
    from .plotting import pixel_sheet

    star = star_info(tic_id)
    nb = neighbours(star["ra"], star["dec"])
    dm_max = max_delta_mag(depth)
    tpfs = get_cutouts(f"TIC {tic_id}", sectors=sectors, size=size)

    results = []
    for tpf in tpfs:
        col, row = _pixel_positions(tpf, nb)
        nb_sector = nb.assign(col=col, row=row)
        tgt = nb_sector[nb_sector["tic_id"] == int(tic_id)].iloc[0]
        r = analyse_sector(tpf, period, t0, duration, (tgt["col"], tgt["row"]))
        if "source_xy" in r:
            sx, sy = r["source_xy"]
            nb_sector["dist_to_source_px"] = np.hypot(nb_sector["col"] - sx, nb_sector["row"] - sy)
        nb_sector["dist_to_target_px"] = np.hypot(nb_sector["col"] - tgt["col"], nb_sector["row"] - tgt["row"])
        nb_sector["could_cause_depth"] = nb_sector["Tmag"] <= tgt["Tmag"] + dm_max
        r["neighbours"] = nb_sector
        results.append(r)
        if out_dir:
            pixel_sheet(r, tic_id, tgt["Tmag"], dm_max, Path(out_dir) / f"TIC_{tic_id}_pixels_s{r['sector']}.png")

    suspects = None
    if results:
        nbs = results[0]["neighbours"]
        suspects = nbs[(nbs["tic_id"] != int(tic_id)) & nbs["could_cause_depth"]
                       & (nbs["dist_to_target_px"] < 3)].sort_values("dist_to_target_px")
    return results, suspects, dm_max


def summarise(results, dm_max):
    """Plain-English verdict per sector."""
    lines = [f"Neighbours fainter than dm = {dm_max:.1f} mag cannot produce this depth."]
    for r in results:
        if "error" in r:
            lines.append(f"Sector {r['sector']}: {r['error']}")
            continue
        lines.append(
            f"Sector {r['sector']}: {r['n_transits']} transits, own-aperture depth "
            f"{r['depth'] * 1e6:.0f} +/- {r['depth_err'] * 1e6:.0f} ppm ({r['depth_sigma']:.1f} sigma); "
            f"centroid shift {r['centroid_shift_sigma']:.1f} sigma; transit source "
            f"{r['source_offset_arcsec']:.1f}\" from target ({r['source_offset_sigma']:.1f} sigma); "
            + (f"most significant difference-image pixel {r['diff_peak_offset_px']:.1f} px from target "
               f"({r['diff_peak_snr']:.1f} sigma; target pixel {r['diff_target_snr']:.1f} sigma)."
               if r["diff_peak_snr"] >= DIFF_PEAK_MIN_SNR else
               f"no difference-image pixel stands out (max {r['diff_peak_snr']:.1f} sigma, noise level); "
               f"target pixel {r['diff_target_snr']:+.1f} sigma.")
            + (" (Only 2 transits: error bars unreliable.)" if r.get("few_transits") else ""))
    return "\n".join(lines)


def save_json(results, path):
    keep = ("sector", "n_transits", "depth", "depth_err", "centroid_shift_sigma", "source_offset_arcsec",
            "source_offset_sigma", "diff_peak_offset_px", "diff_peak_snr", "diff_target_snr", "error")
    Path(path).write_text(json.dumps([{k: r[k] for k in keep if k in r} for r in results], indent=1))
