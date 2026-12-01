"""Find, download and cache TESS light curves.

TESS light curves come from several pipelines ("authors"):
  SPOC       2-min cadence, only for ~20k pre-selected stars per sector; best quality.
  TESS-SPOC  10/30-min (200 s since 2022) cadence from Full-Frame Images, many more stars.
  QLP        MIT Quick-Look Pipeline, FFIs, stars down to Tmag ~13.5.
We use ONE author per star (the first available in AUTHOR_PREFERENCE) so we never
stitch together data with different systematics.
"""
import json
import re
import time

import lightkurve as lk
import numpy as np

from .paths import CATALOG_CACHE, LC_CACHE

AUTHOR_PREFERENCE = ("SPOC", "TESS-SPOC", "QLP")

# MAST occasionally accepts a request and never answers. astroquery's default timeout
# is 10 minutes, which can stall a batch for half an hour across retries.
from astroquery.mast import Observations as _Obs, conf as _mast_conf  # noqa: E402

MAST_TIMEOUT_S = 120
_mast_conf.timeout = MAST_TIMEOUT_S
_Obs._portal_api_connection.TIMEOUT = MAST_TIMEOUT_S  # read once at import, so set it directly


def normalize_target(target):
    """'TIC 123', 'tic123', 123 -> 'TIC 123'. Anything else (e.g. 'WASP-126') passes through."""
    s = str(target).strip()
    m = re.fullmatch(r"(?i)(?:tic)?\s*(\d+)(?:\.0)?", s)
    return f"TIC {int(m.group(1))}" if m else s


def tic_number(target):
    m = re.fullmatch(r"TIC (\d+)", normalize_target(target))
    return int(m.group(1)) if m else None


def _manifest_path(target):
    return LC_CACHE / "manifests" / (re.sub(r"[^\w.-]+", "_", target) + ".json")


def _search_with_retry(target, tries=3):
    for attempt in range(tries):
        try:
            return lk.search_lightcurve(target, mission="TESS")
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def download(target, max_sectors=None, authors=AUTHOR_PREFERENCE):
    """Return (stitched LightCurve, info dict). Downloads are cached under data/lightcurves.

    A manifest file records which FITS files belong to a target, so a second call
    reads from disk without contacting MAST at all.
    """
    target = normalize_target(target)
    manifest = _manifest_path(target)
    files, author = None, None
    if manifest.exists():
        m = json.loads(manifest.read_text())
        if m.get("uris") and m.get("max_sectors") == max_sectors:
            # Planned by plan_downloads(): fetch missing files straight from MAST.
            ok = [f for f, u in zip(m["files"], m["uris"])
                  if (LC_CACHE / f).exists() or _fetch(u, LC_CACHE / f)]
            if ok:
                files, author = [LC_CACHE / f for f in ok], m["author"]
            else:
                manifest.unlink()  # URIs didn't resolve: fall back to a normal search
        elif all((LC_CACHE / f).exists() for f in m["files"]) and m.get("max_sectors") == max_sectors:
            files, author = [LC_CACHE / f for f in m["files"]], m["author"]

    if files is None:
        sr = _search_with_retry(target)
        if len(sr) == 0:
            raise ValueError(f"no TESS light curves found for {target}")
        for author in authors:
            sub = sr[sr.author == author]
            if author == "SPOC":
                sub = sub[sub.exptime.value == 120]  # skip 20-s duplicates of the same sectors
            if len(sub):
                break
        else:
            raise ValueError(f"no light curves from {authors} for {target} (have: {sorted(set(sr.author))})")
        # One product per sector.
        _, first = np.unique(sub.table["sequence_number"], return_index=True)
        sub = sub[np.sort(first)]
        if max_sectors:
            sub = sub[:max_sectors]
        lcc = sub.download_all(download_dir=str(LC_CACHE))
        if lcc is None or len(lcc) == 0:
            raise ValueError(f"download failed for {target}")
        files = [lc.meta["FILENAME"] for lc in lcc]
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({
            "author": author, "max_sectors": max_sectors,
            "files": [str(lk_path_relative(f)) for f in files],
        }, indent=1))
    # Read every file the same way (fresh download or cache), with the right flux column.
    paths = [str(f) if str(f).startswith("/") else str(LC_CACHE / f) for f in files]
    lcs = [_quality_filter(lk.read(p, **_read_kwargs(author, p)), author) for p in paths]
    # stitch() normalises each sector to median 1 before joining them.
    lc = lk.LightCurveCollection(lcs).stitch().remove_nans()
    # Nothing we are looking for changes the flux by >50%; such points are
    # scattered light or bad cadences.
    lc = lc[np.abs(lc.flux.value - 1) < 0.5]
    # Some products overlap in time (e.g. TESS-SPOC's short "s1751" light curves);
    # keep only the first copy of any cadence so no data point counts twice.
    t = np.asarray(lc.time.value, float)
    order = np.argsort(t, kind="stable")
    lc = lc[order]
    keep = np.concatenate([[True], np.diff(t[order]) > 1e-5])  # ~1 s
    lc = lc[keep]
    if len(lc) < 100:
        raise ValueError(f"too few good cadences for {target} ({len(lc)})")
    sectors = sorted({int(x.meta.get("SECTOR", -1)) for x in lcs})
    info = {
        "target": target,
        "tic_id": int(lcs[0].meta.get("TICID") or 0) or tic_number(target),
        "author": author,
        "sectors": sectors,
        "n_sectors": len(sectors),
    }
    return lc, info


def _read_kwargs(author, path):
    """QLP's default column in lightkurve is raw SAP flux (scattered light and all).
    QLP's own detrended flux is KSPSAP_FLUX in older files and DET_FLUX in newer ones."""
    if author != "QLP":
        return {}
    from astropy.io import fits

    with fits.open(path) as hdul:
        names = {n.lower() for n in hdul[1].columns.names}
    for col in ("kspsap_flux", "det_flux"):
        if col in names:
            return {"flux_column": col, "flux_err_column": col + "_err"}
    return {}


def _quality_filter(lc, author):
    """QLP uses its own quality bits (e.g. 2^30 = bad, plus scattered-light flags)
    that lightkurve's default mask ignores, and its default flux is raw SAP flux.
    Keep only cadences with quality == 0 for QLP."""
    if author == "QLP":
        lc = lc[np.asarray(lc.quality) == 0]
    return lc


def lk_path_relative(path):
    from pathlib import Path

    return Path(path).resolve().relative_to(LC_CACHE.resolve())


STAR_KEYS = ("ra", "dec", "Tmag", "Teff", "rad", "mass", "d", "contratio")


def seed_star_info(df):
    """Pre-fill the TIC cache from a table that already has TIC columns (e.g. a target
    list built by targets.py), saving one slow MAST query per star."""
    if not {"tic_id", "rad", "ra", "dec"} <= set(df.columns):
        return
    out = CATALOG_CACHE / "tic"
    out.mkdir(parents=True, exist_ok=True)
    for _, r in df.iterrows():
        path = out / f"{int(r['tic_id'])}.json"
        if not path.exists():
            info = {k: (None if k not in r or not np.isfinite(r[k]) else float(r[k])) for k in STAR_KEYS}
            path.write_text(json.dumps(info))


def star_info(tic_id):
    """Stellar parameters from the TESS Input Catalog (cached). Needed to turn a
    transit depth into a planet radius: depth ~ (R_planet / R_star)^2."""
    cache = CATALOG_CACHE / "tic" / f"{tic_id}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from astroquery.mast import Catalogs

    t = Catalogs.query_criteria(catalog="Tic", ID=int(tic_id))
    info = {}
    if len(t):
        r = t[0]
        for key in STAR_KEYS:
            v = r[key]
            info[key] = None if np.ma.is_masked(v) or not np.isfinite(float(v)) else float(v)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(info))
    return info


# --- Fast path for batches -------------------------------------------------------
# Per-star lightkurve searches cost several slow MAST portal requests each. For a
# batch we instead (1) ask MAST once per few hundred stars which sectors exist,
# (2) build each file's MAST URI from the HLSP naming convention, and (3) record
# them in the star's manifest. download() then fetches missing files directly.

MAST_DOWNLOAD = "https://mast.stsci.edu/api/v0.1/Download/file"


def _tic16(tic):
    return f"{int(tic):016d}"


def hlsp_uri(author, tic, sector):
    t = _tic16(tic)
    parts = "/".join(t[i:i + 4] for i in range(0, 16, 4))
    if author == "TESS-SPOC":
        name = f"hlsp_tess-spoc_tess_phot_{t}-s{sector:04d}_tess_v1_lc.fits"
        return f"mast:HLSP/tess-spoc/s{sector:04d}/target/{parts}/{name}"
    if author == "QLP":
        name = f"hlsp_qlp_tess_ffi_s{sector:04d}-{t}_tess_v01_llc.fits"
        return f"mast:HLSP/qlp/s{sector:04d}/{parts}/{name}"
    raise ValueError(author)


def plan_downloads(targets, chunk=400, authors=AUTHOR_PREFERENCE):
    """Write manifests (with download URIs) for every TIC target lacking one.
    Returns the number of manifests written."""
    from astroquery.mast import Observations

    todo = []
    for target in map(normalize_target, targets):
        tic = tic_number(target)
        if tic and not _manifest_path(target).exists():
            todo.append(tic)
    written = 0
    for i in range(0, len(todo), chunk):
        ids = todo[i:i + chunk]
        obs = Observations.query_criteria(target_name=[str(x) for x in ids], obs_collection=["TESS", "HLSP"],
                                          dataproduct_type="timeseries", provenance_name=list(authors))
        by_star = {}
        for o in obs:
            by_star.setdefault(int(o["target_name"]), []).append(o)
        spoc_obs = []
        for tic, rows in by_star.items():
            for author in authors:
                sel = [o for o in rows if o["provenance_name"] == author
                       and (author != "SPOC" or float(o["t_exptime"]) == 120)]
                if sel:
                    break
            sectors = sorted({int(o["sequence_number"]) for o in sel})
            if author == "SPOC":
                spoc_obs += sel  # file names include a timestamp: need the product list
                continue
            uris = [hlsp_uri(author, tic, s) for s in sectors]
            _write_manifest(f"TIC {tic}", author, uris)
            written += 1
        if spoc_obs:
            from astropy.table import vstack

            prods = Observations.get_product_list(vstack([o.table[o.index:o.index + 1] for o in spoc_obs]))
            prods = prods[[str(f).endswith("_lc.fits") for f in prods["productFilename"]]]
            per = {}
            for p in prods:
                tic = int(str(p["productFilename"]).split("-")[2])
                per.setdefault(tic, []).append(str(p["dataURI"]))
            for tic, uris in per.items():
                _write_manifest(f"TIC {tic}", "SPOC", sorted(set(uris)))
                written += 1
    return written


def _write_manifest(target, author, uris):
    files = [f"direct/{u.rsplit('/', 1)[-1]}" for u in uris]
    path = _manifest_path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"author": author, "max_sectors": None, "files": files, "uris": uris}, indent=1))


def _fetch(uri, dest, tries=3):
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(tries):
        try:
            r = requests.get(MAST_DOWNLOAD, params={"uri": uri}, timeout=MAST_TIMEOUT_S)
            if r.status_code == 404:
                return False
            r.raise_for_status()
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.rename(dest)
            return True
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))
