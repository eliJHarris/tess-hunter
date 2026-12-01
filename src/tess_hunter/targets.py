"""Build a target list of likely-underexplored stars.

Why M dwarfs? They are small (0.1-0.6 R_sun), so a given planet blocks a larger
fraction of the star: an Earth-size planet gives ~80 ppm on the Sun but ~1000 ppm
on a 0.25 R_sun M dwarf. Their habitable zones are also close in (days-to-weeks
periods), so TESS's ~27-day sectors can catch several transits. But they are faint
in visible light, so many were observed only in Full-Frame Images (10/30-min or
200-s cadence) rather than 2-min, and the official searches use conservative
detection thresholds.

Why few sectors? Each extra sector adds transits; with only 1-3 sectors, a small
planet can sit just below the official ~7 sigma threshold in any single search.
Those stars have had the least scrutiny.

Selection:
  1. TIC query: cool dwarfs (Teff 2800-3900 K, R 0.1-0.65 R_sun) within 60 pc and
     Tmag 10.5-13.5 (bright enough for useful precision; QLP searches to 13.5).
  2. Drop stars that already host a TOI or a confirmed planet.
  3. Drop crowded stars (TIC contamination ratio > 0.2: neighbours add >20% flux).
  4. Count TESS sectors with light curves (SPOC / TESS-SPOC / QLP) in bulk via MAST
     and keep stars with 1..max_sectors.
  5. Prefer FFI-only stars (no SPOC 2-min data): 2-min targets were hand-picked by
     the TESS team and get the most sensitive official search. Within each group,
     rank by expected SNR of a 2 R_earth planet; keep the top n.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import crossmatch
from .download import AUTHOR_PREFERENCE
from .paths import CATALOG_CACHE, TARGETS

R_SUN_IN_R_EARTH = 109.1


def query_cool_dwarfs(tmag=(10.5, 13.5), dmax=60, refresh=False):
    """Cool dwarfs from the TIC. Big (faint) queries are split into declination
    bands so no single MAST request is too large."""
    name = "tic_cool_dwarfs.csv" if (tuple(tmag), dmax) == ((10.5, 13.5), 60) else \
        f"tic_cool_dwarfs_T{tmag[0]}-{tmag[1]}_d{dmax}.csv"
    cache = CATALOG_CACHE / name
    if cache.exists() and not refresh:
        return pd.read_csv(cache)
    from astroquery.mast import Catalogs

    bands = [(-90, 90)] if tmag[1] <= 13.5 else [(d, d + 30) for d in range(-90, 90, 30)]
    parts = []
    for lo, hi in bands:
        print(f"Querying the TIC for cool dwarfs, Tmag {tmag[0]}-{tmag[1]}, d < {dmax} pc, dec {lo}..{hi}", flush=True)
        t = Catalogs.query_criteria(catalog="Tic", Teff=[2800, 3900], rad=[0.1, 0.65], Tmag=list(tmag),
                                    d=[0, dmax], dec=[lo, hi], objType="STAR", lumclass="DWARF")
        parts.append(t["ID", "ra", "dec", "Tmag", "Teff", "rad", "mass", "d", "contratio"].to_pandas())
    df = pd.concat(parts, ignore_index=True).rename(columns={"ID": "tic_id"})
    df["tic_id"] = df["tic_id"].astype("int64")
    df = df.drop_duplicates("tic_id")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def sector_coverage(tic_ids, chunk=400):
    """{tic_id: (n_sectors, 'sector list', 'authors')} for light curves from our authors."""
    from astroquery.mast import Observations

    cache = CATALOG_CACHE / "sector_coverage.csv"
    have = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["tic_id", "sector", "author"])
    todo = sorted(set(map(int, tic_ids)) - set(have["tic_id"].astype("int64")))
    rows = []
    for i in range(0, len(todo), chunk):
        ids = todo[i:i + chunk]
        print(f"  MAST coverage {i + len(ids)}/{len(todo)}", flush=True)
        obs = Observations.query_criteria(target_name=[str(x) for x in ids], obs_collection=["TESS", "HLSP"],
                                          dataproduct_type="timeseries", provenance_name=list(AUTHOR_PREFERENCE))
        rows += [(int(o["target_name"]), int(o["sequence_number"]), str(o["provenance_name"])) for o in obs]
        # Stars with zero light curves get a placeholder row so we don't re-query them.
        seen = {int(o["target_name"]) for o in obs}
        rows += [(x, -1, "") for x in ids if x not in seen]
    if rows:
        have = pd.concat([have, pd.DataFrame(rows, columns=["tic_id", "sector", "author"])], ignore_index=True)
        have.to_csv(cache, index=False)
    have = have[have["sector"] >= 0]
    g = have.groupby("tic_id")
    return pd.DataFrame({
        "n_sectors": g["sector"].nunique(),
        "sectors": g["sector"].apply(lambda s: " ".join(map(str, sorted(set(s))))),
        "authors": g["author"].apply(lambda s: " ".join(sorted(set(s)))),
    })


def build_target_list(n=200, max_sectors=3, max_contratio=0.2, prefer_ffi_only=True,
                      out=TARGETS / "first_200.csv", tmag=(10.5, 13.5), dmax=60, min_sectors=1,
                      recent_sector=None, exclude=()):
    """recent_sector: rank stars observed in this sector or later first (newest
    data has had the least searching). exclude: earlier target-list CSVs whose
    stars should not be searched again."""
    stars = query_cool_dwarfs(tmag=tmag, dmax=dmax)
    print(f"{len(stars)} cool dwarfs from TIC")

    stars = stars[~stars["tic_id"].isin(crossmatch.known_tic_ids())]
    print(f"{len(stars)} after removing TOI / CTOI / known-planet hosts")

    for path in exclude:
        stars = stars[~stars["tic_id"].isin(pd.read_csv(path)["tic_id"])]
    if exclude:
        print(f"{len(stars)} after removing stars in {', '.join(map(str, exclude))}")

    stars = stars[stars["contratio"].fillna(0) <= max_contratio]
    print(f"{len(stars)} after removing crowded stars (contratio > {max_contratio})")

    cov = sector_coverage(stars["tic_id"])
    stars = stars.join(cov, on="tic_id", how="inner")
    stars = stars[(stars["n_sectors"] >= min_sectors) & (stars["n_sectors"] <= max_sectors)]
    print(f"{len(stars)} with {min_sectors}-{max_sectors} sectors of TESS light curves")

    # Relative expected SNR for a 2 R_earth planet: depth / noise * sqrt(#transits).
    # Photon noise scales as 10^(0.2 * mag); transits scale with sectors observed.
    depth = (2.0 / (stars["rad"] * R_SUN_IN_R_EARTH)) ** 2
    noise = 10 ** (0.2 * (stars["Tmag"] - 10))
    stars["score"] = depth / noise * np.sqrt(stars["n_sectors"])
    stars["depth_2re_ppm"] = (depth * 1e6).round(0)
    stars["ffi_only"] = ~stars["authors"].str.split().apply(lambda a: "SPOC" in a)
    print(f"{stars['ffi_only'].sum()} of them have only Full-Frame-Image light curves")
    stars["last_sector"] = stars["sectors"].str.split().apply(lambda x: max(map(int, x)))
    order = ["ffi_only", "score"] if prefer_ffi_only else ["score"]
    if recent_sector:
        stars["recent"] = stars["last_sector"] >= recent_sector
        print(f"{stars['recent'].sum()} observed in sector {recent_sector} or later")
        order = ["recent"] + order
    picked = stars.sort_values(order, ascending=False).head(n)

    cols = ["tic_id", "ra", "dec", "Tmag", "Teff", "rad", "d", "contratio", "n_sectors", "sectors",
            "authors", "last_sector", "ffi_only", "depth_2re_ppm", "score"]
    picked = picked[cols].round({"ra": 5, "dec": 5, "Tmag": 2, "Teff": 0, "rad": 3, "d": 1,
                                 "contratio": 3, "score": 4})
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    picked.to_csv(out, index=False)
    return picked
