"""Cross-match signals against known planets and TESS Objects of Interest (TOIs).

* ExoFOP TOI list: every signal the TESS team has flagged, with its follow-up
  disposition (PC = planet candidate, CP/KP = confirmed/known planet,
  FP = false positive, FA = false alarm, APC = ambiguous PC).
* ExoFOP CTOI list: Community TOIs, candidates reported by people outside the
  TESS team (professional searches and citizen scientists).
* NASA Exoplanet Archive "pscomppars": confirmed planets from all surveys.

Match statuses, in priority order:
  known                 same star, period matches (including aliases 2x, 1/2x, ...)
  known_nearby          a DIFFERENT star within NEARBY_ARCSEC has the same period,
                        so our signal is probably that star's light leaking into
                        our pixels (TESS pixels are 21" wide)
  new_in_known_system   the star already has a known planet/TOI, but at another
                        period: potentially an additional planet! (interesting)
  new                   nothing known at this period here
"""
import time

import numpy as np
import pandas as pd

from .paths import CATALOG_CACHE

TOI_URL = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
CTOI_URL = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"
PS_URL = ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
          "select+pl_name,hostname,tic_id,pl_orbper,ra,dec+from+pscomppars&format=csv")
ALIAS_RATIOS = (1, 2, 1 / 2, 3, 1 / 3, 3 / 2, 2 / 3)
PERIOD_TOL = 0.01          # 1% fractional
NEARBY_ARCSEC = 63.0       # 3 TESS pixels
MAX_AGE_DAYS = 7


def _cached_csv(name, url, max_age_days=MAX_AGE_DAYS):
    path = CATALOG_CACHE / name
    if not path.exists() or (time.time() - path.stat().st_mtime) > max_age_days * 86400:
        path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(url, comment="#", low_memory=False)
        df.to_csv(path, index=False)
    return pd.read_csv(path, low_memory=False)


def load_tois(**kw):
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    df = _cached_csv("exofop_toi.csv", TOI_URL, **kw)
    c = SkyCoord(df["RA"].values, df["Dec"].values, unit=(u.hourangle, u.deg))
    return pd.DataFrame({
        "tic_id": df["TIC ID"].astype("int64"),
        "name": "TOI-" + df["TOI"].astype(str),
        "period": pd.to_numeric(df["Period (days)"], errors="coerce"),
        "ra": c.ra.deg, "dec": c.dec.deg,
        "disposition": df["TFOPWG Disposition"].fillna(df["TESS Disposition"]).fillna(""),
        "source": "ExoFOP-TOI",
    })


def load_ctois(**kw):
    df = _cached_csv("exofop_ctoi.csv", CTOI_URL, **kw)
    return pd.DataFrame({
        "tic_id": df["TIC ID"].astype("int64"),
        "name": "CTOI-" + df["CTOI"].astype(str),
        "period": pd.to_numeric(df["Period (days)"], errors="coerce"),
        "ra": pd.to_numeric(df["RA"], errors="coerce"), "dec": pd.to_numeric(df["Dec"], errors="coerce"),
        "disposition": df["User Disposition"].fillna(""),
        "source": "ExoFOP-CTOI",
    })


def load_confirmed(**kw):
    df = _cached_csv("nasa_pscomppars.csv", PS_URL, **kw)
    tic = pd.to_numeric(df["tic_id"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    return pd.DataFrame({
        "tic_id": tic.astype("Int64"),
        "name": df["pl_name"],
        "period": pd.to_numeric(df["pl_orbper"], errors="coerce"),
        "ra": df["ra"], "dec": df["dec"],
        "disposition": "CONFIRMED",
        "source": "NASA-Archive",
    })


def load_known(**kw):
    """All known planets, TOIs and community TOIs in one table."""
    return pd.concat([load_tois(**kw), load_ctois(**kw), load_confirmed(**kw)], ignore_index=True)


def known_tic_ids(known=None):
    known = load_known() if known is None else known
    return set(known["tic_id"].dropna().astype("int64"))


def _period_match(p, periods):
    """Return (index, ratio) of the first catalog period matching p or an alias, else (None, None)."""
    periods = np.asarray(periods, float)
    for ratio in ALIAS_RATIOS:
        hit = np.where(np.abs(p / (periods * ratio) - 1) < PERIOD_TOL)[0]
        if len(hit):
            return int(hit[0]), ratio
    return None, None


def _ang_sep_arcsec(ra1, dec1, ra2, dec2):
    ra1, dec1, ra2, dec2 = map(np.radians, (ra1, dec1, ra2, dec2))
    h = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(h))) * 3600


def match_signal(tic_id, period, ra=None, dec=None, known=None):
    known = load_known() if known is None else known
    out = {"status": "new", "match_name": "", "match_period": np.nan,
           "match_ratio": np.nan, "match_disposition": ""}

    same = known[known["tic_id"] == tic_id] if tic_id else known.iloc[0:0]
    same = same[same["period"].notna()]
    i, ratio = _period_match(period, same["period"]) if len(same) else (None, None)
    if i is not None:
        row = same.iloc[i]
        return {**out, "status": "known", "match_name": row["name"], "match_period": row["period"],
                "match_ratio": ratio, "match_disposition": row["disposition"]}

    if ra is not None and dec is not None:
        sep = _ang_sep_arcsec(ra, dec, known["ra"].values, known["dec"].values)
        near = known[(sep < NEARBY_ARCSEC) & (known["tic_id"] != tic_id) & known["period"].notna()]
        i, ratio = _period_match(period, near["period"]) if len(near) else (None, None)
        if i is not None:
            row = near.iloc[i]
            return {**out, "status": "known_nearby", "match_name": row["name"],
                    "match_period": row["period"], "match_ratio": ratio,
                    "match_disposition": row["disposition"]}

    if len(known[known["tic_id"] == tic_id]):
        names = ",".join(known.loc[known["tic_id"] == tic_id, "name"].astype(str).unique()[:4])
        return {**out, "status": "new_in_known_system", "match_name": names}
    return out
