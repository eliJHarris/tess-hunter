"""Gaia checks for hidden companions and blends.

Gaia measures star positions so precisely that an unseen companion shows up
indirectly:

* RUWE (renormalised unit weight error): how badly a single-star motion model fits
  the star's measured positions. ~1.0 is a clean single star; above ~1.4 the
  photocentre wobbles, typically because of an unresolved companion. Such a
  companion could be an eclipsing binary diluting into our "transit".
* ipd_frac_multi_peak: percentage of Gaia's scans in which the star's image looked
  double. Non-zero values suggest a resolved companion at ~0.1-1.2".
* Neighbours: every Gaia source near the target, converted to the TESS band, with
  a flag for whether it is bright enough to cause the observed depth at all.
"""
import io

import numpy as np
import pandas as pd

TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
RUWE_LIMIT = 1.4
TIC_EPOCH = 2000.0


def tess_mag(g, bp_rp):
    """Gaia G and BP-RP -> TESS magnitude (Stassun et al. 2019, the TIC's own
    relation, valid for -0.2 < BP-RP < 3.0). The TESS band is redder than G, so
    red M dwarfs are brighter in T than in G."""
    c = np.clip(np.asarray(bp_rp, float), -0.2, 3.0)
    return np.asarray(g, float) - 0.00522555 * c ** 3 + 0.0891337 * c ** 2 - 0.633923 * c + 0.0324473


def _tap(adql, timeout=180):
    import requests

    r = requests.post(TAP_URL, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
                      timeout=timeout)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def query_neighbours(ra, dec, pmra=0.0, pmdec=0.0, radius_arcsec=25.0, table="gaiadr4.gaia_source"):
    """Gaia sources around a TIC position (epoch J2000), moved by proper motion to
    Gaia's reference epoch first. Sorted by separation."""
    epoch = float(_tap(f"SELECT TOP 1 ref_epoch FROM {table}")["ref_epoch"][0])
    dt = epoch - TIC_EPOCH
    d = dec + pmdec * dt / 3.6e6
    a = ra + pmra * dt / 3.6e6 / np.cos(np.radians(dec))
    return _tap(f"""SELECT source_id, ra, dec, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag,
        parallax, pmra, pmdec, ruwe, ipd_frac_multi_peak,
        DISTANCE(POINT({a},{d}), POINT(ra,dec))*3600 AS sep_arcsec
        FROM {table} WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE({a},{d},{radius_arcsec / 3600}))
        ORDER BY sep_arcsec""")


def assess(sources, depth, match_arcsec=1.0):
    """Turn a Gaia cone (from query_neighbours) into a verdict for one transit signal.

    The target is the closest source within match_arcsec. Returns (summary dict,
    sources with added columns tmag, dtmag, could_cause_depth)."""
    from .pixels import max_delta_mag

    df = sources.copy()
    df["tmag"] = tess_mag(df["phot_g_mean_mag"], df["phot_bp_mean_mag"] - df["phot_rp_mean_mag"])
    # Sources without colours: assume a typical G - T offset of 0.6 mag.
    df["tmag"] = df["tmag"].fillna(df["phot_g_mean_mag"] - 0.6)
    if not len(df) or df["sep_arcsec"].iloc[0] > match_arcsec:
        return {"target_found": False}, df
    target = df.iloc[0]
    dm_max = max_delta_mag(depth)
    df["dtmag"] = df["tmag"] - target["tmag"]
    df["could_cause_depth"] = (df.index != df.index[0]) & (df["dtmag"] <= dm_max)
    ruwe = float(target["ruwe"]) if pd.notna(target["ruwe"]) else np.nan
    multi = float(target["ipd_frac_multi_peak"]) if pd.notna(target["ipd_frac_multi_peak"]) else np.nan
    flags = []
    if ruwe > RUWE_LIMIT:
        flags.append("high_ruwe")
    if multi > 0:
        flags.append("multi_peak_images")
    if df["could_cause_depth"].any():
        flags.append("bright_gaia_neighbour")
    summary = {
        # Read the ID from its own int64 column: a whole-row Series is float64, and a
        # 19-digit Gaia source_id does not survive a round trip through a float.
        "target_found": True, "source_id": int(df["source_id"].iloc[0]), "sep_arcsec": float(target["sep_arcsec"]),
        "distance_pc": float(1000 / target["parallax"]) if target["parallax"] > 0 else np.nan,
        "ruwe": ruwe, "ipd_frac_multi_peak": multi, "dm_max": dm_max,
        "n_neighbours": int(len(df) - 1), "n_could_cause_depth": int(df["could_cause_depth"].sum()),
        "flags": flags,
    }
    return summary, df


def describe(summary):
    if not summary.get("target_found"):
        return "Target not found in Gaia within 1\" of its predicted position."
    s = summary
    lines = [
        f"Gaia source {s['source_id']} ({s['sep_arcsec']:.2f}\" from prediction), distance {s['distance_pc']:.1f} pc",
        f"RUWE {s['ruwe']:.2f} ({'ABOVE' if s['ruwe'] > RUWE_LIMIT else 'below'} the {RUWE_LIMIT} companion threshold); "
        f"multi-peak images {s['ipd_frac_multi_peak']:.0f}%",
        f"{s['n_neighbours']} other Gaia sources nearby; {s['n_could_cause_depth']} bright enough to cause the dip "
        f"(need dTmag <= {s['dm_max']:.1f})",
        "Flags: " + (", ".join(s["flags"]) or "none"),
    ]
    return "\n".join(lines)
