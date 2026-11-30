from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
LC_CACHE = DATA / "lightcurves"      # FITS files from MAST
CATALOG_CACHE = DATA / "catalogs"    # TOI list, confirmed planets, TIC lookups
RESULTS = ROOT / "results"
TARGETS = ROOT / "targets"
