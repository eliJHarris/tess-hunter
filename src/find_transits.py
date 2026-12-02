"""Command-line entry point for tess_hunter.

  python src/find_transits.py single "WASP-126" --max-sectors 3
  python src/find_transits.py batch targets/first_200.csv --out results/run1
  python src/find_transits.py targets --n 200 --out targets/first_200.csv
  python src/find_transits.py review results/run1/summary.csv
  python src/find_transits.py pixels results/run1/summary.csv "TIC 91231965" --sectors 27 67
  python src/find_transits.py gaia "TIC 91231965" --depth-ppm 6245
"""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tess_hunter.paths import RESULTS, TARGETS  # noqa: E402

warnings.filterwarnings("ignore", module="lightkurve")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--max-sectors", type=int, default=None,
                        help="limit sectors per star (BLS cost grows with baseline)")
    common.add_argument("--max-signals", type=int, default=3)
    common.add_argument("--min-snr", type=float, default=7.0)
    common.add_argument("--no-plots", action="store_true")

    s = sub.add_parser("single", parents=[common], help="process one star")
    s.add_argument("target", help='name or TIC ID, e.g. "WASP-126" or 25155310')
    s.add_argument("--out", default=str(RESULTS / "single"))

    b = sub.add_parser("batch", parents=[common], help="process a CSV of TIC IDs")
    b.add_argument("csv")
    b.add_argument("--out", default=str(RESULTS / "batch"))
    b.add_argument("--no-resume", action="store_true")
    b.add_argument("--workers", type=int, default=6, help="stars processed in parallel (default 6)")

    t = sub.add_parser("targets", help="build a target list of underexplored stars")
    t.add_argument("--n", type=int, default=200)
    t.add_argument("--out", default=str(TARGETS / "first_200.csv"))
    t.add_argument("--max-sectors", type=int, default=3)
    t.add_argument("--min-sectors", type=int, default=1)
    t.add_argument("--tmag", type=float, nargs=2, default=(10.5, 13.5), metavar=("BRIGHT", "FAINT"))
    t.add_argument("--dmax", type=float, default=60, help="max distance [pc]")
    t.add_argument("--max-contratio", type=float, default=0.2)
    t.add_argument("--recent-sector", type=int, default=None,
                   help="rank stars observed in this sector or later first")
    t.add_argument("--exclude", nargs="*", default=[], help="target CSVs already searched")

    r = sub.add_parser("review", help="list new candidates worth a look in a summary")
    r.add_argument("summary")

    px = sub.add_parser("pixels", help="pixel-level blend check (centroid + difference image) for one signal")
    px.add_argument("summary", help="summary.csv containing the signal")
    px.add_argument("target", help='e.g. "TIC 91231965"')
    px.add_argument("--signal", type=int, default=1)
    px.add_argument("--sectors", type=int, nargs="*", default=None, help="default: all FFI sectors")
    px.add_argument("--out", default=str(RESULTS / "pixels"))

    g = sub.add_parser("gaia", help="Gaia RUWE / neighbour check for a candidate")
    g.add_argument("target", help='e.g. "TIC 91231965"')
    g.add_argument("--depth-ppm", type=float, required=True, help="transit depth, to judge which neighbours matter")
    g.add_argument("--radius", type=float, default=25.0, help="search radius [arcsec]")

    args = ap.parse_args()
    kw = dict(max_sectors=getattr(args, "max_sectors", None), max_signals=getattr(args, "max_signals", 3),
              min_snr=getattr(args, "min_snr", 7.0), plot=not getattr(args, "no_plots", False))

    if args.cmd == "single":
        import pandas as pd
        from tess_hunter.pipeline import process_target

        rows = process_target(args.target, args.out, **kw)
        cols = ["signal", "status", "period_d", "duration_h", "depth_ppm", "snr", "n_transits",
                "odd_even_sigma", "secondary_sigma", "shape", "rp_earth", "flags", "match_name"]
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(pd.DataFrame(rows)[cols].round(3).to_string(index=False))
        print(f"Plots in {Path(args.out) / 'plots'}")
    elif args.cmd == "batch":
        from tess_hunter.pipeline import interesting, run_batch

        df = run_batch(args.csv, args.out, resume=not args.no_resume, workers=args.workers, **kw)
        print(f"\n{df['target'].nunique()} targets, {(df['status'] == 'error').sum()} errors; "
              f"summary: {Path(args.out) / 'summary.csv'}")
        print(f"{len(interesting(df))} new candidates pass basic vetting (run 'review' to list them)")
    elif args.cmd == "targets":
        from tess_hunter.targets import build_target_list

        df = build_target_list(n=args.n, max_sectors=args.max_sectors, min_sectors=args.min_sectors,
                               out=args.out, tmag=tuple(args.tmag), dmax=args.dmax,
                               max_contratio=args.max_contratio, recent_sector=args.recent_sector,
                               exclude=args.exclude)
        print(df.head(10).to_string(index=False))
        print(f"... {len(df)} targets written to {args.out}")
    elif args.cmd == "review":
        import pandas as pd
        from tess_hunter.pipeline import interesting

        df = interesting(pd.read_csv(args.summary))
        cols = ["target", "signal", "status", "period_d", "depth_ppm", "snr", "sde", "n_transits", "shape",
                "rp_earth", "noise_ppm", "flags"]
        print(df[cols].to_string(index=False) if len(df) else "No new candidates passing vetting.")

    elif args.cmd == "pixels":
        import pandas as pd
        from tess_hunter import pixels
        from tess_hunter.download import normalize_target

        df = pd.read_csv(args.summary)
        row = df[(df["target"] == normalize_target(args.target)) & (df["signal"] == args.signal)].iloc[0]
        results, suspects, dm_max = pixels.pixel_vet(
            int(row["tic_id"]), row["period_d"], row["t0_btjd"], row["duration_h"] / 24, row["depth_ppm"] / 1e6,
            sectors=args.sectors, out_dir=args.out)
        print(pixels.summarise(results, dm_max))
        if suspects is not None and len(suspects):
            print("\nNeighbours within 3 px bright enough to cause the dip:")
            print(suspects[["tic_id", "Tmag", "dist_to_target_px"]].round(2).to_string(index=False))
        pixels.save_json(results, Path(args.out) / f"TIC_{int(row['tic_id'])}_pixels.json")
        print(f"Sheets in {args.out}")

    elif args.cmd == "gaia":
        from tess_hunter import gaia
        from tess_hunter.download import star_info, tic_number

        tic = tic_number(args.target)
        star = star_info(tic)
        import pandas as pd
        from astroquery.mast import Catalogs

        t = Catalogs.query_criteria(catalog="Tic", ID=tic)
        pmra = float(t["pmRA"][0]) if len(t) and t["pmRA"][0] is not None else 0.0
        pmdec = float(t["pmDEC"][0]) if len(t) and t["pmDEC"][0] is not None else 0.0
        src = gaia.query_neighbours(star["ra"], star["dec"], pmra, pmdec, radius_arcsec=args.radius)
        summary, df = gaia.assess(src, args.depth_ppm / 1e6)
        print(gaia.describe(summary))
        cols = ["source_id", "sep_arcsec", "phot_g_mean_mag", "tmag", "parallax", "ruwe", "could_cause_depth"]
        with pd.option_context("display.width", 200):
            print(df[[c for c in cols if c in df.columns]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
