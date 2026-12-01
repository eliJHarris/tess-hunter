"""Command-line entry point for tess_hunter.

  python src/find_transits.py single "WASP-126" --max-sectors 3
  python src/find_transits.py batch targets/first_200.csv --out results/run1
  python src/find_transits.py targets --n 200 --out targets/first_200.csv
  python src/find_transits.py review results/run1/summary.csv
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

    t = sub.add_parser("targets", help="build a target list of underexplored stars")
    t.add_argument("--n", type=int, default=200)
    t.add_argument("--out", default=str(TARGETS / "first_200.csv"))
    t.add_argument("--max-sectors", type=int, default=3)

    r = sub.add_parser("review", help="list new candidates worth a look in a summary")
    r.add_argument("summary")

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

        df = run_batch(args.csv, args.out, resume=not args.no_resume, **kw)
        print(f"\n{df['target'].nunique()} targets, {(df['status'] == 'error').sum()} errors; "
              f"summary: {Path(args.out) / 'summary.csv'}")
        print(f"{len(interesting(df))} new candidates pass basic vetting (run 'review' to list them)")
    elif args.cmd == "targets":
        from tess_hunter.targets import build_target_list

        df = build_target_list(n=args.n, max_sectors=args.max_sectors, out=args.out)
        print(df.head(10).to_string(index=False))
        print(f"... {len(df)} targets written to {args.out}")
    elif args.cmd == "review":
        import pandas as pd
        from tess_hunter.pipeline import interesting

        df = interesting(pd.read_csv(args.summary))
        cols = ["target", "signal", "status", "period_d", "depth_ppm", "snr", "sde", "n_transits", "shape",
                "rp_earth", "noise_ppm", "flags"]
        print(df[cols].to_string(index=False) if len(df) else "No new candidates passing vetting.")


if __name__ == "__main__":
    main()
