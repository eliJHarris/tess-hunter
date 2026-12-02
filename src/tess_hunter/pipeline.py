"""End-to-end processing: one star (process_target) or a CSV of stars (run_batch)."""
import csv
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import crossmatch
from .download import download, normalize_target, seed_star_info, star_info
from .plotting import diagnostic_sheet
from .search import find_signals
from .vetting import duration_too_long, vet

SUMMARY_COLUMNS = [
    "target", "tic_id", "signal", "status", "period_d", "t0_btjd", "duration_h", "depth_ppm",
    "snr", "sde", "n_transits", "odd_even_sigma", "secondary_sigma", "shape", "flat_fraction", "variability_ratio", "noise_ppm",
    "rp_earth", "flags", "match_name", "match_period", "match_ratio", "match_disposition",
    "author", "n_sectors", "tmag", "teff", "rstar", "error", "runtime_s",
]


def process_target(target, out_dir, known=None, max_sectors=None, max_signals=3, min_snr=7.0,
                   plot=True):
    """Download -> search -> vet -> cross-match -> plot. Returns one dict per signal."""
    start = time.time()
    raw, info = download(target, max_sectors=max_sectors)
    star = star_info(info["tic_id"]) if info["tic_id"] else {}
    known = crossmatch.load_known() if known is None else known

    rows = []
    for sig in find_signals(raw, max_signals=max_signals, min_snr=min_snr):
        v = vet(sig, star, raw_lc=raw)
        match = crossmatch.match_signal(info["tic_id"], sig.period, star.get("ra"), star.get("dec"), known)
        row = {
            "target": info["target"], "tic_id": info["tic_id"], "signal": sig.index,
            "status": match["status"], "period_d": sig.period, "t0_btjd": sig.t0,
            "duration_h": sig.duration * 24, "depth_ppm": sig.depth * 1e6, "snr": sig.snr,
            "sde": sig.sde, "n_transits": sig.n_transits, "odd_even_sigma": v["odd_even_sigma"],
            "secondary_sigma": v["secondary_sigma"], "shape": v["shape"],
            "flat_fraction": v["flat_fraction"],
            "variability_ratio": v["variability_ratio"], "noise_ppm": v["noise_ppm"], "rp_earth": v["rp_earth"],
            "flags": ";".join(v["flags"]),
            **{k: match[k] for k in ("match_name", "match_period", "match_ratio", "match_disposition")},
            "author": info["author"], "n_sectors": info["n_sectors"], "tmag": star.get("Tmag"),
            "teff": star.get("Teff"), "rstar": star.get("rad"), "error": "",
            "runtime_s": round(time.time() - start, 1),
        }
        rows.append(row)
        if plot:
            safe = info["target"].replace(" ", "_")
            title = (f"{info['target']}  signal {sig.index}  [{match['status']}"
                     + (f": {match['match_name']}" if match["match_name"] else "") + "]"
                     + f"   {info['author']}, {info['n_sectors']} sector(s)")
            try:
                diagnostic_sheet(raw, sig, v, star, title, Path(out_dir) / "plots" / f"{safe}_s{sig.index}.png")
            except Exception as exc:  # a failed plot must not discard the search result
                row["flags"] = ";".join(filter(None, [row["flags"], f"plot_failed:{type(exc).__name__}"]))
    return rows


def _fmt(v):
    if isinstance(v, float):
        return "" if not np.isfinite(v) else f"{v:.6g}"
    return "" if v is None else v


_WORKER = {}


def _init_worker(known, out_dir, kw):
    import warnings

    warnings.filterwarnings("ignore")
    _WORKER.update(known=known, out_dir=out_dir, kw=kw)


def _safe_process(target, known=None, out_dir=None, kw=None):
    """process_target that never raises: failures become an 'error' row."""
    known = _WORKER.get("known") if known is None else known
    out_dir = _WORKER.get("out_dir") if out_dir is None else out_dir
    kw = _WORKER.get("kw", {}) if kw is None else kw
    t_start = time.time()
    try:
        return target, process_target(target, out_dir, known=known, **kw), None
    except Exception as exc:
        row = {"target": target, "status": "error", "error": f"{type(exc).__name__}: {exc}"[:300],
               "runtime_s": round(time.time() - t_start, 1)}
        return target, [row], traceback.format_exc()


def run_batch(csv_path, out_dir, resume=True, workers=1, **kw):
    """Process every TIC ID in csv_path (column 'tic_id', or the first column).

    Writes out_dir/summary.csv row-by-row so a crash or Ctrl-C loses nothing;
    with resume=True, targets already in the summary are skipped on rerun.
    Failures (no data, MAST timeouts, ...) are recorded with status 'error'.

    workers > 1 processes that many stars at once (separate processes, so BLS
    runs on several cores and downloads overlap). Before starting, file locations
    for all stars are looked up in bulk so no per-star MAST search is needed.
    Rows are written in the order stars finish, not input order.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from .download import plan_downloads

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = out_dir / "summary.csv"
    targets_df = pd.read_csv(csv_path)
    col = "tic_id" if "tic_id" in targets_df.columns else targets_df.columns[0]
    targets = [normalize_target(x) for x in targets_df[col].dropna()]
    seed_star_info(targets_df)

    done = set()
    if resume and summary.exists():
        done = set(pd.read_csv(summary)["target"].astype(str))
    todo = [t for t in targets if t not in done]
    known = crossmatch.load_known()
    if kw.get("max_sectors") is None and todo:
        print(f"Looking up light-curve files for {len(todo)} stars in bulk...", flush=True)
        print(f"  {plan_downloads(todo)} new download plans", flush=True)

    new_file = not summary.exists() or not resume
    with open(summary, "w" if new_file else "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        if new_file:
            writer.writeheader()

        def record(n, target, rows, tb):
            if tb:
                print(f"[{n}/{len(todo)}] {target} ERROR {rows[0]['error']}", flush=True)
                (out_dir / "errors.log").open("a").write(f"--- {target}\n{tb}\n")
            else:
                print(f"[{n}/{len(todo)}] {target} " + ", ".join(
                    f"P={r['period_d']:.4f}d SNR={r['snr']:.1f} {r['status']}" for r in rows), flush=True)
            for r in rows:
                writer.writerow({k: _fmt(r.get(k)) for k in SUMMARY_COLUMNS})
            fh.flush()

        if workers <= 1:
            for n, target in enumerate(todo, 1):
                record(n, *_safe_process(target, known, out_dir, kw))
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                     initargs=(known, out_dir, kw)) as pool:
                futures = [pool.submit(_safe_process, t) for t in todo]
                try:
                    for n, fut in enumerate(as_completed(futures), 1):
                        record(n, *fut.result())
                except KeyboardInterrupt:
                    pool.shutdown(cancel_futures=True)
                    raise
    return pd.read_csv(summary)


HARD_FLAGS = ("odd_even_mismatch", "secondary_eclipse", "v_shaped", "too_large_for_planet",
              "partial_transits", "fewer_than_3_transits", "low_sde", "very_noisy",
              "duration_too_long")


RECURRING_TOL = 0.005
RECURRING_MIN_STARS = 3


def add_recurrence(summary):
    """Count how many different stars in this batch show (nearly) the same period.
    Unrelated stars don't share planets, but they do share the spacecraft: a period
    recurring across several stars points to an instrumental systematic (e.g. the
    momentum-dump cadence or scattered light from the orbit)."""
    df = summary.copy()
    p = df["period_d"].to_numpy(float)
    tic = df["target"].astype(str).to_numpy()
    counts = []
    for i in range(len(df)):
        if not np.isfinite(p[i]):
            counts.append(0)
            continue
        same = np.abs(p / p[i] - 1) < RECURRING_TOL
        counts.append(len(set(tic[same])))
    df["n_stars_same_period"] = counts
    return df


def recheck_known(summary, known=None):
    """Re-run the cross-match on a saved summary, so catalogue updates (new TOIs,
    CTOIs, planets) are applied without re-running the search."""
    df = summary.copy()
    if not {"tic_id", "period_d"} <= set(df.columns):
        return df
    known = crossmatch.load_known() if known is None else known
    for i, r in df.iterrows():
        if r.get("status") in ("new", "new_in_known_system") and np.isfinite(r["period_d"]):
            m = crossmatch.match_signal(int(r["tic_id"]), r["period_d"], known=known)
            if m["status"] != "new":
                for k, v in m.items():
                    df.at[i, k] = v
    return df


def interesting(summary, min_snr=7.0, hard_flags=HARD_FLAGS):
    """New signals worth eyeballing: not known, decent SNR, no hard red flags."""
    summary = add_recurrence(summary)
    summary = recheck_known(summary)
    # Recompute physics checks from the table, so older summaries benefit from new rules.
    if {"duration_h", "rstar"} <= set(summary.columns):
        too_long = [duration_too_long(d / 24, p, r) for d, p, r in
                    zip(summary["duration_h"], summary["period_d"], summary["rstar"])]
        summary["flags"] = [(f if isinstance(f, str) and f else "") + (";duration_too_long" if t else "")
                            for f, t in zip(summary["flags"], too_long)]
        summary["flags"] = summary["flags"].str.strip(";")
    df = summary[summary["status"].isin(["new", "new_in_known_system"])].copy()
    df = df[df["n_stars_same_period"] < RECURRING_MIN_STARS]
    df = df[df["snr"] >= min_snr]
    hard = "|".join(hard_flags)
    df = df[~df["flags"].fillna("").str.contains(hard)]
    return df.sort_values("snr", ascending=False)
