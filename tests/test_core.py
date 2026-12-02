"""Offline tests: run with  python -m pytest tests/  (no internet needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lightkurve as lk  # noqa: E402

from tess_hunter import crossmatch  # noqa: E402
from tess_hunter.search import find_signals  # noqa: E402
from tess_hunter.vetting import trapezoid, vet  # noqa: E402


def synthetic_lc(period=2.7, t0=1.3, depth=0.003, t14=0.10, noise=0.001, days=27, seed=0,
                 secondary=0.0):
    """One TESS-like sector at 10-min cadence: slow stellar wobble + noise + a transit."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, days, 10 / 1440) + 2000.0
    phase = (t - (2000 + t0) + 0.5 * period) % period - 0.5 * period
    flux = trapezoid(phase, depth, t14, 0.15)
    if secondary:
        phase2 = (t - (2000 + t0 + period / 2) + 0.5 * period) % period - 0.5 * period
        flux *= trapezoid(phase2, secondary, t14, 0.15)
    flux *= 1 + 0.004 * np.sin(2 * np.pi * t / 5.3)   # starspot-like variability
    flux += rng.normal(0, noise, t.size)
    return lk.LightCurve(time=t, flux=flux, flux_err=np.full(t.size, noise))


def test_recovers_injected_planet():
    sig = find_signals(synthetic_lc(), max_signals=1)[0]
    assert abs(sig.period - 2.7) / 2.7 < 0.002
    assert abs(sig.depth - 0.003) / 0.003 < 0.25     # box depth is a bit below max depth
    v = vet(sig, {"rad": 0.5})
    assert v["shape"] == "U"
    assert not {"odd_even_mismatch", "secondary_eclipse", "v_shaped"} & set(v["flags"])


def test_flags_secondary_eclipse():
    sig = find_signals(synthetic_lc(depth=0.01, secondary=0.003), max_signals=1)[0]
    assert "secondary_eclipse" in vet(sig)["flags"]


def _known():
    return pd.DataFrame({
        "tic_id": [100, 200], "name": ["TOI-1.01", "Planet b"], "period": [3.0, 10.0],
        "ra": [10.0, 50.0], "dec": [20.0, -30.0], "disposition": ["PC", "CONFIRMED"],
        "source": ["ExoFOP-TOI", "NASA-Archive"],
    })


def test_crossmatch_statuses():
    k = _known()
    assert crossmatch.match_signal(100, 3.01, known=k)["status"] == "known"
    m = crossmatch.match_signal(100, 6.0, known=k)       # 2x alias
    assert m["status"] == "known" and m["match_ratio"] == 2
    assert crossmatch.match_signal(100, 4.4, known=k)["status"] == "new_in_known_system"
    # A different star 20" from TOI-1.01 with the same period: light leaking between pixels.
    assert crossmatch.match_signal(999, 3.0, ra=10.0, dec=20.0 + 20 / 3600, known=k)["status"] == "known_nearby"
    assert crossmatch.match_signal(999, 3.0, ra=80.0, dec=0.0, known=k)["status"] == "new"


def test_recovers_planet_across_widely_separated_sectors():
    """Two sectors ~1000 days apart forces the coarse-then-refine period search."""
    a = synthetic_lc(period=4.1, depth=0.004, seed=1)
    b = synthetic_lc(period=4.1, depth=0.004, seed=2)
    shift = 4.1 * 245  # whole number of periods so the transits stay on the same ephemeris
    b = lk.LightCurve(time=b.time.value + shift, flux=b.flux, flux_err=b.flux_err)
    lc = lk.LightCurveCollection([a, b]).stitch()
    sig = find_signals(lc, max_signals=1)[0]
    assert abs(sig.period - 4.1) / 4.1 < 1e-4
    assert sig.n_transits >= 10


def test_recurring_period_is_excluded():
    from tess_hunter.pipeline import interesting
    base = {"status": "new", "snr": 10.0, "flags": "", "signal": 1}
    rows = [{**base, "target": f"TIC {i}", "period_d": 0.7293 * (1 + 0.001 * i)} for i in range(3)]
    rows.append({**base, "target": "TIC 99", "period_d": 5.0})
    out = interesting(pd.DataFrame(rows))
    assert list(out["target"]) == ["TIC 99"]


def test_duration_physics():
    from tess_hunter.vetting import duration_too_long, max_transit_duration
    # Earth around the Sun: ~13 h maximum.
    assert 0.5 < max_transit_duration(365.25, 1.0, 1.0) < 0.6
    # 0.9-day period around a 0.3 R_sun M dwarf: a 6.7-hour box is impossible...
    assert duration_too_long(0.28, 0.9, 0.3)
    # ...but the ~1.1-hour transit Kepler's law predicts at 2.6 days is fine.
    assert not duration_too_long(0.045, 2.634, 0.3)


def _fake_tpf(dim_star, period=2.0, t0=0.5, dur=0.08, depth=0.3, seed=0):
    """11x11 cutout, target at (5, 5) and a fainter neighbour at (6.5, 5); one of them eclipses."""
    from types import SimpleNamespace
    rng = np.random.default_rng(seed)
    t = np.arange(0, 20, 10 / 1440)
    rows, cols = np.indices((11, 11))
    psf = lambda x, y: np.exp(-((cols - x) ** 2 + (rows - y) ** 2) / (2 * 0.7 ** 2))
    phase = (t - t0 + period / 2) % period - period / 2
    dip = 1 - depth * (np.abs(phase) < dur / 2)
    f_t = 10000 * (dip if dim_star == "target" else np.ones_like(t))
    f_n = 2000 * (dip if dim_star == "neighbour" else np.ones_like(t))
    cube = f_t[:, None, None] * psf(5, 5) + f_n[:, None, None] * psf(6.5, 5) + 50
    cube += rng.normal(0, 5, cube.shape)
    q = SimpleNamespace(value=cube)
    return SimpleNamespace(time=SimpleNamespace(value=t), flux=q, quality=np.zeros(t.size, int), sector=1), \
        (period, t0, dur)


def test_pixel_centroid_finds_the_eclipsing_star():
    from tess_hunter.pixels import analyse_sector, max_delta_mag
    tpf, (P, t0, dur) = _fake_tpf("neighbour")
    r = analyse_sector(tpf, P, t0, dur, target_xy=(5.0, 5.0))
    sx, sy = r["source_xy"]
    assert abs(sx - 6.5) < 0.3 and abs(sy - 5.0) < 0.3      # points at the neighbour
    assert r["source_offset_sigma"] > 5

    tpf, (P, t0, dur) = _fake_tpf("target", depth=0.01)
    r = analyse_sector(tpf, P, t0, dur, target_xy=(5.0, 5.0))
    assert r["source_offset_px"] < 0.3                       # on target
    assert abs(max_delta_mag(0.0066) - 5.4) < 0.1


def test_recheck_marks_newly_catalogued_signals_known():
    from tess_hunter.pipeline import recheck_known
    summary = pd.DataFrame([{"target": "TIC 100", "tic_id": 100, "period_d": 3.0, "status": "new"},
                            {"target": "TIC 555", "tic_id": 555, "period_d": 7.0, "status": "new"}])
    out = recheck_known(summary, known=_known())
    assert list(out["status"]) == ["known", "new"]


def test_sector_consistency_real_vs_single_sector():
    from tess_hunter.vetting import sector_consistency
    a = synthetic_lc(period=3.3, depth=0.004, seed=3)
    b = synthetic_lc(period=3.3, depth=0.004, seed=4)
    shift = 3.3 * 100
    b2 = lk.LightCurve(time=b.time.value + shift, flux=b.flux, flux_err=b.flux_err)
    rows, s = sector_consistency(lk.LightCurveCollection([a, b2]).stitch(), 3.3, 2001.3, 0.10)
    assert s["n_detected"] == 2 and s["p_consistent"] > 0.01
    # Signal only in the first sector: second sector shows nothing.
    c = synthetic_lc(period=3.3, depth=0.0, seed=5)
    c2 = lk.LightCurve(time=c.time.value + shift, flux=c.flux, flux_err=c.flux_err)
    rows, s = sector_consistency(lk.LightCurveCollection([a, c2]).stitch(), 3.3, 2001.3, 0.10)
    assert s["n_detected"] == 1 and s["p_consistent"] < 0.01


def test_clean_keeps_slow_cadence_sector_when_mixed():
    """A 30-min sector stitched with a 2-min sector must not be flattened to 1.0."""
    from tess_hunter.clean import clean, values
    slow = synthetic_lc(seed=6)
    slow = slow[::3]                                            # 30-min cadence
    keep = np.ones(len(slow), bool); keep[100:103] = False      # small gaps, like real data
    keep[400:402] = False
    slow = slow[keep]
    fast = synthetic_lc(seed=7)
    t = np.arange(0, 27, 2 / 1440) + 3000.0                     # 2-min cadence
    fast = lk.LightCurve(time=t, flux=1 + np.random.default_rng(8).normal(0, 0.001, t.size),
                         flux_err=np.full(t.size, 0.001))
    flat = clean(lk.LightCurveCollection([slow, fast]).stitch())
    f, tt = values(flat.flux), values(flat.time)
    assert np.nanstd(f[tt < 2500]) > 1e-4
    # And the injected transits in the slow sector survive.
    sig = find_signals(lk.LightCurveCollection([slow, fast]).stitch(), max_signals=1)[0]
    assert abs(sig.period - 2.7) / 2.7 < 0.002


def test_gaia_assessment():
    from tess_hunter.gaia import assess, tess_mag
    # TIC 91231965: Gaia G=14.762, BP-RP=2.960 -> TIC lists Tmag 13.41.
    assert abs(tess_mag(14.762, 16.442 - 13.482) - 13.41) < 0.2
    src = pd.DataFrame({
        "source_id": [1, 2, 3], "sep_arcsec": [0.01, 16.6, 8.0], "parallax": [21.6, 1.2, 2.0],
        "phot_g_mean_mag": [14.76, 20.84, 17.0], "phot_bp_mean_mag": [16.44, 21.89, 17.8],
        "phot_rp_mean_mag": [13.48, 20.19, 16.2], "ruwe": [0.99, 1.02, 1.0], "ipd_frac_multi_peak": [0, 0, 0]})
    s, df = assess(src, depth=0.0066)
    assert s["target_found"] and s["n_could_cause_depth"] == 1          # only the G=17 star
    big = pd.DataFrame(src).assign(source_id=[6482273713266215424, 2, 3])
    assert assess(big, depth=0.0066)[0]["source_id"] == 6482273713266215424  # no float round-off
    assert "bright_gaia_neighbour" in s["flags"] and "high_ruwe" not in s["flags"]
    s, _ = assess(src.iloc[:2].assign(ruwe=[2.1, 1.0]), depth=0.0066)
    assert s["flags"] == ["high_ruwe"]


def test_difference_image_peak_is_significance_not_size():
    """A bright, NON-eclipsing star in the corner must not win the difference-image peak."""
    from tess_hunter.pixels import analyse_sector
    tpf, (P, t0, dur) = _fake_tpf("target", depth=0.01)
    rng = np.random.default_rng(9)
    rows, cols = np.indices((11, 11))
    bright = 400000 * np.exp(-((cols - 1) ** 2 + (rows - 0) ** 2) / (2 * 0.7 ** 2))
    noise = rng.normal(0, 1, tpf.flux.value.shape) * np.sqrt(bright)[None] * 15  # bright = noisy
    tpf.flux.value = tpf.flux.value + bright[None] + noise
    r = analyse_sector(tpf, P, t0, dur, target_xy=(5.0, 5.0))
    assert r["diff_peak_offset_px"] < 1.5
    assert r["diff_target_snr"] > 3
