# tess-hunter

A hobby search of public NASA **TESS** light curves for **transiting-exoplanet
candidates that the official pipelines may have missed**, focused on nearby
M dwarfs with only a few sectors of data. Everything runs on a laptop.

## The idea in one paragraph

When a planet passes in front of its star (a *transit*), the star dims by
roughly `(R_planet / R_star)²` for a few hours, once per orbit. TESS stares at
each patch of sky for ~27 days (one *sector*) and records brightness every
2 min to 30 min. We download those light curves, remove the star's own slow
variability ("flattening"), and run **Box Least Squares (BLS)**, which tries
every period and looks for a repeating box-shaped dip. Most dips are *not*
planets (eclipsing binaries, blended neighbours, starspots, instrument
glitches), so each signal is **vetted**, then **cross-matched** against known
planets and TOIs so only new ones are left for you to inspect by eye.

## Setup

No admin rights needed. Conda lives in your home directory.

```bash
# 1. Install Miniforge (once), a conda distribution that defaults to conda-forge
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p ~/miniforge3
~/miniforge3/bin/conda init bash && exec bash

# 2. Create the environment and install this package in editable mode
conda env create -f environment.yml
conda activate astro
pip install -e .            # makes `import tess_hunter` work in notebooks too

# 3. Check
python -c "import lightkurve, astropy, astroquery, numpy, matplotlib, pandas; print('ok')"
python -m pytest -q tests/  # offline tests, ~40 s
```

## Usage

```bash
# Validate on a known hot Jupiter (WASP-126 b, P = 3.289 d)
python src/find_transits.py single "WASP-126" --max-sectors 3

# Build ~200 underexplored targets (cool dwarfs, 1-3 sectors, not TOIs; ~8 min first time)
python src/find_transits.py targets --n 200

# A fainter, less-searched sample: Tmag 13.5-16 M dwarfs within 100 pc, newest sectors first
python src/find_transits.py targets --n 1000 --tmag 13.5 16 --dmax 100 --max-sectors 8 \
    --recent-sector 92 --exclude targets/first_200.csv --out targets/faint_1000.csv

# Search them (resumable: rerun the same command after an interruption).
# 6 stars at a time by default; file locations are looked up in bulk first.
python src/find_transits.py batch targets/first_200.csv --out results/run1 --workers 6

# List new signals that survive vetting
python src/find_transits.py review results/run1/summary.csv

# Pixel-level blend check for one signal (centroid shift + difference image)
python src/find_transits.py pixels results/run1/summary.csv "TIC 91231965" --sectors 27 67

# Gaia DR4 check: RUWE (hidden companion?) and neighbours bright enough to cause the dip
python src/find_transits.py gaia "TIC 91231965" --depth-ppm 6245
```

The pixel check asks whether the dip is really on your star. A TESS pixel is
21" wide, so a faint eclipsing binary nearby can mimic a planet. It measures
where light goes missing (centroid shift and difference image) and lists the
neighbors bright enough to cause the depth at all. Calibrated on WASP-126 b (on
target) and TOI-1808.01 (true source 5" away), it can't resolve sources closer
than ~15-20" to the target. TOI-1808's neighbor was NOT detectable. Closer
companions need Gaia RUWE and high-resolution imaging.

Outputs: `results/<run>/summary.csv` (one row per signal),
`results/<run>/plots/*.png` (one diagnostic sheet per signal),
`results/<run>/errors.log` (tracebacks for skipped stars).

## Layout

```
src/find_transits.py      CLI entry point
src/tess_hunter/
  download.py             search MAST, pick one pipeline per star, cache FITS + TIC info
  clean.py                flatten (with transit masking), clip, bin
  search.py               BLS period search; iterative multi-signal search
  vetting.py              odd/even, secondary eclipse, U/V shape, size, variability
  crossmatch.py           ExoFOP TOI list + NASA Exoplanet Archive matching
  plotting.py             diagnostic sheet
  pipeline.py             process_target(), run_batch(), interesting()
  pixels.py               pixel-level vetting from TESScut cutouts
  gaia.py                 Gaia DR4 RUWE / neighbour check
  targets.py              target-list builder
tests/                    offline tests with synthetic transits
targets/                  target lists (CSV, committed)
data/                     downloads and catalog caches (gitignored)
results/                  run outputs (gitignored)
notebooks/                exploration
```

## Reading a summary row

| column | meaning |
|---|---|
| `status` | `known` (matches a TOI, community TOI (CTOI) or planet on this star, including period aliases), `known_nearby` (a neighbour within 3 TESS pixels has this period: contamination), `new_in_known_system` (star has a TOI or planet at a *different* period: possible extra planet), `new` |
| `period_d`, `t0_btjd`, `duration_h`, `depth_ppm` | BLS best box. BTJD = BJD − 2457000 |
| `snr` | depth / uncertainty. Official searches use about 7.1 |
| `sde` | how far the periodogram peak stands above the rest |
| `odd_even_sigma` | > 3 means alternate dips differ: likely an eclipsing binary at 2× the period |
| `secondary_sigma` | > 3 means a dip at phase 0.5: the companion emits light, so it's a star |
| `shape`, `flat_fraction` | U (flat bottom, planet-like) / V (binary-like, or a grazing planet) from a trapezoid fit. `low_snr` when SNR < 12 |
| `rp_earth` | implied radius from depth and TIC stellar radius. > 22 R⊕ means not a planet |
| `noise_ppm` | scatter of the flattened light curve per bin. Above 10,000 ppm gets flagged `very_noisy` |
| `variability_ratio` | star's own variability / noise. Large means detrending is less reliable |
| `flags` | all warnings, `;`-separated |

`review` hides `known*` signals and anything with `odd_even_mismatch`,
`secondary_eclipse`, `v_shaped`, `too_large_for_planet`, `partial_transits`,
`fewer_than_3_transits`, `low_sde` (SDE < 7), `very_noisy` or `duration_too_long`
(longer than 2x the maximum Kepler's third law allows for that period and star), and any period that
appears in 3+ different stars of the same batch (instrumental systematics are
shared by all stars; planets aren't).

## What we learned validating the pipeline

* **Flattening can eat transits.** On WASP-126 the first version found the right
  period but a third of the depth (2,200 vs ~7,000 ppm) with a W-shaped fold:
  the 1-day trend filter partly followed each 3.4-h dip. The fix is to find
  transits, then re-flatten with them masked.
* **Aliases.** The periodogram also peaks at P/2, 2P, 3P... Cross-matching
  checks these ratios.
* **Eclipsing binary control (TOI-1555, an FP).** Caught by odd/even depth, or
  with more data by secondary eclipse plus V shape. No single test is enough.
* **QLP light curves need extra cleaning.** lightkurve's default QLP flux is raw
  SAP flux, and QLP has its own quality bits; unfiltered scattered light gave a
  fake 66%-deep dip. We read QLP's detrended `kspsap_flux` and keep quality == 0.
* **Few transits and data gaps make false alarms.** BLS power rises at long
  periods where 2 noise dips can be lined up; dips at gap edges are suspect.

## Honest expectations

Nearly every "new" signal will be a systematic or an astrophysical false
positive. That's normal. Before believing anything:
look at every individual transit; check it appears in each sector; try a
different pipeline's light curve (SPOC vs TESS-SPOC vs QLP); check pixel-level
centroids (lightkurve `TargetPixelFile` / TESScut) for a shifted source; then,
if it survives, look up the ExoFOP CTOI process for reporting community
candidates.

## TODO

- [ ] **GPU / ML (later, not set up yet).** Install the CUDA build of PyTorch in
  the `astro` env and confirm `torch.cuda.is_available()`. The NVIDIA driver is
  already installed (`nvidia-smi` shows a T500 with 4 GB), and PyTorch wheels
  bundle the CUDA runtime, so **no admin rights are needed**. Use the selector
  at https://pytorch.org/get-started/locally/ (pip, Linux, CUDA), e.g.
  `pip install torch --index-url https://download.pytorch.org/whl/cu126`, picking
  a CUDA version at or below what `nvidia-smi` reports.
  Then train a small 1D CNN on phase-folded light curves (global + local views,
  as in Shallue & Vanderburg 2018 "AstroNet"), labeled with ExoFOP TFOPWG
  dispositions (CP/KP = planet, FP/EB = not). 4 GB VRAM is plenty for 1D inputs
  of ~2000 bins with batch size 64; use mixed precision (`torch.autocast`).
  Watch out for label noise (PC is not a label) and leakage (split by star).
- [ ] Per-transit plots and a sector-by-sector consistency check.
- [ ] Gaia DR3 RUWE check for unresolved companions (archive was down 2026-12-01).
- [ ] Notebook walking through one star step by step.
