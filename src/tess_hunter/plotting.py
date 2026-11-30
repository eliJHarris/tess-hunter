"""One-page diagnostic sheet per signal. Read it top-left to bottom-right:
raw light curve -> flattened with transits marked -> periodogram -> folded transit
-> odd vs even -> phase 0.5 (secondary eclipse)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .clean import values
from .vetting import trapezoid

DATA = "#9a9a96"
SERIES_1 = "#2a78d6"   # blue
SERIES_2 = "#eb6834"   # orange
INK = "#1f1f1e"
MUTED = "#6b6b66"

plt.rcParams.update({
    "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": "#ecebe6", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})


def _binned(x, y, nbins):
    edges = np.linspace(x.min(), x.max(), nbins + 1)
    idx = np.digitize(x, edges) - 1
    xb = 0.5 * (edges[1:] + edges[:-1])
    yb = np.array([np.nanmedian(y[idx == i]) if np.any(idx == i) else np.nan for i in range(nbins)])
    return xb, yb


def _phase(t, P, t0):
    return (t - t0 + 0.5 * P) % P - 0.5 * P


def diagnostic_sheet(raw_lc, signal, vet, star, title, path):
    t = values(signal.flat.time)
    y = values(signal.flat.flux)
    P, t0, dur = signal.period, signal.t0, signal.duration
    ph = _phase(t, P, t0)
    hours = 24

    fig = plt.figure(figsize=(13, 9.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.2], hspace=0.45, wspace=0.28)

    ax = fig.add_subplot(gs[0, :2])
    ax.plot(values(raw_lc.time), values(raw_lc.flux), ".", ms=1, color=DATA)
    ax.set(title="Raw (normalised) light curve", xlabel="Time [BTJD]", ylabel="Flux")

    ax = fig.add_subplot(gs[1, :2])
    ax.plot(t, y, ".", ms=1.5, color=DATA, label="flattened")
    n_min = int(np.ceil((t.min() - t0) / P))
    n_max = int(np.floor((t.max() - t0) / P))
    tt = t0 + P * np.arange(n_min, n_max + 1)
    ax.plot(tt, np.full_like(tt, np.nanmin(y)), "^", ms=5, color=SERIES_1, label="predicted transit")
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=8)
    ax.set(title="Flattened, with predicted transit times", xlabel="Time [BTJD]", ylabel="Flux")

    ax = fig.add_subplot(gs[0, 2])
    ax.plot(signal.periods, signal.power, lw=0.5, color=SERIES_1)
    ax.axvline(P, color=INK, lw=0.8, ls=":")
    for k in (0.5, 2):
        ax.axvline(P * k, color=MUTED, lw=0.5, ls=":")
    ax.set_xscale("log")
    ax.set(title=f"BLS periodogram (best {P:.4f} d)", xlabel="Period [d] (dotted: P, P/2, 2P)",
           ylabel="Power")

    # Text summary.
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    rp = f"{vet['rp_earth']:.1f} R_Earth" if vet["rp_earth"] else "n/a"
    lines = [
        f"Period     {P:.5f} d", f"T0         {t0:.4f} BTJD", f"Duration   {dur * hours:.2f} h",
        f"Depth      {signal.depth * 1e6:.0f} ppm", f"SNR / SDE  {signal.snr:.1f} / {signal.sde:.1f}",
        f"Transits   {signal.n_transits}", f"Odd-even   {vet['odd_even_sigma']:.1f} sigma",
        f"Secondary  {vet['secondary_sigma']:.1f} sigma", f"Shape      {vet['shape']} (flat {vet['flat_fraction']:.2f})",
        f"Rp         {rp}", f"R_star     {star.get('rad') or float('nan'):.2f} R_sun",
        "", "Flags: " + (", ".join(vet["flags"]) or "none"),
    ]
    ax.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=8.5, color=INK, wrap=True)

    win = 2.5 * dur
    ax = fig.add_subplot(gs[2, 0])
    m = np.abs(ph) < win
    ax.plot(ph[m] * hours, y[m], ".", ms=2, color=DATA, label="data")
    xb, yb = _binned(ph[m], y[m], 40)
    ax.plot(xb * hours, yb, "o", ms=4, color=SERIES_1, label="binned")
    if vet.get("shape_fit"):
        f = vet["shape_fit"]
        xm = np.linspace(-win, win, 400)
        ax.plot(xm * hours, trapezoid(xm, f["depth"], f["t14"], f["ingress_frac"], f["dt"], f["exposure"]),
                color=INK, lw=1.2, label="trapezoid fit")
    ax.legend(frameon=False, fontsize=8)
    ax.set(title="Folded transit", xlabel="Hours from mid-transit", ylabel="Flux")

    ax = fig.add_subplot(gs[2, 1], sharey=ax)
    epoch = np.round((t - t0) / P).astype(int)
    for parity, color, label in ((1, SERIES_2, "odd"), (0, SERIES_1, "even")):
        sel = m & (epoch % 2 == parity)
        if sel.sum() > 5:
            xb, yb = _binned(ph[sel], y[sel], 30)
            ax.plot(xb * hours, yb, "o-", ms=4, lw=1, color=color, label=label)
    ax.legend(frameon=False, fontsize=8)
    ax.set(title=f"Odd vs even transits ({vet['odd_even_sigma']:.1f} sigma)", xlabel="Hours from mid-transit")

    ax = fig.add_subplot(gs[2, 2], sharey=ax)
    ph2 = _phase(t, P, t0 + 0.5 * P)
    m2 = np.abs(ph2) < win
    ax.plot(ph2[m2] * hours, y[m2], ".", ms=2, color=DATA)
    xb, yb = _binned(ph2[m2], y[m2], 40)
    ax.plot(xb * hours, yb, "o", ms=4, color=SERIES_1)
    ax.set(title=f"Phase 0.5: secondary eclipse? ({vet['secondary_sigma']:.1f} sigma)",
           xlabel="Hours from phase 0.5")

    fig.suptitle(title, fontsize=12, color=INK, x=0.01, ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
