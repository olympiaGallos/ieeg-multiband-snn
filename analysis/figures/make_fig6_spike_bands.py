#!/usr/bin/env python3
"""Figure 6: multiband encoding close-up for a representative iEEG channel
(ID02, Sz4, channel 37). Band-specific spike trains with a firing-rate (FR)
heat strip per band; the shaded region marks the annotated electrographic
seizure onset.

Reproducible from the shipped spike events:
  data/source_data/fig6/ID02_Sz4_ch37_spikes.npz
    band_0..5 : per-band spike times (s) for the channel  (Delta..High Gamma)
    wideband  : wideband spike times (s)
    fs, onset_s, total_duration_s, band_names, channel

The continuous band-filtered traces (black lines in the figure) require
the raw iEEG, which is gated (SWEC-ETHZ). Pass --signals <npy> [n_rows,n_samples]
at --fs to overlay them; without it, each row shows the band spike raster, which
carries the same spike information the FR strip summarises.

Usage:
  python3 analysis/figures/make_fig6_spike_bands.py            # default ID02/Sz4/ch37
  python3 analysis/figures/make_fig6_spike_bands.py --no-wideband --zoom 170 205
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

ROOT = Path(__file__).resolve().parents[2]

def get_cmap(name):
    try:                                   # matplotlib >= 3.7
        return matplotlib.colormaps[name]
    except Exception:
        import matplotlib.cm as cm
        return cm.get_cmap(name)

def plot_spikes_per_band(spike_times_per_row, band_names, fs, *, signals=None,
                         zoom_range=None, bin_size_s=0.05, cmap_name="viridis",
                         seizure_range=None, seizure_onset_s=None,
                         onset_closeup_s=2.0, inset_spike_lw=0.3, out_stem="Fig6"):
    """spike_times_per_row: list of 1-D arrays (seconds), one per row (bands [+ wideband]).
    signals (optional): [n_rows, n_samples] continuous traces aligned to 0..n/fs."""
    n_rows = len(spike_times_per_row)
    assert len(band_names) == n_rows

    # time window
    if zoom_range is None:
        tmax = max((st.max() if st.size else 0.0) for st in spike_times_per_row)
        zoom_range = (0.0, float(tmax))
    t0z, t1z = zoom_range
    bins = np.arange(t0z, t1z + bin_size_s, bin_size_s)

    # FR matrix (Hz) per row within the window
    rate = np.zeros((n_rows, len(bins) - 1))
    for r, st in enumerate(spike_times_per_row):
        s = st[(st >= t0z) & (st <= t1z)]
        rate[r], _ = np.histogram(s, bins=bins)
    rate /= bin_size_s
    norm = mcolors.Normalize(vmin=rate.min(), vmax=rate.max())
    cmap = get_cmap(cmap_name)

    fig, axs = plt.subplots(n_rows, 1, figsize=(7.16, 0.95 * n_rows),
                            sharex=True, dpi=300, constrained_layout=True)
    if n_rows == 1:
        axs = [axs]

    for r in range(n_rows):
        ax = axs[r]
        # seizure shading (signal area only)
        if seizure_range is not None:
            on, off = max(seizure_range[0], t0z), min(seizure_range[1], t1z)
            if on < off:
                ax.add_patch(Rectangle((on, 0.0), off - on, 1.02, facecolor="pink",
                                       alpha=0.25, edgecolor="none", zorder=-10))
        # band signal trace if provided, else spike raster in the signal area
        if signals is not None:
            sig = signals[r]
            ta = np.arange(len(sig)) / fs
            m = (ta >= t0z) & (ta <= t1z)
            sg = sig[m]; sg = (sg - sg.min()) / (sg.ptp() + 1e-9)
            ax.plot(ta[m], sg, color="black", lw=0.6, alpha=0.8, zorder=2)
        else:
            st = spike_times_per_row[r]
            st = st[(st >= t0z) & (st <= t1z)]
            ax.vlines(st, 0.02, 0.98, color="black", lw=0.25, alpha=0.75, zorder=2)
        # FR heat strip
        ax.imshow(rate[r][np.newaxis, :], extent=[t0z, t1z, 1.0, 1.08],
                  aspect="auto", cmap=cmap, norm=norm, zorder=5)
        ax.set_ylim(0, 1.1); ax.set_xlim(t0z, t1z)
        ax.set_ylabel(band_names[r], fontsize=10, rotation=90, labelpad=10, va="center")
        ax.tick_params(axis="y", labelsize=9); ax.set_yticks([])
        # onset close-up inset (raw spikes)
        if seizure_onset_s is not None:
            a = seizure_onset_s - onset_closeup_s / 2; b = seizure_onset_s + onset_closeup_s / 2
            a, b = max(a, t0z), min(b, t1z)
            st = spike_times_per_row[r]; st = st[(st >= a) & (st <= b)]
            axins = inset_axes(ax, width="28%", height="18%",
                               bbox_to_anchor=(0.3, 0.1, 1, 0.8),
                               bbox_transform=ax.transAxes, loc="upper left", borderpad=0.2)
            if st.size:
                axins.vlines(st, 0, 1, color="k", lw=inset_spike_lw)
            axins.set_xlim(a, b); axins.set_ylim(0, 1); axins.set_yticks([])
            ticks = [a, seizure_onset_s, b] if a <= seizure_onset_s <= b else [a, b]
            axins.set_xticks(ticks); axins.tick_params(axis="x", labelsize=7)

    axs[-1].set_xlabel("Time (s)", fontsize=12); axs[-1].tick_params(axis="x", labelsize=11)
    fig.suptitle(out_stem.replace("_", " "), fontsize=9, y=1.0)
    sm = matplotlib.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    cbar = fig.colorbar(sm, ax=axs, orientation="horizontal", location="top",
                        pad=0.02, fraction=0.03)
    cbar.ax.tick_params(labelsize=8)
    cbar.ax.text(1.02, 0.5, "FR (Hz)", transform=cbar.ax.transAxes, va="center",
                 ha="left", fontsize=9, fontweight="bold")
    OUT = ROOT / "results" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{out_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{out_stem}.pdf", bbox_inches="tight")
    print(f"saved {OUT/f'{out_stem}.png'}")
    return rate

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", type=Path,
                    default=ROOT / "data/source_data/fig6/ID02_Sz4_ch37_spikes.npz")
    ap.add_argument("--zoom", type=float, nargs=2, default=[170.0, 205.0])
    ap.add_argument("--bin-size", type=float, default=0.05)
    ap.add_argument("--onset-closeup", type=float, default=2.0)
    ap.add_argument("--no-wideband", action="store_true")
    ap.add_argument("--signals", type=Path, default=None,
                    help="optional [n_rows,n_samples] band traces from the raw iEEG (gated)")
    ap.add_argument("--fs", type=float, default=None)
    ap.add_argument("--out-stem", default="Fig6_ID02_Sz4_ch37")
    a = ap.parse_args()

    d = np.load(a.npz, allow_pickle=True)
    fs = a.fs or float(d["fs"]); onset = float(d["onset_s"])
    total = float(d["total_duration_s"]); bands = [str(x) for x in d["band_names"]]
    rows = [d[f"band_{i}"] for i in range(len(bands))]
    names = list(bands)
    if not a.no_wideband and "wideband" in d.files:
        rows.append(d["wideband"]); names.append("Wideband")
    signals = np.load(a.signals) if a.signals else None
    plot_spikes_per_band(rows, names, fs, signals=signals, zoom_range=tuple(a.zoom),
                         bin_size_s=a.bin_size, seizure_range=(onset, total - onset),
                         seizure_onset_s=onset + 1.0, onset_closeup_s=a.onset_closeup,
                         out_stem=a.out_stem)

if __name__ == "__main__":
    main()
