#!/usr/bin/env python3
"""Figure 5: ID09 causal streaming decoder (bio encoding), panels A-F.

Reproducible from shipped per-fold outputs, no retraining:
  data/source_data/fig5_id09/
    protocol.json                       run configuration (dt, selection mode)
    outer_test_results.csv              per-fold LOSO metrics
    ID09_outer-<k>_predictions.npz      saved endpoints/labels/predictions/rates
    ID09_outer-<k>_training_history.csv per-fold training curves
    cohort_snn_latency.csv              per-fold detection/latency, SNN MB+WB, 16 patients

Panels: A per-fold metrics, B per-fold detection latency, C/D training loss and
activity, E1/E2 two held-out seizures (firing-rate traces), F cohort detection-
latency distribution for multiband vs wideband SNN.

  python3 analysis/figures/make_fig5_id09.py
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.ndimage import uniform_filter1d

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "source_data" / "fig5_id09"
DISPLAY_FOLDS = (6, 7)   # one-based fold numbers shown in E1 and E2
SMOOTH_SECONDS = 5.0     # centered moving average, visualization only


def load_folds(data_dir):
    protocol = json.loads((data_dir / "protocol.json").read_text())
    results_df = pd.read_csv(data_dir / "outer_test_results.csv").sort_values("outer_test_index")
    dt = float(protocol["dt"])
    fold_data, histories = {}, []
    for row in results_df.itertuples():
        fold = int(row.outer_test_index)
        with np.load(data_dir / f"ID09_outer-{fold}_predictions.npz", allow_pickle=False) as z:
            data = {key: z[key].copy() for key in z.files}
        data["decision_time_s"] = (data["endpoints"] + 1) * dt
        assert data["rates"].shape == (len(data["endpoints"]), 2)
        assert len(data["labels"]) == len(data["predictions"]) == len(data["endpoints"])
        fold_data[fold] = data
        histories.append(pd.read_csv(data_dir / f"ID09_outer-{fold}_training_history.csv"))
    return protocol, results_df, fold_data, histories, dt


def build_figure(data_dir=DATA_DIR, output_dir=None):
    protocol, results_df, fold_data, histories, dt = load_folds(data_dir)

    plt.rcParams.update({"font.size": 12, "axes.labelweight": "bold"})
    fig = plt.figure(figsize=(20, 8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1], hspace=.34, wspace=.32)
    axes = [fig.add_subplot(gs[0, j]) for j in range(4)]
    bottom = gs[1, :].subgridspec(1, 3, width_ratios=[1.35, 1.35, 1], wspace=.22)
    hist_ax = fig.add_subplot(bottom[0, 2])
    e_axes = [fig.add_subplot(bottom[0, 0])]
    e_axes.append(fig.add_subplot(bottom[0, 1], sharey=e_axes[0]))
    colors = plt.cm.tab10(np.linspace(0, 1, len(results_df)))
    bar_color = "#4C4D92"

    # A: composite accuracy = (event sensitivity + window specificity) / 2.
    if not results_df["has_seizure"].all():
        raise ValueError("Composite accuracy needs an event-sensitivity denominator for every recording.")
    metrics = pd.DataFrame({
        "F1": results_df["f1"],
        "Acc": (results_df["first_event_detected"].astype(float) + results_df["window_specificity"]) / 2,
        "Sen": results_df["window_sensitivity"],
        "Spe": results_df["window_specificity"],
        "Pre": results_df["precision"],
    })
    means, stds = metrics.mean(), metrics.std(ddof=1)
    ax = axes[0]
    ax.bar(np.arange(5), means, yerr=stds, color=bar_color, edgecolor="black", capsize=4)
    for j, (mean, std) in enumerate(zip(means, stds)):
        ax.text(j, mean + std + .022, f"{mean:.3f}", ha="center", fontweight="bold", fontsize=11)
    ax.set(xticks=np.arange(5), xticklabels=metrics.columns, ylabel="Score", ylim=(0, 1.18))

    # B: per-fold endpoint latency; missed folds are labelled, not drawn as zero.
    ax = axes[1]
    detected = results_df["first_event_detected"].astype(bool).to_numpy()
    delays = results_df["first_event_latency_s"].to_numpy(float)
    valid = detected & np.isfinite(delays) & (delays >= 0)
    x = np.arange(len(delays))
    ax.bar(x[valid], delays[valid], color=bar_color, edgecolor="black")
    for j in x:
        ax.text(j, delays[j] + .25 if valid[j] else .25,
                f"{delays[j]:.1f}s" if valid[j] else "Miss",
                ha="center", fontsize=10, fontweight="bold")
    mean_delay = delays[valid].mean()
    std_delay = delays[valid].std(ddof=1) if valid.sum() > 1 else float("nan")
    ax.axhline(mean_delay, color="red", ls="--", lw=1)
    ax.set(xticks=x, xticklabels=[f"F{int(k)+1}" for k in results_df.outer_test_index],
           ylabel="Delay (s)", ylim=(0, max(1, delays[valid].max() * 1.25)))
    ax.tick_params(axis="x", rotation=45)

    # C/D: training loss and activity per fold from the saved histories.
    for j, hist in enumerate(histories):
        epochs = hist["epoch"].to_numpy() + 1
        axes[2].plot(epochs, uniform_filter1d(hist["loss"].to_numpy(), size=5),
                     color=colors[j], alpha=.8, lw=2, label=f"F{j+1}")
        axes[3].plot(epochs, uniform_filter1d(hist["activity"].to_numpy(), size=5),
                     color=colors[j], alpha=.8, lw=2, label=f"F{j+1}")
    activities = np.stack([h["activity"].to_numpy() for h in histories])
    axes[3].plot(histories[0]["epoch"] + 1, activities.mean(axis=0),
                 color="black", ls="--", lw=2, alpha=.9, label="Mean")
    axes[2].set(xlabel="Epoch", ylabel="Loss", yscale="log")
    axes[3].set(xlabel="Epoch", ylabel="Activity")
    axes[2].legend(ncol=2, fontsize=10)
    axes[3].legend(ncol=2, fontsize=10, loc="lower right")

    # E1/E2: two held-out seizures, firing-rate traces with the seizure period shaded.
    size = max(1, int(round(SMOOTH_SECONDS / dt)))
    for panel, (ax, fold_number) in enumerate(zip(e_axes, DISPLAY_FOLDS), start=1):
        d = fold_data[fold_number - 1]
        time = d["decision_time_s"] / 60
        rates = d["rates"]
        ax.plot(time, rates[:, 1], color="red", alpha=.3, lw=.7, label="Seiz")
        ax.plot(time, rates[:, 0], color="blue", alpha=.3, lw=.7, label="Non-seiz")
        ax.plot(time, uniform_filter1d(rates[:, 1], size=size), color="firebrick", lw=3, label="Smoothed S")
        ax.plot(time, uniform_filter1d(rates[:, 0], size=size), color="navy", lw=3, label="Smoothed NS")
        labels = d["labels"].astype(bool)
        starts = np.flatnonzero(np.diff(np.r_[False, labels].astype(int)) == 1)
        stops = np.flatnonzero(np.diff(np.r_[labels, False].astype(int)) == -1)
        for j, (start, stop) in enumerate(zip(starts, stops)):
            ax.axvspan((d["decision_time_s"][start] - dt) / 60, d["decision_time_s"][stop] / 60,
                       color="red", alpha=.07, label="Seizure period" if j == 0 else None)
        ax.set(xlabel="Time (min)", ylim=(-.035, 1.035), xlim=(0, time[-1]))
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.legend(loc="center right", fontsize=10, framealpha=.9,
                  borderpad=.4, labelspacing=.25, handlelength=1.8)
        ax.text(.02, .94, f"E{panel}. Fold {fold_number}", transform=ax.transAxes,
                va="top", fontweight="bold", fontsize=12,
                bbox=dict(facecolor="white", alpha=.85, edgecolor="none"))
    e_axes[0].text(-.10, 1.025, "E.", transform=e_axes[0].transAxes, fontsize=18, fontweight="bold")
    e_axes[0].set_ylabel("Firing Rate")
    e_axes[1].set_ylabel("Firing Rate")
    e_axes[1].tick_params(labelleft=False)
    for letter, ax in zip("ABCD", axes):
        ax.text(-.16, 1.025, letter + ".", transform=ax.transAxes, fontsize=18, fontweight="bold")

    # F: cohort detection-latency distribution, multiband vs wideband SNN, detected events only.
    cohort = pd.read_csv(data_dir / "cohort_snn_latency.csv")

    def arm(mode):
        a = cohort.loc[cohort["model"].astype(str).str.strip().eq("SNN") &
                       cohort["mode"].astype(str).str.strip().eq(mode)].copy()
        if a.duplicated(["patient_id", "seizure_id"]).any():
            raise ValueError(f"Duplicate cohort folds for {mode}.")
        if len(a) != 100 or a["patient_id"].nunique() != 16:
            raise ValueError(f"Expected 100 {mode} SNN folds across 16 patients.")
        a["detected"] = pd.to_numeric(a["detected"], errors="raise")
        a["delay_s"] = pd.to_numeric(a["delay_s"], errors="raise")
        if not a["detected"].isin([0, 1]).all():
            raise ValueError(f"Invalid {mode} detection flags.")
        vals = a.loc[a["detected"].eq(1), "delay_s"].to_numpy()
        if not len(vals) or not np.isfinite(vals).all() or (vals < 0).any():
            raise ValueError(f"Invalid {mode} detected-event delays.")
        return a, vals

    mb, values = arm("bio")
    wb, wide_values = arm("wideband")

    # Cross-check ID09 fold delays against the per-fold run used in panels A-E.
    for row in results_df.itertuples():
        seizure = f"Sz{int(row.outer_test_index)+1}"
        matched = mb.loc[mb.patient_id.eq("ID09") & mb.seizure_id.eq(seizure)]
        if len(matched) != 1 or not np.isclose(matched.iloc[0].delay_s, row.first_event_latency_s, atol=1e-8):
            raise ValueError(f"ID09 {seizure}: cohort/run delay mismatch.")

    bins = np.arange(0, np.ceil(max(values.max(), wide_values.max())) + 1, 1.)
    hist_ax.hist(values, bins=bins, color="#0173B2", edgecolor="#0173B2",
                 linewidth=.4, alpha=.45, label=f"MB: {len(values)}/100 detected")
    hist_ax.hist(wide_values, bins=bins, histtype="step", color="#D55E00",
                 linewidth=1.8, label=f"WB: {len(wide_values)}/100 detected")
    hist_ax.axvline(np.median(values), color="#0173B2", ls="--", lw=1.4,
                    label=f"MB median: {np.median(values):.2f} s")
    hist_ax.axvline(np.median(wide_values), color="#D55E00", ls=":", lw=1.8,
                    label=f"WB median: {np.median(wide_values):.2f} s")
    hist_ax.legend(loc="upper right", fontsize=12, framealpha=.95)
    hist_ax.set(xlabel="Detection latency (s)", ylabel="Detected seizures", xlim=(0, bins[-1]))
    hist_ax.text(-.16, 1.025, "F.", transform=hist_ax.transAxes, fontsize=18, fontweight="bold")
    hist_ax.set_title("SNN: all 16 patients", fontsize=11, pad=8)
    hist_ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    for name, vals, folds in [("MB", values, mb), ("WB", wide_values, wb)]:
        print(f"{name}: {len(vals)}/{len(folds)} detected; median {np.median(vals):.2f} s; "
              f"pooled mean {vals.mean():.3f} s")
    print(f"ID09 detected {valid.sum()}/{len(valid)}; mean latency {mean_delay:.3f} s; "
          f"sample SD {std_delay:.3f} s")
    print("Selection mode:", protocol["selection_mode"])

    assert len(e_axes) == 2
    assert all(len(ax.lines) >= 4 for ax in e_axes), "Both E panels must contain four rate curves."
    assert not fig.legends, "Unexpected figure-level legend."

    fig.subplots_adjust(left=.055, right=.99, bottom=.09, top=.95)

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / "Fig5_ID09_causal_ABCDEF.png", dpi=300)
        fig.savefig(output_dir / "Fig5_ID09_causal_ABCDEF.svg")
        metrics.to_csv(output_dir / "Fig5_panel_A_per_fold.csv", index=False)
        pd.DataFrame({"mean": means, "sample_SD": stds}).to_csv(output_dir / "Fig5_panel_A_summary.csv")
        pd.concat([mb, wb]).to_csv(output_dir / "Fig5_panel_F_source_folds.csv", index=False)
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "figures")
    args = parser.parse_args()
    build_figure(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
