#!/usr/bin/env python3
"""
Comprehensive Delta Spike Rate (DSR) Analysis Pipeline
====================================================

IEEE-quality PDF outputs (vector PDFs):
- Patient_{id}_TotalDSR.pdf  : seizures × channels heatmap (Total DSR, your original method)
- Patient_{id}_BandwiseDSR.pdf : bands × channels heatmap (band-wise DSR, averaged over seizures)
Optionally:
- Patient_{id}_DSR_Heatmaps.pdf : 2-page PDF containing both panels

Notes for IEEE:
- Vector PDF (no raster heatmaps unless you force rasterization)
- Times font, editable text in Illustrator/Inkscape (pdf.fonttype=42)
- Figure sizes tuned for 1-column or 2-column widths
"""

import os
import json
import re
import argparse
from pathlib import Path
import random
import warnings
from typing import Tuple, List, Dict, Optional

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import seaborn as sns
from scipy.stats import ttest_ind, wilcoxon, shapiro, levene, mannwhitneyu

# Do not suppress data-loading or numerical warnings.

# -----------------------------
# IEEE / publication style
# -----------------------------
def set_ieee_plot_style(
    font_family: str = "Times New Roman",
    base_fontsize: int = 9,
):
    """
    Applies IEEE-friendly matplotlib settings.
    - PDF text is stored as TrueType (editable) rather than Type3.
    """
    mpl.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": font_family,
        "font.size": base_fontsize,
        "axes.titlesize": base_fontsize + 2,
        "axes.labelsize": base_fontsize + 1,
        "xtick.labelsize": base_fontsize,
        "ytick.labelsize": base_fontsize,
        "legend.fontsize": base_fontsize,
        "figure.dpi": 300,           # mostly irrelevant for vector; helps any text->raster fallback
        "savefig.dpi": 300,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    })

# -----------------------------
# Configuration (yours)
# -----------------------------
base_folder = Path("data/spike_tensors/causal")
RAW_SPIKE_FOLDER = "raw_encoder_outputs"

MODE = "bio"
TAU_STR = "0.02"
GAIN = 20

# Make results deterministic
random.seed(42)
np.random.seed(42)

patient_params = {
    3:  {"onset": 200, "window": 20, "inter": (0, 80), "inter_n": 2},
    5:  {"onset": 200, "window": 20, "inter": (0, 80), "inter_n": 2},
    6:  {"onset": 180, "window": 20, "inter": (0, 80), "inter_n": 2},
    7:  {"onset": 192, "window": 10, "inter": (0, 80), "inter_n": 2},
    8:  {"onset": 185, "window": 20, "inter": (0, 80), "inter_n": 2},
    9:  {"onset": 195, "window": 20, "inter": (0, 80), "inter_n": 2},
    10: {"onset": 180, "window": 10, "inter": (0, 80), "inter_n": 2},
    11: {"onset": 190, "window": 20, "inter": (0, 80), "inter_n": 2},
    13: {"onset": 190, "window": 20, "inter": (0, 80), "inter_n": 2},
    15: {"onset": 180, "window": 20, "inter": (0, 80), "inter_n": 2},
    16: {"onset": 185, "window": 20, "inter": (0, 80), "inter_n": 2},
}

band_labels = ["Delta", "Theta", "Alpha", "Beta", "Gamma", "High Gamma"]
num_bands = len(band_labels)

# Band weights (use whatever you intended; keeping all = 1.0 as in your pasted code)
band_weights = {i: 1.0 for i in range(num_bands)}

ground_truth = {
    10: "R", 6: "L", 16: "L", 3: "R", 5: "R", 8: "L", 9: "L",
    11: "R", 13: "R", 15: "L", 7: "R"
}

hemisphere_map_by_patient = {
    10: {i: ("R" if i < 57 else "L") for i in range(100)},
    6: {i: ("R" if (12 < i < 25) or (32 < i < 41) or (46 < i < 53) or (58 < i < 65) else "L") for i in range(64)},
    4: {i: "L" for i in range(62)},
    2: {i: "L" for i in range(42)},
    16: {i: ("R" if i > 30 else "L") for i in range(59)},
    7: {i: ("R" if i < 25 else "L") for i in range(36)},
    14: {i: "L" for i in range(74)},
    15: {i: ("R" if i < 11 or (20 < i < 25) or (30 < i < 37) or (42 < i < 49) or (54 < i < 58) else "L") for i in range(61)},
    13: {i: ("R" if i < 49 else "L") for i in range(92)},
    1: {i: "L" for i in range(47)},
    8: {i: ("R" if i < 15 else "L") for i in range(59)},
    5: {i: ("R" if i < 43 else "L") for i in range(54)},
    3: {i: ("R" if i < 76 else "L") for i in range(98)},
    12: {i: "L" for i in range(49)},
    9: {i: ("R" if i > 48 else "L") for i in range(56)},
    11: {i: ("R" if i < 11 or (20 < i < 27) or (32 < i < 39) or (44 < i < 51) or (56 < i < 61) else "L") for i in range(64)}
}

# -----------------------------
# Helpers
# -----------------------------
def style_heatmap_axis(ax, labels, rotation=90, step=1, fontsize=10, pad=2):
    idx = np.arange(0, len(labels), step)
    ax.set_xticks(idx + 0.5)
    ax.set_xticklabels([labels[i] for i in idx], fontsize=fontsize)
    plt.setp(ax.get_xticklabels(), rotation=rotation, ha="center", va="top")
    ax.tick_params(axis="x", which="both", labelsize=fontsize, pad=pad)

def compute_shared_range_for_patient(seizure_matrix_total: np.ndarray,
                                     seizure_matrix_multiband: np.ndarray,
                                     percentile: float = 95.0):
    """
    One shared vmin/vmax across both panels (nice for paper comparisons).
    """
    total_values = np.asarray(seizure_matrix_total).ravel()
    multiband_values = np.asarray(seizure_matrix_multiband).ravel()
    all_values = np.concatenate([total_values, multiband_values]) if total_values.size and multiband_values.size else (total_values if total_values.size else multiband_values)
    if all_values.size == 0:
        return -1.0, 1.0
    robust_max = np.percentile(np.abs(all_values), percentile)
    robust_max = float(robust_max) if robust_max > 0 else 1.0
    return -robust_max, robust_max

# -----------------------------
# Core analysis
# -----------------------------
def analyze_single_seizure(spikes, ids, params, num_channels, inter_windows, seizure_id):
    """Exact event-count DSR using channel-major global neuron IDs."""
    times, units = spikes, ids
    duration = float(params["window"])
    onset = float(params["onset"])
    if duration <= 0:
        raise ValueError("Analysis-window duration must be positive")
    def counts(start, end):
        lo, hi = np.searchsorted(times, [start, end], side="left")
        return np.bincount(units[lo:hi], minlength=num_channels*num_bands).reshape(num_channels, num_bands) / (end-start)
    ictal = counts(onset, onset+duration)
    inter = np.mean([counts(start, start+duration) for start in inter_windows], axis=0)
    multiband = ictal - inter
    weights = np.array([band_weights[b] for b in range(num_bands)], dtype=float)
    weighted = (multiband * weights).sum(axis=1) / weights.sum()
    delays = np.full(num_channels, duration)
    lo, hi = np.searchsorted(times, [onset, onset+duration], side="left")
    np.minimum.at(delays, units[lo:hi] // num_bands, times[lo:hi] - onset)
    time_bins = np.arange(0, duration, 1.0)
    temporal = np.zeros((num_channels, len(time_bins)))
    for i, start in enumerate(time_bins):
        stop = min(start+1.0, duration)
        temporal[:, i] = counts(onset+start, onset+stop).sum(axis=1) * (stop-start)
    return dict(seizure_id=seizure_id, total_dsr=multiband.mean(axis=1),
        multiband_dsr=multiband, weighted_dsr=weighted, onset_delays=delays,
        temporal_evolution=temporal, time_bins=time_bins)

def average_seizure_data(all_seizure_data):
    if not all_seizure_data:
        return None

    first = all_seizure_data[0]
    num_channels = len(first["total_dsr"])
    num_time_bins = len(first["time_bins"])

    avg_data = {
        "total_dsr": np.zeros(num_channels),
        "multiband_dsr": np.zeros((num_channels, num_bands)),
        "weighted_dsr": np.zeros(num_channels),
        "onset_delays": np.zeros(num_channels),
        "temporal_evolution": np.zeros((num_channels, num_time_bins)),
        "time_bins": first["time_bins"].copy()
    }

    for key in ["total_dsr", "multiband_dsr", "weighted_dsr", "onset_delays", "temporal_evolution"]:
        avg_data[key] = np.mean([d[key] for d in all_seizure_data], axis=0)

    return avg_data

def analyze_hemisphere_difference(left_values, right_values, metric_name):
    result = {}
    left_values = np.asarray(left_values, dtype=float)
    right_values = np.asarray(right_values, dtype=float)

    result["left_mean"] = float(np.mean(left_values)) if left_values.size else np.nan
    result["right_mean"] = float(np.mean(right_values)) if right_values.size else np.nan
    result["left_std"] = float(np.std(left_values)) if left_values.size else np.nan
    result["right_std"] = float(np.std(right_values)) if right_values.size else np.nan

    result["predicted"] = "R" if result["right_mean"] > result["left_mean"] else "L"

    # Statistical test
    try:
        if left_values.size >= 3 and right_values.size >= 3:
            _, p_norm_L = shapiro(left_values)
            _, p_norm_R = shapiro(right_values)
            normal = (p_norm_L > 0.05) and (p_norm_R > 0.05)

            if normal:
                _, p_var = levene(left_values, right_values)
                equal_var = p_var > 0.05
                stat, p_value = ttest_ind(left_values, right_values, equal_var=equal_var)
                test_used = "t-test" if equal_var else "Welch's t-test"
            else:
                stat, p_value = mannwhitneyu(left_values, right_values, alternative="two-sided")
                test_used = "Mann-Whitney U"
        elif left_values.size == right_values.size and left_values.size > 0:
            stat, p_value = wilcoxon(right_values, left_values)
            test_used = "Wilcoxon signed-rank"
        else:
            stat, p_value, test_used = 0.0, 1.0, "No test (insufficient data)"
    except Exception as e:
        stat, p_value, test_used = 0.0, 1.0, f"Test failed: {e}"

    result["statistic"] = float(stat)
    result["p_value"] = float(p_value)
    result["test_used"] = test_used
    result["significant"] = bool(p_value < 0.05)

    # Cohen's d (unpaired)
    try:
        pooled_std = np.sqrt(
            ((left_values.size - 1) * np.var(left_values, ddof=1) +
             (right_values.size - 1) * np.var(right_values, ddof=1)) /
            (left_values.size + right_values.size - 2)
        )
        result["cohens_d"] = float(abs(result["right_mean"] - result["left_mean"]) / pooled_std) if pooled_std > 0 else 0.0
    except Exception:
        result["cohens_d"] = 0.0

    return result

def perform_comprehensive_statistical_analysis(avg_data, left_indices, right_indices):
    results = {}

    left_total = avg_data["total_dsr"][left_indices]
    right_total = avg_data["total_dsr"][right_indices]
    results["total_dsr"] = analyze_hemisphere_difference(left_total, right_total, "Total DSR")

    left_weighted = avg_data["weighted_dsr"][left_indices]
    right_weighted = avg_data["weighted_dsr"][right_indices]
    results["weighted_dsr"] = analyze_hemisphere_difference(left_weighted, right_weighted, "Weighted DSR")

    results["band_analysis"] = {}
    for band_idx, band_name in enumerate(band_labels):
        left_band = avg_data["multiband_dsr"][left_indices, band_idx]
        right_band = avg_data["multiband_dsr"][right_indices, band_idx]
        results["band_analysis"][band_name] = analyze_hemisphere_difference(left_band, right_band, f"{band_name} Band")

    # Onset delay: earlier suggests origin, so invert comparison
    left_onset = avg_data["onset_delays"][left_indices]
    right_onset = avg_data["onset_delays"][right_indices]
    onset_result = analyze_hemisphere_difference(right_onset, left_onset, "Onset Delay")
    onset_result["interpretation"] = "Earlier onset suggests seizure origin"
    results["onset_delay"] = onset_result

    # Temporal total
    left_temporal_total = np.sum(avg_data["temporal_evolution"][left_indices], axis=1)
    right_temporal_total = np.sum(avg_data["temporal_evolution"][right_indices], axis=1)
    results["temporal_total"] = analyze_hemisphere_difference(left_temporal_total, right_temporal_total, "Temporal Activity")

    # Ensemble (simple confidence from p-values)
    primary_metrics = ["weighted_dsr", "total_dsr", "onset_delay"]
    votes, confidences = [], []

    for metric in primary_metrics:
        analysis = results.get(metric)
        if not analysis:
            continue
        vote = analysis["predicted"]
        p_val = analysis["p_value"]
        conf = 0.0 if (np.isnan(p_val) or p_val >= 1.0) else max(0.0, 1.0 - p_val)
        votes.append(vote)
        confidences.append(conf)

    vote_weights = {"L": 0.0, "R": 0.0}
    for v, c in zip(votes, confidences):
        vote_weights[v] += float(c)

    total_w = vote_weights["L"] + vote_weights["R"]
    if total_w > 0:
        predicted = "R" if vote_weights["R"] > vote_weights["L"] else "L"
        confidence_score = vote_weights[predicted] / total_w
    else:
        predicted = results["total_dsr"]["predicted"]
        confidence_score = 0.1

    results["ensemble"] = {
        "predicted": predicted,
        "confidence": float(confidence_score),
        "vote_weights": vote_weights
    }
    return results

def discover_causal_spike_files(patient_id):
    """Pair exact raw-event files; .pt tensors are binary occupancy, not rates."""
    root = Path(base_folder) / RAW_SPIKE_FOLDER
    if not root.is_dir():
        raise FileNotFoundError(f"Missing causal raw-event directory: {root}")
    pattern = re.compile(rf"ID{patient_id:02d}_Sz(\d+)_mode-{re.escape(MODE)}_spike-times\.npy$")
    pairs = {}
    for time_path in root.glob(f"ID{patient_id:02d}_Sz*_mode-{MODE}_spike-times.npy"):
        match = pattern.fullmatch(time_path.name)
        if not match:
            continue
        seizure_id = int(match.group(1))
        id_path = time_path.with_name(time_path.name.replace("_spike-times.npy", "_spike-ids.npy"))
        if not id_path.is_file():
            raise FileNotFoundError(f"Missing paired neuron IDs: {id_path}")
        if seizure_id in pairs:
            raise ValueError(f"Duplicate seizure files for ID{patient_id:02d}, Sz{seizure_id}")
        pairs[seizure_id] = (time_path, id_path)
    if not pairs:
        raise FileNotFoundError(f"No exact raw spike files for ID{patient_id:02d}, mode={MODE}, in {root}")
    return dict(sorted(pairs.items()))


def load_causal_spikes(time_path, id_path, num_channels):
    """Global unit = channel*6 + band; return memory-mapped exact raw events.

    Missing/silent units remain empty arrays; units are never inferred from max(ID).
    Exact event times are retained, without reconstructing events from binned tensors.
    """
    times = np.load(time_path, allow_pickle=False, mmap_mode="r")
    units = np.load(id_path, allow_pickle=False, mmap_mode="r")
    if times.ndim != 1 or units.ndim != 1 or times.shape != units.shape:
        raise ValueError(f"Incompatible time/ID arrays: {time_path}: {times.shape}, {units.shape}")
    if not np.issubdtype(units.dtype, np.integer):
        raise ValueError(f"Neuron IDs must be integers: {id_path}")
    if not np.isfinite(times).all() or (times.size and times.min() < 0):
        raise ValueError(f"Invalid spike times: {time_path}")
    if units.size and (units.min() < 0 or units.max() >= num_channels * num_bands):
        raise ValueError(f"Neuron IDs exceed expected {num_channels} channels x {num_bands} bands: {id_path}")
    for start in range(0, len(times), 1_000_000):
        part = times[max(0, start-1):start+1_000_000]
        if np.any(np.diff(part) < 0):
            raise ValueError(f"Raw events must be chronological: {time_path}")
    return times, units


def compute_comprehensive_dsr_for_patient(patient_id: int) -> Optional[Dict]:
    params = patient_params[patient_id]
    hemisphere_map = hemisphere_map_by_patient[patient_id]
    num_channels = len(hemisphere_map)
    pairs = discover_causal_spike_files(patient_id)
    seizure_ids = list(pairs)
    left_indices = [ch for ch in range(num_channels) if hemisphere_map[ch] == "L"]
    right_indices = [ch for ch in range(num_channels) if hemisphere_map[ch] == "R"]

    all_seizure_data = []
    seizure_matrix_total = []
    seizure_matrix_multiband = []

    # Deterministic interictal sampling per patient
    rng = random.Random(1000 + patient_id)

    for seizure_id in seizure_ids:
        time_path, id_path = pairs[seizure_id]
        spikes, ids = load_causal_spikes(time_path, id_path, num_channels)
        inter_starts = list(range(params["inter"][0], params["inter"][1] - params["window"]))
        if len(inter_starts) < params["inter_n"]:
            continue
        inter_windows = rng.sample(inter_starts, params["inter_n"])

        seizure_data = analyze_single_seizure(spikes, ids, params, num_channels, inter_windows, seizure_id)
        if seizure_data is None:
            continue

        all_seizure_data.append(seizure_data)

        sorted_indices = left_indices + right_indices
        seizure_matrix_total.append(seizure_data["total_dsr"][sorted_indices])
        seizure_matrix_multiband.append(seizure_data["multiband_dsr"][sorted_indices])

    if not all_seizure_data:
        return None

    avg_data = average_seizure_data(all_seizure_data)
    stats_results = perform_comprehensive_statistical_analysis(avg_data, left_indices, right_indices)

    return {
        "patient_id": patient_id,
        "seizure_ids": [d["seizure_id"] for d in all_seizure_data],
        "seizure_matrix_total": np.asarray(seizure_matrix_total),
        "seizure_matrix_multiband": np.asarray(seizure_matrix_multiband),
        "avg_data": avg_data,
        "stats_results": stats_results,
        "left_indices": left_indices,
        "right_indices": right_indices,
        "hemisphere_map": hemisphere_map
    }

# -----------------------------
# Figure builders (separate panels)
# -----------------------------
def create_total_dsr_heatmap_figure(patient_data: Dict,
                                   vmin: float,
                                   vmax: float,
                                   cmap: str = "viridis",
                                   ieee_width: str = "two-column"):
    """
    Total DSR: rows=seizures, cols=channels.
    """
    patient_id = patient_data["patient_id"]
    seizure_matrix_total = patient_data["seizure_matrix_total"]
    left_indices = patient_data["left_indices"]
    right_indices = patient_data["right_indices"]
    seizure_ids = patient_data["seizure_ids"]

    sorted_labels = ([f"L{i+1}" for i in range(len(left_indices))] +
                     [f"R{i+1}" for i in range(len(right_indices))])

    df_total = pd.DataFrame(
        seizure_matrix_total,
        columns=sorted_labels,
        index=seizure_ids[:len(seizure_matrix_total)]
    )

    # IEEE sizes (inches)
    if ieee_width == "one-column":
        fig_w, fig_h = 3.5, 2.4
        tick_step = max(1, len(sorted_labels)//12)
    else:
        fig_w, fig_h = 7.16, 3.0
        tick_step = max(1, len(sorted_labels)//24)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sns.heatmap(
        df_total, cmap=cmap, center=0, ax=ax,
        vmin=vmin, vmax=vmax,
        linewidths=0.15, linecolor="0.35",
        cbar=True,
        cbar_kws={"label": "ΔSpikes/sec", "shrink": 0.95, "pad": 0.02}
    )

    style_heatmap_axis(ax, sorted_labels, rotation=90, step=tick_step, fontsize=9 if ieee_width=="one-column" else 10, pad=1)
    ax.axvline(x=len(left_indices), color="black", linewidth=1.6, linestyle="--")
    ax.set_xlabel("Channels (L → R)", fontsize=12)
    ax.set_ylabel("Seizure ID", fontsize=12)
    #ax.set_title(f"Patient {patient_id}: Total DSR")

    fig.tight_layout()
    return fig

def create_multiband_dsr_heatmap_figure(patient_data: Dict,
                                       vmin: float,
                                       vmax: float,
                                       cmap: str = "viridis",
                                       ieee_width: str = "two-column"):
    """
    Band-wise DSR: rows=bands, cols=channels. Data are averaged across seizures.
    """
    patient_id = patient_data["patient_id"]
    seizure_matrix_multiband = patient_data["seizure_matrix_multiband"]
    left_indices = patient_data["left_indices"]
    right_indices = patient_data["right_indices"]

    sorted_labels = ([f"L{i+1}" for i in range(len(left_indices))] +
                     [f"R{i+1}" for i in range(len(right_indices))])

    avg_multiband = np.mean(seizure_matrix_multiband, axis=0)  # (channels, bands)

    band_ticks = [r"$\delta$", r"$\theta$", r"$\alpha$", r"$\beta$", r"$\gamma$", r"$H\gamma$"]
    df_multiband = pd.DataFrame(avg_multiband.T, index=band_ticks, columns=sorted_labels)

    if ieee_width == "one-column":
        fig_w, fig_h = 3.5, 2.0
        tick_step = max(1, len(sorted_labels)//12)
    else:
        fig_w, fig_h = 7.16, 2.4
        tick_step = max(1, len(sorted_labels)//24)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sns.heatmap(
        df_multiband, cmap=cmap, center=0, ax=ax,
        vmin=vmin, vmax=vmax,
        linewidths=0.15, linecolor="0.35",
        cbar=True,
        cbar_kws={"label": "ΔSpikes/sec", "shrink": 0.95, "pad": 0.02}
    )

    style_heatmap_axis(ax, sorted_labels, rotation=90, step=tick_step, fontsize=9 if ieee_width=="one-column" else 10, pad=1)
    ax.axvline(x=len(left_indices), color="black", linewidth=1.6, linestyle="--")
    plt.setp(ax.get_yticklabels(), rotation=0)
    ax.set_xlabel("Channels (L → R)", fontsize=12)
    ax.set_ylabel("Frequency band", fontsize=12)
    #ax.set_title(f"Patient {patient_id}: Band-wise DSR (avg across seizures)")

    fig.tight_layout()
    return fig

# -----------------------------
# Runner
# -----------------------------
def analyze_all_patients_comprehensive(
    output_dir: str = "DSR_PDF_Output",
    cmap: str = "viridis",
    ieee_width: str = "two-column",
    shared_scale_percentile: float = 95.0,
    save_combined_2page_pdf: bool = True,
    save_separate_pdfs: bool = True
):
    os.makedirs(output_dir, exist_ok=True)

    all_results = []

    print("COMPREHENSIVE DSR ANALYSIS PIPELINE")
    print("=" * 80)

    for patient_id in patient_params.keys():
        print(f"\nProcessing Patient {patient_id}...")

        patient_data = compute_comprehensive_dsr_for_patient(patient_id)
        if patient_data is None:
            print(f"No data available for Patient {patient_id}")
            continue

        # Shared vmin/vmax across both panels for THIS patient (paper-friendly)
        vmin, vmax = compute_shared_range_for_patient(
            patient_data["seizure_matrix_total"],
            patient_data["seizure_matrix_multiband"],
            percentile=shared_scale_percentile
        )

        # Build figures
        fig_total = create_total_dsr_heatmap_figure(patient_data, vmin=vmin, vmax=vmax, cmap=cmap, ieee_width=ieee_width)
        fig_band  = create_multiband_dsr_heatmap_figure(patient_data, vmin=vmin, vmax=vmax, cmap=cmap, ieee_width=ieee_width)

        # Save
        if save_separate_pdfs:
            out_total = os.path.join(output_dir, f"Patient_{patient_id}_TotalDSR.pdf")
            out_band  = os.path.join(output_dir, f"Patient_{patient_id}_BandwiseDSR.pdf")
            fig_total.savefig(out_total, format="pdf", bbox_inches="tight")
            fig_band.savefig(out_band, format="pdf", bbox_inches="tight")
            print(f"Saved: {out_total}")
            print(f"Saved: {out_band}")

        if save_combined_2page_pdf:
            out_2page = os.path.join(output_dir, f"Patient_{patient_id}_DSR_Heatmaps.pdf")
            with PdfPages(out_2page) as pdf:
                pdf.savefig(fig_total, bbox_inches="tight")
                pdf.savefig(fig_band, bbox_inches="tight")
            print(f"Saved (2-page): {out_2page}")

        plt.close(fig_total)
        plt.close(fig_band)

        # Store summary results
        ensemble = patient_data["stats_results"]["ensemble"]
        gt = ground_truth.get(patient_id, "Unknown")
        all_results.append({
            "patient_id": patient_id,
            "ground_truth": gt,
            "predicted": ensemble["predicted"],
            "confidence": ensemble["confidence"],
            "correct": (ensemble["predicted"] == gt),
            "total_dsr_pred": patient_data["stats_results"]["total_dsr"]["predicted"],
            "total_dsr_p": patient_data["stats_results"]["total_dsr"]["p_value"],
            "weighted_dsr_pred": patient_data["stats_results"]["weighted_dsr"]["predicted"],
            "weighted_dsr_p": patient_data["stats_results"]["weighted_dsr"]["p_value"],
            "onset_delay_pred": patient_data["stats_results"]["onset_delay"]["predicted"],
            "onset_delay_p": patient_data["stats_results"]["onset_delay"]["p_value"],
        })

        print(f"GT={gt} | Ensemble={ensemble['predicted']} (conf={ensemble['confidence']:.3f}) | {'CORRECT' if ensemble['predicted']==gt else 'WRONG'}")

    if not all_results:
        print("\n No valid results obtained.")
        return None

    # Cohort summary CSV (optional)
    df = pd.DataFrame(all_results)
    csv_path = os.path.join(output_dir, "Legacy_Exploratory_DSR_Statistics.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved cohort results CSV: {csv_path}")

    # Print quick performance summary
    total_patients = len(df)
    ensemble_acc = float(df["correct"].mean())
    print("\n" + "=" * 80)
    print("COHORT SUMMARY")
    print(f"Patients: {total_patients}")
    print(f"Ensemble accuracy: {ensemble_acc*100:.1f}%")
    print(f"Average confidence: {float(df['confidence'].mean()):.3f}")

    return {"summary_df": df, "output_dir": output_dir}

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Heatmaps from exact causal encoder events.")
    parser.add_argument("--base-folder", type=Path, default=base_folder)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results" / "heatmaps")
    parser.add_argument("--patients", type=int, nargs="+", default=list(patient_params))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    base_folder = args.base_folder.resolve()
    unknown = set(args.patients) - set(patient_params)
    if unknown:
        parser.error(f"No analysis configuration for patients: {sorted(unknown)}")
    patient_params = {pid: patient_params[pid] for pid in args.patients}
    manifest = []
    for pid in patient_params:
        pairs = discover_causal_spike_files(pid)
        for sz, (times_path, ids_path) in pairs.items():
            manifest.append(dict(patient=pid, seizure=sz, spike_times=str(times_path), spike_ids=str(ids_path)))
        print(f"ID{pid:02d}: {len(pairs)} paired raw-event files", flush=True)
    if args.validate_only:
        print(f"Validated {len(manifest)} file pairs; no figures written.")
        raise SystemExit(0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = base_folder / "metadata.json"
    metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    provenance = dict(base_folder=str(base_folder), mode=MODE,
        raw_event_layout="unit = channel * 6 + band; time in seconds",
        patient_params=patient_params, source_metadata=metadata, input_files=manifest,
        notes=["Patient windows and interictal sampling retained from the supplied script.",
               "Legacy exploratory statistics/ensemble are not the primary mixed-effects model.",
               "Fixed gain and tau are not encoded in raw-event filenames; consult source metadata."])
    (args.output_dir / "heatmap_provenance.json").write_text(json.dumps(provenance, indent=2))
    print("Source normalization:", metadata.get("normalization", "not specified"), flush=True)
    print("NOTE: retained exploratory tests are not the primary mixed-effects inference.")
    # Apply IEEE plotting defaults once
    set_ieee_plot_style(font_family="Times New Roman", base_fontsize=9)

    # Run
    results = analyze_all_patients_comprehensive(
        output_dir=str(args.output_dir),
        cmap="viridis",                 # perceptually uniform; works well in print
        ieee_width="two-column",        # "one-column" or "two-column"
        shared_scale_percentile=95.0,   # robust shared scale per patient
        save_combined_2page_pdf=True,
        save_separate_pdfs=True
    )

    if results:
        print("\nDone. PDFs are in:", results["output_dir"])
