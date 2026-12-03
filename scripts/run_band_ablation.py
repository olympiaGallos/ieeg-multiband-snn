"""
Band-ablation pipeline for the saved binned spike tensors.

This script DOES NOT re-encode the raw EEG. It loads the already saved
multiband tensors produced for `bio` or `fixed`, selects the requested
channel-band columns, retrains the same patient-specific LOSO SNN, and saves
fold-level and summary results.

Expected saved files in `spike_dir`:
    ID09_..._mode-bio_spikes.pt
    ID09_..._mode-bio_labels.pt

Expected tensor shapes:
    spikes: [n_bins, n_channels * 6]
    labels: [n_bins]

Default feature order:
    channel-major / band-interleaved
    [ch0_delta, ch0_theta, ..., ch0_high_gamma,
     ch1_delta, ch1_theta, ..., ch1_high_gamma, ...]

This is the ordering implied by the previous `j % n_bands` grouping code.
Change FEATURE_LAYOUT only if the saved tensors use a different order.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import LeaveOneOut
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import snntorch as snn
import snntorch.surrogate as surrogate


# -----------------------------------------------------------------------------
# Reproducibility and global configuration
# -----------------------------------------------------------------------------
SEED = 42
BIN_SIZE_S = 0.1
WINDOW_SIZE = 30
STRIDE = 1
BATCH_SIZE = 256
EPOCHS = 60
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

BAND_ORDER: Tuple[str, ...] = (
    "Delta",
    "Theta",
    "Alpha",
    "Beta",
    "Gamma",
    "High Gamma",
)

# Saved feature layout. Supported values:
#   "channel_major": ch0_all_bands, ch1_all_bands, ...
#   "band_major":    all_channels_delta, all_channels_theta, ...
FEATURE_LAYOUT = "channel_major"

LOW_BANDS: Tuple[str, ...] = ("Delta", "Theta", "Alpha", "Beta")
HIGH_BANDS: Tuple[str, ...] = ("Gamma", "High Gamma")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class AblationConfig:
    name: str
    label: str
    bands: Tuple[str, ...]


FULL_BANDS = tuple(BAND_ORDER)

ABLATIONS: Dict[str, AblationConfig] = {
    "full": AblationConfig("full", "Full multiband", FULL_BANDS),
    "without_delta": AblationConfig(
        "without_delta", "Without Delta", tuple(b for b in BAND_ORDER if b != "Delta")
    ),
    "without_theta": AblationConfig(
        "without_theta", "Without Theta", tuple(b for b in BAND_ORDER if b != "Theta")
    ),
    "without_alpha": AblationConfig(
        "without_alpha", "Without Alpha", tuple(b for b in BAND_ORDER if b != "Alpha")
    ),
    "without_beta": AblationConfig(
        "without_beta", "Without Beta", tuple(b for b in BAND_ORDER if b != "Beta")
    ),
    "without_gamma": AblationConfig(
        "without_gamma", "Without Gamma", tuple(b for b in BAND_ORDER if b != "Gamma")
    ),
    "without_high_gamma": AblationConfig(
        "without_high_gamma",
        "Without High Gamma",
        tuple(b for b in BAND_ORDER if b != "High Gamma"),
    ),
    "low_frequency": AblationConfig(
        "low_frequency", "Low frequency (Delta-Beta)", LOW_BANDS
    ),
    "high_frequency": AblationConfig(
        "high_frequency", "High frequency (Gamma-High Gamma)", HIGH_BANDS
    ),
    "wideband_baseline": AblationConfig(
        "wideband_baseline", "Wideband baseline", ("Wideband",)
    ),
}

# Default experiment matrix:
# - Bio: full, every leave-one-band-out condition, low-only, high-only
# - Fixed: full, low-only, high-only
# - Wideband: saved wideband baseline, trained with the same LOSO decoder protocol
DEFAULT_EXPERIMENTS: Dict[str, Tuple[str, ...]] = {
    "bio": (
        "full",
        "without_delta",
        "without_theta",
        "without_alpha",
        "without_beta",
        "without_gamma",
        "without_high_gamma",
        "low_frequency",
        "high_frequency",
    ),
    "fixed": ("full", "low_frequency", "high_frequency"),
    "wideband": ("wideband_baseline",),
}


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def natural_key(path_or_name: str) -> List[object]:
    """Natural-sort helper so Sz2 appears before Sz10."""
    text = os.path.basename(path_or_name)
    return [int(token) if token.isdigit() else token.lower() for token in re.split(r"(\d+)", text)]


def safe_torch_load(path: str | Path) -> torch.Tensor:
    """Load a tensor on CPU while remaining compatible with older PyTorch."""
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        obj = torch.load(path, map_location="cpu")

    if not isinstance(obj, torch.Tensor):
        obj = torch.as_tensor(obj)
    return obj


def infer_seizure_id(filename: str, fallback_index: int) -> str:
    """Extract a readable seizure/run identifier when possible."""
    patterns = [r"Sz(\d+)", r"sz(\d+)", r"seizure[_-]?(\d+)", r"run[_-]?(\d+)"]
    for pattern in patterns:
        match = re.search(pattern, filename)
        if match:
            return match.group(1)
    return str(fallback_index + 1)


# -----------------------------------------------------------------------------
# Loading saved encoded tensors
# -----------------------------------------------------------------------------
def load_patient_mode_data(
    spike_dir: str | Path,
    patient_id: str,
    mode: str,
) -> List[Dict[str, object]]:
    """
    Load all saved binned spike tensors for one patient and encoding mode.

    Returns a list of dictionaries, one per seizure/recording:
        {
            "spikes": FloatTensor [T, D],
            "labels": LongTensor [T],
            "spike_file": str,
            "label_file": str,
            "seizure_id": str,
        }
    """
    spike_dir = Path(spike_dir)
    if not spike_dir.exists():
        raise FileNotFoundError(f"Spike directory does not exist: {spike_dir}")

    spike_files = sorted(
        [
            p
            for p in spike_dir.iterdir()
            if p.is_file()
            and p.name.startswith(patient_id)
            and f"_mode-{mode}_spikes.pt" in p.name
        ],
        key=lambda p: natural_key(p.name),
    )

    print(f"Found {len(spike_files)} recordings for {patient_id}, mode={mode}")
    if not spike_files:
        return []

    recordings: List[Dict[str, object]] = []
    for idx, spike_path in enumerate(spike_files):
        label_path = spike_path.with_name(spike_path.name.replace("_spikes.pt", "_labels.pt"))
        if not label_path.exists():
            print(f"Skipping {spike_path.name}: missing {label_path.name}")
            continue

        spikes = safe_torch_load(spike_path).to(dtype=torch.float32)
        labels = safe_torch_load(label_path).reshape(-1).to(dtype=torch.long)

        if spikes.ndim != 2:
            raise ValueError(
                f"Expected [T, D] spikes in {spike_path.name}, got {tuple(spikes.shape)}"
            )
        if labels.ndim != 1:
            raise ValueError(
                f"Expected [T] labels in {label_path.name}, got {tuple(labels.shape)}"
            )
        if spikes.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Length mismatch for {spike_path.name}: spikes={spikes.shape[0]}, "
                f"labels={labels.shape[0]}"
            )
        # Only multiband tensors must contain six channel-band features per channel.
        # Wideband tensors contain one feature per channel and therefore must not be
        # subjected to the divisibility-by-six check.
        if mode in {"bio", "fixed"} and spikes.shape[1] % len(BAND_ORDER) != 0:
            raise ValueError(
                f"Feature dimension {spikes.shape[1]} is not divisible by "
                f"{len(BAND_ORDER)} bands. Check BAND_ORDER or FEATURE_LAYOUT."
            )

        recordings.append(
            {
                "spikes": spikes,
                "labels": labels,
                "spike_file": spike_path.name,
                "label_file": label_path.name,
                "seizure_id": infer_seizure_id(spike_path.name, idx),
            }
        )

    # All seizures for one patient/mode should have the same feature dimension.
    dims = {int(rec["spikes"].shape[1]) for rec in recordings}
    if len(dims) > 1:
        raise ValueError(f"Inconsistent input dimensions across recordings: {sorted(dims)}")

    return recordings


# -----------------------------------------------------------------------------
# Band selection from already saved multiband tensors
# -----------------------------------------------------------------------------
def get_band_column_indices(
    input_dim: int,
    selected_bands: Sequence[str],
    band_order: Sequence[str] = BAND_ORDER,
    layout: str = FEATURE_LAYOUT,
) -> np.ndarray:
    """
    Return the feature columns corresponding to selected EEG bands.

    channel_major layout:
        [ch0_b0, ch0_b1, ..., ch1_b0, ch1_b1, ...]

    band_major layout:
        [b0_ch0, b0_ch1, ..., b1_ch0, b1_ch1, ...]
    """
    n_bands = len(band_order)
    if input_dim % n_bands != 0:
        raise ValueError(
            f"input_dim={input_dim} is not divisible by n_bands={n_bands}."
        )

    unknown = sorted(set(selected_bands) - set(band_order))
    if unknown:
        raise ValueError(f"Unknown bands: {unknown}. Known bands: {list(band_order)}")

    n_channels = input_dim // n_bands
    selected_band_indices = [band_order.index(name) for name in selected_bands]

    columns: List[int] = []
    if layout == "channel_major":
        for channel_idx in range(n_channels):
            base = channel_idx * n_bands
            for band_idx in selected_band_indices:
                columns.append(base + band_idx)
    elif layout == "band_major":
        for band_idx in selected_band_indices:
            base = band_idx * n_channels
            for channel_idx in range(n_channels):
                columns.append(base + channel_idx)
    else:
        raise ValueError(
            f"Unsupported FEATURE_LAYOUT={layout!r}; use 'channel_major' or 'band_major'."
        )

    return np.asarray(columns, dtype=np.int64)


def select_bands_from_tensor(
    data: torch.Tensor,
    selected_bands: Sequence[str],
) -> Tuple[torch.Tensor, np.ndarray]:
    """Select requested band columns from one [T, D] saved tensor."""
    if data.ndim != 2:
        raise ValueError(f"Expected [T, D], got {tuple(data.shape)}")

    columns = get_band_column_indices(data.shape[1], selected_bands)
    selected = data[:, torch.as_tensor(columns, dtype=torch.long)]
    return selected.contiguous(), columns


def apply_ablation_to_recordings(
    recordings: Sequence[Dict[str, object]],
    config: AblationConfig,
) -> List[Dict[str, object]]:
    """Return copies of recording metadata with only selected bands retained."""
    selected_recordings: List[Dict[str, object]] = []

    for rec in recordings:
        selected_spikes, columns = select_bands_from_tensor(rec["spikes"], config.bands)
        new_rec = dict(rec)
        new_rec["spikes"] = selected_spikes
        new_rec["selected_columns"] = columns
        selected_recordings.append(new_rec)

    return selected_recordings


def validate_band_selection(
    original: torch.Tensor,
    selected: torch.Tensor,
    selected_bands: Sequence[str],
) -> None:
    """Basic dimensional checks before expensive training."""
    n_channels = original.shape[1] // len(BAND_ORDER)
    expected_dim = n_channels * len(selected_bands)
    if selected.shape[1] != expected_dim:
        raise AssertionError(
            f"Band selection produced D={selected.shape[1]}, expected {expected_dim}."
        )


# -----------------------------------------------------------------------------
# Dataset and model: matched to the existing pipeline
# -----------------------------------------------------------------------------
class WindowedSpikeDataset(Dataset):
    """Create causal windows; each target is the label at the final window bin."""

    def __init__(
        self,
        data: torch.Tensor,
        labels: torch.Tensor,
        window: int = WINDOW_SIZE,
        stride: int = STRIDE,
    ) -> None:
        if data.ndim != 2:
            raise ValueError(f"data must be [T, D], got {tuple(data.shape)}")
        if labels.ndim != 1:
            raise ValueError(f"labels must be [T], got {tuple(labels.shape)}")
        if data.shape[0] != labels.shape[0]:
            raise ValueError("data and labels must have equal length")
        if window <= 0 or stride <= 0:
            raise ValueError("window and stride must be positive")
        if data.shape[0] < window:
            raise ValueError(
                f"Recording length {data.shape[0]} is shorter than window={window}."
            )

        self.data = data.to(dtype=torch.float32)
        self.labels = labels.to(dtype=torch.long)
        self.window = int(window)
        self.stride = int(stride)
        self.starts = list(range(0, data.shape[0] - window + 1, stride))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = self.starts[idx]
        end = start + self.window
        return self.data[start:end], self.labels[end - 1]

    def endpoint_bins(self) -> np.ndarray:
        """Original recording-bin index represented by each window prediction."""
        return np.asarray([start + self.window - 1 for start in self.starts], dtype=np.int64)


class SpikeSNN(nn.Module):
    """Same compact SNN architecture used in the existing analysis."""

    def __init__(self, input_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(1, input_dim // 2)

        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)

        self.bn_input = nn.BatchNorm1d(self.input_dim)
        self.fc1 = nn.Linear(self.input_dim, self.hidden_dim)
        self.lif1 = snn.Leaky(beta=0.9, spike_grad=surrogate.atan())
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(self.hidden_dim, 2)
        self.lif_out = snn.Leaky(
            beta=0.9,
            spike_grad=surrogate.fast_sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        batch_size, n_steps, _ = x.shape
        mem1 = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        mem_out = torch.zeros(batch_size, 2, device=x.device)

        output_spikes: List[torch.Tensor] = []
        for time_idx in range(n_steps):
            xt = self.bn_input(x[:, time_idx])
            current1 = self.fc1(xt)
            spk1, mem1 = self.lif1(current1, mem1)
            spk1 = self.dropout(spk1)
            spk2, mem_out = self.lif_out(self.fc2(spk1), mem_out)
            output_spikes.append(spk2)

        return torch.stack(output_spikes, dim=1)


def competing_rate_penalty(rates: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.sum(rates, dim=1) - torch.max(rates, dim=1).values)


def train_model(
    model: SpikeSNN,
    train_loader: DataLoader,
    epochs: int,
    fold_idx: int,
) -> Dict[str, List[float]]:
    """
    Train with the same loss formulation as the existing principal pipeline.

    Important: the original activity term is intentionally preserved for strict
    comparability with the existing bio/fixed/wideband results. Do not change
    it only for the ablations unless all reference models are retrained too.
    """
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    criterion = nn.CrossEntropyLoss()

    traces = {
        "total_loss": [],
        "ce_loss": [],
        "comp_loss": [],
        "reg_loss": [],
        "spike_activity": [],
        "gradient_norm": [],
    }

    model.train()
    for _ in tqdm(range(epochs), desc=f"Training fold {fold_idx + 1}", leave=False):
        epoch_totals = {key: 0.0 for key in traces}
        n_batches = 0

        for xb, yb in train_loader:
            xb = xb.to(DEVICE, dtype=torch.float32)
            yb = yb.to(DEVICE, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            output_spikes = model(xb)
            rates = output_spikes.mean(dim=1)

            ce_loss = criterion(rates, yb)
            comp_loss = 0.01 * competing_rate_penalty(rates)
            spike_activity = output_spikes.mean()
            reg_loss = 0.001 * (1.0 - spike_activity).pow(2)
            loss = ce_loss + comp_loss + reg_loss

            loss.backward()

            grad_sq_sum = 0.0
            for parameter in model.parameters():
                if parameter.grad is not None:
                    grad_sq_sum += parameter.grad.detach().norm(2).item() ** 2
            gradient_norm = grad_sq_sum ** 0.5

            optimizer.step()

            epoch_totals["total_loss"] += float(loss.item())
            epoch_totals["ce_loss"] += float(ce_loss.item())
            epoch_totals["comp_loss"] += float(comp_loss.item())
            epoch_totals["reg_loss"] += float(reg_loss.item())
            epoch_totals["spike_activity"] += float(spike_activity.item())
            epoch_totals["gradient_norm"] += float(gradient_norm)
            n_batches += 1

        if n_batches == 0:
            raise RuntimeError("Training DataLoader produced zero batches.")

        for key in traces:
            traces[key].append(epoch_totals[key] / n_batches)

    return traces


# -----------------------------------------------------------------------------
# Evaluation and correctly aligned latency
# -----------------------------------------------------------------------------
def evaluate_model(
    model: SpikeSNN,
    test_loader: DataLoader,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_spikes: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []

    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(DEVICE, dtype=torch.float32)
            output_spikes = model(xb).cpu()
            all_spikes.append(output_spikes)
            all_labels.append(yb.cpu().reshape(-1))

    spikes = torch.cat(all_spikes, dim=0)
    labels = torch.cat(all_labels, dim=0).to(dtype=torch.long)
    rates = spikes.mean(dim=1)
    predictions = torch.argmax(rates, dim=1)

    return (
        spikes.numpy(),
        rates.numpy(),
        labels.numpy(),
        predictions.numpy(),
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    bin_size_s: float = BIN_SIZE_S,
) -> Dict[str, float | int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    duration_minutes = len(y_true) * bin_size_s / 60.0

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_alarm_rate_min": float(fp / duration_minutes)
        if duration_minutes > 0
        else np.nan,
        "false_discovery_rate": float(fp / (fp + tp)) if (fp + tp) > 0 else np.nan,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def find_first_onset_bin(original_labels: torch.Tensor) -> int | None:
    labels = original_labels.detach().cpu().numpy().astype(int).reshape(-1)
    transitions = np.where((labels[1:] == 1) & (labels[:-1] == 0))[0] + 1
    if transitions.size > 0:
        return int(transitions[0])
    # Fallback if the recording begins in class 1.
    positives = np.where(labels == 1)[0]
    return int(positives[0]) if positives.size > 0 else None


def compute_detection_delay_aligned(
    original_labels: torch.Tensor,
    predictions: np.ndarray,
    endpoint_bins: np.ndarray,
    bin_size_s: float = BIN_SIZE_S,
) -> Tuple[float, int]:
    """
    Compute delay using each window's endpoint in the original recording.

    Returns:
        delay_s: NaN when no post-onset detection exists.
        detected: 1 if detected, otherwise 0.
    """
    onset_bin = find_first_onset_bin(original_labels)
    if onset_bin is None:
        return np.nan, 0

    post_onset_mask = endpoint_bins >= onset_bin
    positive_mask = predictions == 1
    candidate_indices = np.where(post_onset_mask & positive_mask)[0]

    if candidate_indices.size == 0:
        return np.nan, 0

    first_prediction_idx = int(candidate_indices[0])
    detection_bin = int(endpoint_bins[first_prediction_idx])
    delay_s = max(0.0, (detection_bin - onset_bin) * bin_size_s)
    return float(delay_s), 1


def compute_early_prediction_aligned(
    original_labels: torch.Tensor,
    predictions: np.ndarray,
    endpoint_bins: np.ndarray,
    max_early_s: float = 30.0,
    bin_size_s: float = BIN_SIZE_S,
) -> float:
    onset_bin = find_first_onset_bin(original_labels)
    if onset_bin is None:
        return 0.0

    earliest_allowed_bin = onset_bin - int(round(max_early_s / bin_size_s))
    valid = (
        (endpoint_bins >= earliest_allowed_bin)
        & (endpoint_bins < onset_bin)
        & (predictions == 1)
    )
    indices = np.where(valid)[0]
    if indices.size == 0:
        return 0.0

    detection_bin = int(endpoint_bins[int(indices[0])])
    return float((onset_bin - detection_bin) * bin_size_s)


# -----------------------------------------------------------------------------
# Resource summary
# -----------------------------------------------------------------------------
def model_resource_summary(model: SpikeSNN, timesteps: int) -> Dict[str, float | int]:
    input_dim = model.fc1.in_features
    hidden_dim = model.fc1.out_features
    output_dim = model.fc2.out_features

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    macs_per_step = input_dim * hidden_dim + hidden_dim * output_dim
    total_macs = macs_per_step * timesteps

    param_kb = total_params * 4 / 1024
    state_kb = (hidden_dim + output_dim) * 4 / 1024

    return {
        "params": int(total_params),
        "param_memory_kb": float(param_kb),
        "state_memory_kb": float(state_kb),
        "total_memory_kb": float(param_kb + state_kb),
        "macs_per_window": int(total_macs),
    }


# -----------------------------------------------------------------------------
# One patient / one mode / one ablation
# -----------------------------------------------------------------------------
def run_patient_ablation(
    patient_id: str,
    mode: str,
    ablation_name: str,
    spike_dir: str | Path,
    output_dir: str | Path,
    window_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
    batch_size: int = BATCH_SIZE,
    epochs: int = EPOCHS,
    save_predictions: bool = True,
    save_models: bool = True,
) -> pd.DataFrame:
    if mode not in {"bio", "fixed", "wideband"}:
        raise ValueError("mode must be one of: 'bio', 'fixed', or 'wideband'.")
    if ablation_name not in ABLATIONS:
        raise ValueError(
            f"Unknown ablation={ablation_name!r}. Choose from {sorted(ABLATIONS)}"
        )

    if mode == "wideband" and ablation_name != "wideband_baseline":
        raise ValueError(
            "The wideband mode only supports ablation_name='wideband_baseline'."
        )
    if mode in {"bio", "fixed"} and ablation_name == "wideband_baseline":
        raise ValueError(
            "wideband_baseline must be run with mode='wideband'."
        )

    config = ABLATIONS[ablation_name]
    original_recordings = load_patient_mode_data(spike_dir, patient_id, mode)
    if not original_recordings:
        print(f"No recordings found for {patient_id}, mode={mode}")
        return pd.DataFrame()

    original_dim = int(original_recordings[0]["spikes"].shape[1])

    if mode == "wideband":
        # The saved wideband tensors already contain one feature per channel.
        # No channel-band column selection is required.
        recordings = []
        for rec in original_recordings:
            new_rec = dict(rec)
            new_rec["selected_columns"] = np.arange(
                rec["spikes"].shape[1], dtype=np.int64
            )
            recordings.append(new_rec)
        selected_dim = original_dim
        n_channels = original_dim
    else:
        recordings = apply_ablation_to_recordings(original_recordings, config)
        validate_band_selection(
            original_recordings[0]["spikes"],
            recordings[0]["spikes"],
            config.bands,
        )
        selected_dim = int(recordings[0]["spikes"].shape[1])
        n_channels = original_dim // len(BAND_ORDER)

    print(
        f"\n{patient_id} | mode={mode} | ablation={config.label}\n"
        f"Bands: {list(config.bands)}\n"
        f"Channels: {n_channels}; input D: {original_dim} -> {selected_dim}"
    )

    output_dir = Path(output_dir)
    condition_dir = output_dir / patient_id / mode / ablation_name
    condition_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "patient_id": patient_id,
        "mode": mode,
        "ablation": asdict(config),
        "band_order": list(BAND_ORDER),
        "feature_layout": FEATURE_LAYOUT,
        "n_channels": n_channels,
        "original_input_dim": original_dim,
        "selected_input_dim": selected_dim,
        "window_size": window_size,
        "stride": stride,
        "bin_size_s": BIN_SIZE_S,
        "batch_size": batch_size,
        "epochs": epochs,
        "seed": SEED,
        "created_at": datetime.now().isoformat(),
    }
    with open(condition_dir / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    loo = LeaveOneOut()
    fold_rows: List[Dict[str, object]] = []
    prediction_bundle: Dict[str, Dict[str, object]] = {}
    training_traces: Dict[str, Dict[str, List[float]]] = {}

    for fold_idx, (train_idx, test_idx_array) in enumerate(loo.split(recordings)):
        test_idx = int(test_idx_array[0])
        fold_seed = SEED  # Same initialization seed in every condition/fold.
        set_all_seeds(fold_seed)

        print(
            f"Fold {fold_idx + 1}/{len(recordings)}; held out seizure "
            f"{recordings[test_idx]['seizure_id']}"
        )

        train_data = torch.cat([recordings[i]["spikes"] for i in train_idx], dim=0)
        train_labels = torch.cat([recordings[i]["labels"] for i in train_idx], dim=0)
        test_data = recordings[test_idx]["spikes"]
        test_labels = recordings[test_idx]["labels"]

        train_dataset = WindowedSpikeDataset(
            train_data,
            train_labels,
            window=window_size,
            stride=stride,
        )
        test_dataset = WindowedSpikeDataset(
            test_data,
            test_labels,
            window=window_size,
            stride=1,
        )

        generator = torch.Generator()
        generator.manual_seed(fold_seed)

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            num_workers=0,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )

        model = SpikeSNN(input_dim=train_data.shape[1], hidden_dim=train_data.shape[1] // 2)
        model = model.to(DEVICE)

        traces = train_model(model, train_loader, epochs=epochs, fold_idx=fold_idx)
        training_traces[f"fold_{fold_idx}"] = traces

        spikes, rates, y_true, y_pred = evaluate_model(model, test_loader)
        endpoint_bins = test_dataset.endpoint_bins()

        metrics = compute_classification_metrics(y_true, y_pred)
        delay_s, detected = compute_detection_delay_aligned(
            original_labels=test_labels,
            predictions=y_pred,
            endpoint_bins=endpoint_bins,
        )
        early_s = compute_early_prediction_aligned(
            original_labels=test_labels,
            predictions=y_pred,
            endpoint_bins=endpoint_bins,
        )
        resources = model_resource_summary(model, timesteps=window_size)

        onset_bin = find_first_onset_bin(test_labels)
        row: Dict[str, object] = {
            "patient": patient_id,
            "mode": mode,
            "ablation": ablation_name,
            "ablation_label": config.label,
            "included_bands": "|".join(config.bands),
            "num_bands": len(config.bands),
            "num_channels": n_channels,
            "input_dim": int(train_data.shape[1]),
            "hidden_dim": int(model.hidden_dim),
            "fold_idx": fold_idx,
            "held_out_index": test_idx,
            "held_out_seizure": recordings[test_idx]["seizure_id"],
            "held_out_file": recordings[test_idx]["spike_file"],
            "n_train_windows": len(train_dataset),
            "n_test_windows": len(test_dataset),
            "onset_bin_original": onset_bin,
            "detection_delay_s": delay_s,
            "detected": detected,
            "early_prediction_s": early_s,
            "seed": fold_seed,
        }
        row.update(metrics)
        row.update(resources)
        fold_rows.append(row)

        if save_predictions:
            prediction_bundle[f"fold_{fold_idx}"] = {
                "held_out_seizure": recordings[test_idx]["seizure_id"],
                "held_out_file": recordings[test_idx]["spike_file"],
                "spikes": spikes,
                "rates": rates,
                "labels": y_true,
                "predictions": y_pred,
                "endpoint_bins": endpoint_bins,
                "onset_bin_original": onset_bin,
            }

        if save_models:
            model_path = condition_dir / f"fold_{fold_idx}_model.pt"
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "input_dim": int(model.input_dim),
                    "hidden_dim": int(model.hidden_dim),
                    "mode": mode,
                    "ablation": ablation_name,
                    "bands": list(config.bands),
                    "band_order": list(BAND_ORDER),
                    "feature_layout": FEATURE_LAYOUT,
                    "selected_columns": recordings[test_idx]["selected_columns"],
                    "window_size": window_size,
                    "seed": fold_seed,
                },
                model_path,
            )

        print(
            f"  F1={metrics['f1']:.4f}, recall={metrics['recall']:.4f}, "
            f"specificity={metrics['specificity']:.4f}, "
            f"delay={'NA' if np.isnan(delay_s) else f'{delay_s:.2f}s'}"
        )

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(condition_dir / "fold_results.csv", index=False)

    with open(condition_dir / "training_traces.pkl", "wb") as handle:
        import pickle

        pickle.dump(training_traces, handle)

    if save_predictions:
        with open(condition_dir / "predictions.pkl", "wb") as handle:
            import pickle

            pickle.dump(prediction_bundle, handle)

    summary = summarize_condition(fold_df)
    summary.to_csv(condition_dir / "summary.csv", index=False)
    return fold_df


# -----------------------------------------------------------------------------
# Aggregation
# -----------------------------------------------------------------------------
def summarize_condition(fold_df: pd.DataFrame) -> pd.DataFrame:
    if fold_df.empty:
        return pd.DataFrame()

    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "false_alarm_rate_min",
        "false_discovery_rate",
        "detection_delay_s",
        "detected",
        "early_prediction_s",
        "params",
        "param_memory_kb",
        "state_memory_kb",
        "total_memory_kb",
        "macs_per_window",
        "f1_drop_vs_full",
        "delay_increase_vs_full_s",
        "f1_gain_vs_wideband",
        "delay_reduction_vs_wideband_s",
    ]

    identity = {
        "patient": fold_df["patient"].iloc[0],
        "mode": fold_df["mode"].iloc[0],
        "ablation": fold_df["ablation"].iloc[0],
        "ablation_label": fold_df["ablation_label"].iloc[0],
        "included_bands": fold_df["included_bands"].iloc[0],
        "num_bands": int(fold_df["num_bands"].iloc[0]),
        "num_channels": int(fold_df["num_channels"].iloc[0]),
        "input_dim": int(fold_df["input_dim"].iloc[0]),
        "hidden_dim": int(fold_df["hidden_dim"].iloc[0]),
        "n_folds": len(fold_df),
    }

    for metric in metric_columns:
        if metric not in fold_df.columns:
            continue
        values = pd.to_numeric(fold_df[metric], errors="coerce")
        identity[f"{metric}_mean"] = float(values.mean())
        identity[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else np.nan

    identity["n_detected_folds"] = int(fold_df["detected"].sum())
    return pd.DataFrame([identity])


def add_effects_relative_to_full(all_fold_results: pd.DataFrame) -> pd.DataFrame:
    """Add paired fold-level F1 and delay changes relative to full multiband."""
    if all_fold_results.empty:
        return all_fold_results.copy()

    full = all_fold_results[all_fold_results["ablation"] == "full"][
        [
            "patient",
            "mode",
            "held_out_seizure",
            "f1",
            "detection_delay_s",
            "detected",
        ]
    ].rename(
        columns={
            "f1": "full_f1",
            "detection_delay_s": "full_detection_delay_s",
            "detected": "full_detected",
        }
    )

    merged = all_fold_results.merge(
        full,
        on=["patient", "mode", "held_out_seizure"],
        how="left",
        validate="many_to_one",
    )
    merged["f1_drop_vs_full"] = merged["full_f1"] - merged["f1"]
    merged["delay_increase_vs_full_s"] = (
        merged["detection_delay_s"] - merged["full_detection_delay_s"]
    )
    return merged



def add_effects_relative_to_wideband(all_fold_results: pd.DataFrame) -> pd.DataFrame:
    """Add paired fold-level changes relative to the saved wideband baseline.

    Positive f1_gain_vs_wideband means the configuration outperformed wideband.
    Positive delay_reduction_vs_wideband_s means it detected earlier than wideband.
    """
    if all_fold_results.empty:
        return all_fold_results.copy()

    wideband = all_fold_results[
        (all_fold_results["mode"] == "wideband")
        & (all_fold_results["ablation"] == "wideband_baseline")
    ][
        [
            "patient",
            "held_out_seizure",
            "f1",
            "detection_delay_s",
            "detected",
        ]
    ].rename(
        columns={
            "f1": "wideband_f1",
            "detection_delay_s": "wideband_detection_delay_s",
            "detected": "wideband_detected",
        }
    )

    if wideband.empty:
        result = all_fold_results.copy()
        result["wideband_f1"] = np.nan
        result["wideband_detection_delay_s"] = np.nan
        result["wideband_detected"] = np.nan
        result["f1_gain_vs_wideband"] = np.nan
        result["delay_reduction_vs_wideband_s"] = np.nan
        return result

    merged = all_fold_results.merge(
        wideband,
        on=["patient", "held_out_seizure"],
        how="left",
        validate="many_to_one",
    )
    merged["f1_gain_vs_wideband"] = merged["f1"] - merged["wideband_f1"]
    merged["delay_reduction_vs_wideband_s"] = (
        merged["wideband_detection_delay_s"] - merged["detection_delay_s"]
    )
    return merged

def run_ablation_matrix(
    patient_ids: Sequence[str],
    spike_dir: str | Path,
    output_dir: str | Path,
    experiments: Dict[str, Sequence[str]] = DEFAULT_EXPERIMENTS,
    window_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
    batch_size: int = BATCH_SIZE,
    epochs: int = EPOCHS,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the default experiment matrix over multiple patients."""
    all_fold_frames: List[pd.DataFrame] = []

    for patient_id in patient_ids:
        for mode, ablation_names in experiments.items():
            for ablation_name in ablation_names:
                try:
                    fold_df = run_patient_ablation(
                        patient_id=patient_id,
                        mode=mode,
                        ablation_name=ablation_name,
                        spike_dir=spike_dir,
                        output_dir=output_dir,
                        window_size=window_size,
                        stride=stride,
                        batch_size=batch_size,
                        epochs=epochs,
                    )
                    if not fold_df.empty:
                        all_fold_frames.append(fold_df)
                except Exception as exc:
                    print(
                        f"ERROR: patient={patient_id}, mode={mode}, "
                        f"ablation={ablation_name}: {exc}"
                    )

    if not all_fold_frames:
        return pd.DataFrame(), pd.DataFrame()

    all_folds = pd.concat(all_fold_frames, ignore_index=True)
    all_folds_with_effects = add_effects_relative_to_full(all_folds)
    all_folds_with_effects = add_effects_relative_to_wideband(
        all_folds_with_effects
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_folds_with_effects.to_csv(output_dir / "all_fold_results.csv", index=False)

    summary_rows = []
    for _, group in all_folds_with_effects.groupby(
        ["patient", "mode", "ablation"], sort=False, dropna=False
    ):
        summary_rows.append(summarize_condition(group).iloc[0].to_dict())
    summaries = pd.DataFrame(summary_rows)
    summaries.to_csv(output_dir / "patient_condition_summary.csv", index=False)

    return all_folds_with_effects, summaries


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run saved-spike EEG band ablations.")
    parser.add_argument(
        "--spike-dir",
        default="Experiment-Spectral-LIF_bioFixWideband",
        help="Directory containing saved *_spikes.pt and *_labels.pt files.",
    )
    parser.add_argument(
        "--output-dir",
        default="snn_band_ablation_results",
        help="Directory for models, predictions, traces, and CSV results.",
    )
    parser.add_argument(
        "--patients",
        nargs="+",
        default=[f"ID{i:02d}" for i in range(1, 17)],
        help="Patient IDs, e.g. --patients ID02 ID03 ID09",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--single-mode",
        choices=["bio", "fixed", "wideband"],
        default=None,
        help="Optionally run one mode only.",
    )
    parser.add_argument(
        "--single-ablation",
        choices=sorted(ABLATIONS),
        default=None,
        help="Optionally run one ablation only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_all_seeds(SEED)

    if args.single_mode and args.single_ablation:
        experiments = {args.single_mode: (args.single_ablation,)}
    elif args.single_mode:
        experiments = {args.single_mode: DEFAULT_EXPERIMENTS[args.single_mode]}
    elif args.single_ablation:
        experiments = {
            mode: (args.single_ablation,)
            for mode in DEFAULT_EXPERIMENTS
        }
    else:
        experiments = DEFAULT_EXPERIMENTS

    all_folds, summaries = run_ablation_matrix(
        patient_ids=args.patients,
        spike_dir=args.spike_dir,
        output_dir=args.output_dir,
        experiments=experiments,
        window_size=args.window_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
    )

    print("\nAblation run complete.")
    print(f"Fold rows: {len(all_folds)}")
    print(f"Summary rows: {len(summaries)}")
    if not summaries.empty:
        display_cols = [
            "patient",
            "mode",
            "ablation",
            "f1_mean",
            "detection_delay_s_mean",
            "detected_mean",
        ]
        print(summaries[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()
