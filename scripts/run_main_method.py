"""Paper main method: causal LIF-encoded streaming LOSO SNN training/evaluation.
"""

# ================================================================
# STREAMING-ONLY LOSO - FIXED TAU + FOLDED BATCHNORM + FIGURE LOGGING
#
# >=3 recordings:
#   Select tau using inner LOSO within each outer training fold.
#
# 2 recordings:
#   Select tau using other patients only, excluding the target patient.
#
# FIXED_TAU set:
#   No selection at all; tau is fixed a priori for every outer fold.
#
# Selection: mean streaming validation F1.
# Training: independent 3-second windows with zero initial states.
# Evaluation: continuous states across the complete recording.
# BatchNorm: active during training only; folded into fc1 for inference.
#
# Saved per outer fold
#   outer_test_results.csv      -> A (f1/acc/sen/spe/pre), B (latency)
#   <stem>_training_history.csv -> C (loss/epoch), D (activity/epoch)
#   <stem>_predictions.npz      -> E (per-class trailing firing rates)
#
# Requires: torch, snntorch, numpy, pandas, scikit-learn
# ================================================================

import argparse
import gc
import hashlib
import itertools
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix, f1_score


# ----------------------------- CONFIGURATION -----------------------------
parser = argparse.ArgumentParser(description="Run the streaming LOSO SNN experiment.")
parser.add_argument("--spike-dir", type=Path, default=Path("data/spike_tensors"))
parser.add_argument("--output-dir", type=Path, default=Path("results/streaming_loso"))
parser.add_argument("--patients", nargs="+", default=None,
                    help="Patient IDs, e.g. ID03 ID05. Default: discover all eligible patients.")
parser.add_argument("--mode", choices=["bio", "fixed", "wideband"], default="bio")
parser.add_argument("--nested-tau", action="store_true",
                    help="Select tau within training data instead of using the fixed paper setting.")
parser.add_argument("--tau-syn", type=float, default=0.3)
parser.add_argument("--tau-mem", type=float, default=0.2)
args = parser.parse_args()

SPIKE_DIR = args.spike_dir
PATIENT_IDS = args.patients
MODE = args.mode
FIXED_TAU = None if args.nested_tau else (args.tau_syn, args.tau_mem)
OUT = args.output_dir
DT = 0.1
WINDOW = 30
THRESHOLD = 1.0
TAU_SYN_VALUES = [0.05, 0.1, 0.2, 0.3]
TAU_MEM_VALUES = [0.05, 0.1, 0.2, 0.3]
SELECT_EPOCHS = 10
FINAL_EPOCHS = 60
BATCH = 256
LR = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 42
STREAM_CHUNK_BINS = 512
SAVE_FINAL_MODELS = True
SAVE_OUTPUT_SPIKES = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GRID = sorted(set(itertools.product(TAU_SYN_VALUES, TAU_MEM_VALUES)))
OUT.mkdir(parents=True, exist_ok=True)

if not GRID or any(min(pair) <= 0 for pair in GRID):
    raise ValueError("Time constants must be positive.")
if FIXED_TAU is not None and min(FIXED_TAU) <= 0:
    raise ValueError("FIXED_TAU must be positive.")
if min(SELECT_EPOCHS, FINAL_EPOCHS, WINDOW, STREAM_CHUNK_BINS) < 1:
    raise ValueError("Epoch counts, window and chunk length must be positive.")
if DT <= 0 or BATCH < 2:
    raise ValueError("Require DT>0 and BATCH>=2.")

# ----------------------------- REPRODUCIBILITY -----------------------------
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_seed(*parts):
    # Same initialization/shuffling seed across tau candidates for each split.
    text = "|".join(map(str, (SEED,) + parts))
    digest = hashlib.sha256(text.encode()).digest()
    return int.from_bytes(digest[:4], "little") % (2**31 - 1)


def natural_key(value):
    return [
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", str(value))
    ]


# ----------------------------- DATA -----------------------------
def load_cohort():
    paths = list(SPIKE_DIR.glob(f"*_mode-{MODE}_spikes.pt"))
    if not paths:
        raise FileNotFoundError(f"No matching spike tensors in {SPIKE_DIR}")

    discovered = sorted(
        {p.name.split("_", 1)[0] for p in paths},
        key=natural_key,
    )
    requested = discovered if PATIENT_IDS is None else list(PATIENT_IDS)

    if len(requested) != len(set(requested)):
        raise ValueError("PATIENT_IDS contains duplicates.")

    cohort = {}

    for patient in requested:
        patient_paths = sorted(
            [p for p in paths if p.name.startswith(f"{patient}_")],
            key=lambda p: natural_key(p.name),
        )

        if len(patient_paths) < 2:
            if PATIENT_IDS is not None:
                raise ValueError(
                    f"{patient}: found {len(patient_paths)} recordings; need >=2."
                )
            print(f"Excluded {patient}: fewer than two recordings.")
            continue

        recordings = []

        for path in patient_paths:
            label_path = path.with_name(
                path.name.replace("_spikes.pt", "_labels.pt")
            )

            x = torch.load(
                path, map_location="cpu", weights_only=True
            ).float()

            y = torch.load(
                label_path, map_location="cpu", weights_only=True
            ).reshape(-1)

            if x.ndim != 2 or len(x) != len(y) or len(x) < WINDOW:
                raise ValueError(
                    f"{path.name}: invalid shapes {x.shape}, {y.shape}"
                )
            if x.shape[1] < 1:
                raise ValueError(f"{path.name}: no input features.")
            if not torch.isfinite(x).all() or (x < 0).any():
                raise ValueError(f"{path.name}: inputs must be finite/nonnegative.")
            if not ((y == 0) | (y == 1)).all():
                raise ValueError(f"{path.name}: labels must be binary.")
            if recordings and x.shape[1] != recordings[0][1].shape[1]:
                raise ValueError(f"{patient}: inconsistent feature dimensions.")

            # Preserve binary spikes OR spike counts without binarization.
            recordings.append((path.name, x, y.long()))

        cohort[patient] = recordings

    if not cohort:
        raise ValueError("No eligible patients.")

    # Donors are only needed when tau is selected rather than fixed.
    if (
        FIXED_TAU is None
        and any(len(r) == 2 for r in cohort.values())
        and len(cohort) < 2
    ):
        raise ValueError(
            "Two-recording fallback requires other included development patients."
        )

    return cohort


class WindowDataset(Dataset):
    """Windows stay within individual recording boundaries."""

    def __init__(self, recordings):
        self.recordings = recordings
        self.ends = np.cumsum([
            len(x) - WINDOW + 1 for _, x, _ in recordings
        ])

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        r = int(np.searchsorted(self.ends, index, side="right"))
        previous = int(self.ends[r - 1]) if r else 0
        start = index - previous
        _, x, y = self.recordings[r]

        # Causal endpoint label.
        return x[start:start + WINDOW], y[start + WINDOW - 1]


# ----------------------------- FIXED-TAU SNN -----------------------------
class SynapticSpikeSNN(nn.Module):
    """
    State tuple:
        (hidden synaptic current, hidden membrane,
         output synaptic current, output membrane)

    state=None starts from zero.
    Passing the returned state continues the sequence.

    BatchNorm is applied during training only. After training it is folded
    into fc1 exactly (eval-mode BN is an affine map), so inference runs
    without a BatchNorm layer.
    """

    def __init__(self, input_dim, tau_syn, tau_mem):
        super().__init__()

        self.input_dim = int(input_dim)
        self.hidden_dim = max(1, input_dim // 2)
        self.tau_syn = float(tau_syn)
        self.tau_mem = float(tau_mem)

        self.bn_input = nn.BatchNorm1d(input_dim)
        self.fc1 = nn.Linear(input_dim, self.hidden_dim)
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(self.hidden_dim, 2)

        # Deployable folded form of bn_input + fc1 (filled by fold_batchnorm).
        self.register_buffer(
            "fc1_folded_weight", torch.zeros_like(self.fc1.weight)
        )
        self.register_buffer(
            "fc1_folded_bias", torch.zeros_like(self.fc1.bias)
        )
        self.register_buffer("folded", torch.zeros((), dtype=torch.bool))

        options = dict(
            alpha=math.exp(-DT / tau_syn),
            beta=math.exp(-DT / tau_mem),
            threshold=THRESHOLD,
            learn_alpha=False,
            learn_beta=False,
            learn_threshold=False,
            init_hidden=False,
            reset_mechanism="subtract",
            reset_delay=True,
        )

        self.lif1 = snn.Synaptic(
            spike_grad=surrogate.atan(), **options
        )
        self.lif_out = snn.Synaptic(
            spike_grad=surrogate.fast_sigmoid(), **options
        )

    @torch.no_grad()
    def fold_batchnorm(self):
        """
        bn(x) = scale*x + shift   (eval-mode affine from running statistics)
        fc1(bn(x)) = (W*scale) x + (W @ shift + b)   -- exact, no BN at inference.
        """
        bn = self.bn_input
        if bn.running_mean is None or bn.weight is None:
            raise RuntimeError(
                "bn_input must be affine and track running statistics."
            )

        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        shift = bn.bias - bn.running_mean * scale

        self.fc1_folded_weight.copy_(self.fc1.weight * scale)
        self.fc1_folded_bias.copy_(self.fc1.bias + self.fc1.weight @ shift)
        self.folded.fill_(True)
        return self

    def train(self, mode=True):
        # Re-entering training invalidates the folded copy.
        if mode:
            self.folded.fill_(False)
        return super().train(mode)

    def initial_state(self, x):
        hidden = x.new_zeros(x.shape[0], self.hidden_dim)
        output = x.new_zeros(x.shape[0], 2)
        return hidden, hidden.clone(), output, output.clone()

    def forward(self, x, state=None):
        if x.ndim != 3 or x.shape[2] != self.input_dim or x.shape[1] < 1:
            raise ValueError(f"Expected nonempty [B,T,{self.input_dim}].")
        if not self.training and not bool(self.folded):
            raise RuntimeError("Call fold_batchnorm() before inference.")

        if state is None:
            state = self.initial_state(x)

        syn1, mem1, syn2, mem2 = state
        outputs = []

        for t in range(x.shape[1]):
            if self.training:
                current1 = self.fc1(self.bn_input(x[:, t]))
            else:
                current1 = nn.functional.linear(
                    x[:, t], self.fc1_folded_weight, self.fc1_folded_bias
                )

            spk1, syn1, mem1 = self.lif1(current1, syn1, mem1)

            current2 = self.fc2(self.dropout(spk1))
            spk2, syn2, mem2 = self.lif_out(current2, syn2, mem2)
            outputs.append(spk2)

        return torch.stack(outputs, dim=1), (syn1, mem1, syn2, mem2)


# ----------------------------- TRAINING -----------------------------
def fit_model(recordings, tau_syn, tau_mem, epochs, seed):
    seed_everything(seed)

    model = SynapticSpikeSNN(
        recordings[0][1].shape[1], tau_syn, tau_mem
    ).to(DEVICE)

    loader = DataLoader(
        WindowDataset(recordings),
        batch_size=BATCH,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )

    model.train()
    history = []

    for epoch in range(epochs):
        total = 0
        total_loss = 0.0
        total_ce = 0.0
        total_wta = 0.0
        total_activity = 0.0

        for xb, yb in loader:
            if len(xb) == 1:
                # BatchNorm needs >=2 examples during training.
                xb = xb.repeat(2, 1, 1)
                yb = yb.repeat(2)

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            # Reset states for each independent training window.
            spikes, _ = model(xb)
            rates = spikes.mean(dim=1)

            soft_wta = (
                rates.sum(dim=1) - rates.max(dim=1).values
            ).mean()

            cross_entropy = nn.functional.cross_entropy(rates, yb)

            # Mean output-spike fraction: the quantity plotted as "Activity".
            activity = spikes.mean()

            # Original activity term encourages firing, not sparsity.
            loss = (
                cross_entropy
                + 0.01 * soft_wta
                + 0.001 * (1.0 - activity).square()
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            n = len(xb)
            total += n
            total_loss += loss.detach().item() * n
            total_ce += cross_entropy.detach().item() * n
            total_wta += soft_wta.detach().item() * n
            total_activity += activity.detach().item() * n

        history.append({
            "epoch": epoch,
            "loss": total_loss / total,
            "cross_entropy": total_ce / total,
            "soft_wta": total_wta / total,
            "activity": total_activity / total,
            "n_windows": total,
        })

    for layer in (model.lif1, model.lif_out):
        assert not layer.alpha.requires_grad
        assert not layer.beta.requires_grad

    # Fold BatchNorm into fc1; inference uses the folded weights only.
    model.fold_batchnorm()
    model.training_history = history
    return model.eval()


# ----------------------------- STREAMING INFERENCE -----------------------------
@torch.no_grad()
def streaming_predictions(model, x, chunk_bins=STREAM_CHUNK_BINS,
                          return_traces=False):
    """
    Process each input bin exactly once.

    Synaptic and membrane states carry across chunks.
    Output-spike history carries across chunks for the rolling readout.
    Chunks are only a memory-management device, not reset boundaries.

    return_traces also returns the per-class trailing-window firing rates
    (one row per prediction) and the raw per-bin output spikes.
    """
    model.eval()
    device = next(model.parameters()).device

    state = None
    history = x.new_empty((0, 2), device=device)
    predictions = []
    rate_chunks = []
    spike_chunks = []

    for start in range(0, len(x), chunk_bins):
        chunk = x[start:start + chunk_bins].to(device).unsqueeze(0)
        spikes, state = model(chunk, state=state)
        spikes = spikes[0]

        if return_traces:
            spike_chunks.append(spikes.cpu())

        # At most WINDOW-1 previous output bins plus this chunk.
        combined = torch.cat([history, spikes], dim=0)

        if len(combined) >= WINDOW:
            prefix = torch.cat([
                combined.new_zeros(1, 2),
                combined.cumsum(dim=0),
            ], dim=0)

            rates = (prefix[WINDOW:] - prefix[:-WINDOW]) / WINDOW
            predictions.append(rates.argmax(dim=1).cpu())

            if return_traces:
                rate_chunks.append(rates.cpu())

        history = (
            combined[-(WINDOW - 1):].clone()
            if WINDOW > 1
            else combined[:0]
        )

    if not predictions:
        raise ValueError("Recording shorter than the readout window.")

    prediction = torch.cat(predictions).numpy()

    assert len(prediction) == len(x) - WINDOW + 1

    if return_traces:
        rates_out = torch.cat(rate_chunks).numpy().astype(np.float32)
        spikes_out = torch.cat(spike_chunks).numpy().astype(np.float32)
        assert len(rates_out) == len(prediction)
        assert len(spikes_out) == len(x)
        return prediction, rates_out, spikes_out

    return prediction


@torch.no_grad()
def check_streaming():
    """Chunk size must not change continuous-state predictions."""
    seed_everything(SEED)

    model = SynapticSpikeSNN(8, 0.3, 0.2).fold_batchnorm().eval()
    x = torch.randint(0, 2, (97, 8)).float()

    whole, final_whole = model(x.unsqueeze(0))

    state = None
    outputs = []
    for start, end in [(0, 7), (7, 38), (38, 39), (39, 97)]:
        spikes, state = model(
            x[start:end].unsqueeze(0), state=state
        )
        outputs.append(spikes)

    torch.testing.assert_close(
        whole, torch.cat(outputs, dim=1), rtol=0, atol=0
    )
    for a, b in zip(final_whole, state):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    expected = (
        whole[0].unfold(0, WINDOW, 1)
        .mean(dim=-1).argmax(dim=-1).numpy()
    )

    for chunk_bins in [1, 7, 31, 512]:
        np.testing.assert_array_equal(
            streaming_predictions(model, x, chunk_bins),
            expected,
        )

    # Traces must be chunk-invariant too, and consistent with the predictions.
    _, rates_a, spikes_a = streaming_predictions(
        model, x, 7, return_traces=True
    )
    _, rates_b, spikes_b = streaming_predictions(
        model, x, 512, return_traces=True
    )
    np.testing.assert_allclose(rates_a, rates_b, rtol=0, atol=0)
    np.testing.assert_allclose(spikes_a, spikes_b, rtol=0, atol=0)
    np.testing.assert_array_equal(rates_a.argmax(axis=1), expected)

    print("PASS: chunked streaming and continuous processing agree.")


@torch.no_grad()
def check_fold():
    """Folded fc1 must match bn_input + fc1 at inference."""
    seed_everything(SEED)
    model = SynapticSpikeSNN(8, 0.3, 0.2)

    model.bn_input.running_mean.normal_()
    model.bn_input.running_var.uniform_(0.5, 2.0)
    model.bn_input.weight.normal_()
    model.bn_input.bias.normal_()
    model.bn_input.eval()

    x = torch.rand(5, 8)
    reference = model.fc1(model.bn_input(x))

    model.fold_batchnorm()
    folded = nn.functional.linear(
        x, model.fc1_folded_weight, model.fc1_folded_bias
    )

    torch.testing.assert_close(reference, folded, rtol=1e-5, atol=1e-6)
    print("PASS: folded fc1 reproduces BatchNorm + fc1 at inference.")


def validation_f1(model, recording):
    _, x, y = recording
    pred = streaming_predictions(model, x)
    return float(
        f1_score(y.numpy()[WINDOW - 1:], pred, zero_division=0)
    )


def first_event_latency(predictions, endpoints, labels):
    """
    First seizure only. A prediction at bin j is available at (j+1)*DT.
    Positivity already present at onset counts as detection.
    Predictions after the first event's offset do not count.
    """
    positives = np.flatnonzero(labels == 1)
    if not len(positives):
        return np.nan

    onset = int(positives[0])
    following_zeros = np.flatnonzero(labels[onset:] == 0)
    offset = (
        onset + int(following_zeros[0])
        if len(following_zeros) else len(labels)
    )

    hits = endpoints[
        (endpoints >= onset)
        & (endpoints < offset)
        & (predictions == 1)
    ]

    return float((hits[0] + 1 - onset) * DT) if len(hits) else np.nan


def test_metrics(model, recording):
    _, x, y = recording
    labels = y.numpy()
    endpoints = np.arange(WINDOW - 1, len(x))
    truth = labels[endpoints]
    pred, rates, out_spikes = streaming_predictions(
        model, x, return_traces=True
    )

    tn, fp, fn, tp = confusion_matrix(
        truth, pred, labels=[0, 1]
    ).ravel()

    has_seizure = bool((labels == 1).any())
    latency = first_event_latency(pred, endpoints, labels)

    metrics = {
        "f1": float(f1_score(truth, pred, zero_division=0)),
        "accuracy": float((tp + tn) / (tp + tn + fp + fn)),
        "window_sensitivity": float(tp / (tp + fn)) if tp + fn else np.nan,
        "window_specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        "precision": float(tp / (tp + fp)) if tp + fp else np.nan,
        "has_seizure": has_seizure,
        "first_event_detected": (
            int(np.isfinite(latency)) if has_seizure else np.nan
        ),
        "first_event_latency_s": latency,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }
    return metrics, pred, endpoints, truth, rates, out_spikes


# ----------------------------- LOGGING -----------------------------
selection_rows = []
validation_rows = []
outer_rows = []
history_rows = []
donor_cache = {}


def save_logs():
    pd.DataFrame(selection_rows).to_csv(
        OUT / "selection_scores.csv", index=False
    )
    pd.DataFrame(validation_rows).to_csv(
        OUT / "validation_details.csv", index=False
    )
    pd.DataFrame(outer_rows).to_csv(
        OUT / "outer_test_results.csv", index=False
    )
    pd.DataFrame(history_rows).to_csv(
        OUT / "training_history_all_folds.csv", index=False
    )


def clean_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def choose_pair(rows):
    # Exact equal scores: prefer smaller tau_syn, then smaller tau_mem.
    ranked = pd.DataFrame(rows).sort_values(
        ["score", "tau_syn_s", "tau_mem_s"],
        ascending=[False, True, True],
        kind="stable",
    )
    best = ranked.iloc[0]
    return float(best["tau_syn_s"]), float(best["tau_mem_s"])


# ----------------------------- INNER NESTED SELECTION -----------------------------
def select_nested_tau(patient, outer_test_index):
    recs = cohort[patient]
    outer_training_indices = [
        i for i in range(len(recs)) if i != outer_test_index
    ]
    if len(outer_training_indices) < 2:
        raise ValueError("Inner LOSO requires >=2 outer-training recordings.")

    candidates = []

    for tau_syn, tau_mem in GRID:
        scores = []

        for val_index in outer_training_indices:
            train_indices = [
                i for i in outer_training_indices if i != val_index
            ]

            assert outer_test_index not in train_indices
            assert val_index != outer_test_index

            model = fit_model(
                [recs[i] for i in train_indices],
                tau_syn, tau_mem, SELECT_EPOCHS,
                split_seed("inner", patient, outer_test_index, val_index),
            )

            score = validation_f1(model, recs[val_index])
            scores.append(score)

            validation_rows.append({
                "procedure": "nested",
                "target_patient": patient,
                "outer_test_index": outer_test_index,
                "validation_patient": patient,
                "validation_recording": recs[val_index][0],
                "tau_syn_s": tau_syn,
                "tau_mem_s": tau_mem,
                "streaming_f1": score,
            })

            del model
            clean_memory()

        row = {
            "procedure": "nested",
            "target_patient": patient,
            "outer_test_index": outer_test_index,
            "tau_syn_s": tau_syn,
            "tau_mem_s": tau_mem,
            "score": float(np.mean(scores)),
            "n_validation_recordings": len(scores),
        }

        candidates.append(row)
        selection_rows.append(row)
        save_logs()

        print(
            f"  {patient}, outer={outer_test_index + 1}, "
            f"syn={tau_syn:g}, mem={tau_mem:g}: "
            f"inner streaming F1={row['score']:.4f}",
            flush=True,
        )

    return choose_pair(candidates)


# ----------------------------- OTHER-PATIENT FALLBACK -----------------------------
def donor_loso_score(donor, tau_syn, tau_mem):
    """
    All fitting and validation here use the donor patient only.
    A target patient is never used as its own donor.
    """
    key = (donor, tau_syn, tau_mem)
    if key in donor_cache:
        return donor_cache[key]

    recs = cohort[donor]
    scores = []

    for val_index, validation_recording in enumerate(recs):
        training = [
            r for i, r in enumerate(recs) if i != val_index
        ]

        model = fit_model(
            training, tau_syn, tau_mem, SELECT_EPOCHS,
            split_seed("donor", donor, val_index),
        )

        score = validation_f1(model, validation_recording)
        scores.append(score)

        validation_rows.append({
            "procedure": "donor_loso",
            "target_patient": None,
            "outer_test_index": None,
            "validation_patient": donor,
            "validation_recording": validation_recording[0],
            "tau_syn_s": tau_syn,
            "tau_mem_s": tau_mem,
            "streaming_f1": score,
        })

        del model
        clean_memory()

    donor_cache[key] = float(np.mean(scores))
    return donor_cache[key]


def select_fallback_tau(target_patient):
    donors = [p for p in cohort if p != target_patient]
    if not donors:
        raise ValueError("No independent donor patient available.")

    candidates = []

    for tau_syn, tau_mem in GRID:
        # Average recordings within each donor, then donors equally.
        donor_scores = [
            donor_loso_score(donor, tau_syn, tau_mem)
            for donor in donors
        ]

        row = {
            "procedure": "other_patient_fallback",
            "target_patient": target_patient,
            "outer_test_index": None,
            "tau_syn_s": tau_syn,
            "tau_mem_s": tau_mem,
            "score": float(np.mean(donor_scores)),
            "n_donor_patients": len(donors),
        }

        candidates.append(row)
        selection_rows.append(row)
        save_logs()

        print(
            f"  Fallback for {target_patient}, "
            f"syn={tau_syn:g}, mem={tau_mem:g}: "
            f"donor streaming F1={row['score']:.4f}",
            flush=True,
        )

    return choose_pair(candidates)


# ----------------------------- INITIAL CHECKS -----------------------------
if WINDOW > 97:
    raise ValueError("Increase the synthetic test length for WINDOW>97.")

check_fold()
check_streaming()
cohort = load_cohort()

print(f"\nDevice: {DEVICE}")
print("Included recordings:", {p: len(r) for p, r in cohort.items()})
if FIXED_TAU is not None:
    print(
        f"Tau FIXED a priori: syn={FIXED_TAU[0]:g}, mem={FIXED_TAU[1]:g} "
        "(no selection performed)"
    )
else:
    print(f"Tau pairs: {len(GRID)}")

# Prevent mixing this run with previous outputs.
if (OUT / "outer_test_results.csv").exists():
    raise RuntimeError(
        f"{OUT} already contains results. Choose a fresh OUT directory. "
        "This cell does not implement automatic resumption."
    )

protocol = {
    "selection_mode": (
        "fixed_tau_a_priori" if FIXED_TAU is not None else "streaming_only"
    ),
    "fixed_tau_syn_mem": list(FIXED_TAU) if FIXED_TAU is not None else None,
    "selection_metric": "mean recording-level F1",
    "fallback_aggregation": "recording mean within donor, equal donor weighting",
    "tie_break": "smaller tau_syn, then smaller tau_mem",
    "training": "independent zero-state windows",
    "inference": "continuous states, trailing output-spike rate",
    "batchnorm": "training only; folded into fc1 for inference",
    "latency_reference": "window endpoint; (first_hit_endpoint + 1 - onset)*DT",
    "patients": list(cohort),
    "recordings": {p: [r[0] for r in recs] for p, recs in cohort.items()},
    "spike_dir": str(SPIKE_DIR.resolve()),
    "dt": DT,
    "window": WINDOW,
    "threshold": THRESHOLD,
    "grid_tau_syn_tau_mem": GRID,
    "select_epochs": SELECT_EPOCHS,
    "final_epochs": FINAL_EPOCHS,
    "batch": BATCH,
    "learning_rate": LR,
    "weight_decay": WEIGHT_DECAY,
    "seed": SEED,
    "torch_version": torch.__version__,
    "snntorch_version": getattr(snn, "__version__", "unknown"),
}

(OUT / "protocol.json").write_text(json.dumps(protocol, indent=2))


# ----------------------------- OUTER EVALUATION -----------------------------
for patient, recs in cohort.items():
    n = len(recs)

    if FIXED_TAU is not None:
        procedure = "fixed_tau"
    else:
        procedure = "nested" if n >= 3 else "other_patient_fallback"

    print(
        f"\n{'=' * 65}\n"
        f"{patient}: {n} recordings | {procedure}",
        flush=True,
    )

    # Selected once, without either target recording.
    fallback_pair = (
        select_fallback_tau(patient)
        if FIXED_TAU is None and n == 2
        else None
    )

    for outer_test_index, test_recording in enumerate(recs):
        if FIXED_TAU is not None:
            tau_syn, tau_mem = FIXED_TAU
        elif n >= 3:
            tau_syn, tau_mem = select_nested_tau(patient, outer_test_index)
        else:
            tau_syn, tau_mem = fallback_pair

        print(
            f"\nFINAL FIT: {patient}, test={test_recording[0]}, "
            f"tau_syn={tau_syn:g}, tau_mem={tau_mem:g}",
            flush=True,
        )

        training = [
            r for i, r in enumerate(recs) if i != outer_test_index
        ]

        model = fit_model(
            training, tau_syn, tau_mem, FINAL_EPOCHS,
            split_seed("outer", patient, outer_test_index),
        )

        metrics, predictions, endpoints, truth, rates, out_spikes = test_metrics(
            model, test_recording
        )

        row = {
            "patient": patient,
            "procedure": procedure,
            "n_recordings": n,
            "outer_test_index": outer_test_index,
            "test_recording": test_recording[0],
            "tau_syn_s": tau_syn,
            "tau_mem_s": tau_mem,
            "alpha": math.exp(-DT / tau_syn),
            "beta": math.exp(-DT / tau_mem),
            **metrics,
        }
        outer_rows.append(row)

        stem = f"{patient}_outer-{outer_test_index}"

        # Panel E inputs: endpoints -> time, rates[:,1] / rates[:,0] -> traces,
        # labels -> shaded seizure period.
        arrays = dict(
            endpoints=endpoints,
            labels=truth,
            predictions=predictions,
            rates=rates,
            dt=np.float32(DT),
            window=np.int32(WINDOW),
        )
        if SAVE_OUTPUT_SPIKES:
            arrays["out_spikes"] = out_spikes

        np.savez_compressed(OUT / f"{stem}_predictions.npz", **arrays)

        # Panels C and D.
        fold_history = pd.DataFrame(model.training_history).assign(
            patient=patient,
            outer_test_index=outer_test_index,
            test_recording=test_recording[0],
            tau_syn_s=tau_syn,
            tau_mem_s=tau_mem,
        )
        fold_history.to_csv(OUT / f"{stem}_training_history.csv", index=False)
        history_rows.extend(fold_history.to_dict("records"))

        if SAVE_FINAL_MODELS:
            torch.save({
                "state_dict": {
                    k: v.detach().cpu()
                    for k, v in model.state_dict().items()
                },
                "input_dim": model.input_dim,
                "hidden_dim": model.hidden_dim,
                "tau_syn": tau_syn,
                "tau_mem": tau_mem,
                "dt": DT,
                "window": WINDOW,
                "threshold": THRESHOLD,
                "patient": patient,
                "test_recording": test_recording[0],
                "batchnorm_folded": True,
            }, OUT / f"{stem}_model.pt")

        save_logs()

        print(
            f"  TEST streaming F1={metrics['f1']:.4f}, "
            f"first-event detected={metrics['first_event_detected']}, "
            f"latency={metrics['first_event_latency_s']:.2f}s",
            flush=True,
        )

        del model
        clean_memory()


# ----------------------------- SUMMARIES -----------------------------
outer_df = pd.DataFrame(outer_rows)

patient_summary = (
    outer_df.groupby(["patient", "procedure"], as_index=False)
    .agg(
        f1=("f1", "mean"),
        accuracy=("accuracy", "mean"),
        window_sensitivity=("window_sensitivity", "mean"),
        window_specificity=("window_specificity", "mean"),
        precision=("precision", "mean"),
        first_event_detection_rate=("first_event_detected", "mean"),
        n_test_recordings=("test_recording", "count"),
    )
)

patient_summary.to_csv(OUT / "patient_summary.csv", index=False)

summary_columns = [
    "f1",
    "accuracy",
    "window_sensitivity",
    "window_specificity",
    "precision",
    "first_event_detection_rate",
]

print("\nPATIENT SUMMARY")
print(patient_summary.to_string(index=False))

print("\nGROUP SUMMARY: equal patient weighting")
print(patient_summary.groupby("procedure")[summary_columns].mean().to_string())

print("\nOVERALL: equal patient weighting")
print(patient_summary[summary_columns].mean().to_frame("patient_macro_mean").to_string())

# Latency is conditional on detection; show detection counts explicitly.
print("\nFIRST-EVENT LATENCY: detected recordings only")
for procedure, group in outer_df.groupby("procedure"):
    seizure_records = group[group["has_seizure"]]
    detected = seizure_records[
        seizure_records["first_event_detected"] == 1
    ]

    mean_latency = (
        detected["first_event_latency_s"].mean()
        if len(detected) else np.nan
    )

    print(
        f"{procedure}: detected {len(detected)}/{len(seizure_records)}, "
        f"mean latency among detections={mean_latency:.2f}s"
    )

print(f"\nSaved to: {OUT.resolve()}")
print(
    "Window sensitivity is not event sensitivity. "
    "Latency/detection refer to the first annotated event only. "
    "This script does not calculate event-level false alarms."
)