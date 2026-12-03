"""Filter iEEG, encode each analog channel/band with LIF neurons, and save .pt tensors.

By default, amplitude calibration uses an initial baseline window and omits
that startup interval from the encoded tensors. Select ``--normalization
legacy_minmax`` to regenerate the original reference tensors. The
NumPy backend is the default implementation; the Brian2 backend is an explicit
simulator path and is not assumed to be event-identical to NumPy.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import scipy.io
import torch
from scipy.signal import butter, filtfilt, lfilter, sosfilt


BANDS_HZ = {
    "Delta": (0.6, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "Beta": (13.0, 30.0),
    "Gamma": (30.0, 60.0),
    "High Gamma": (60.0, 120.0),
}
WIDEBAND_HZ = (0.6, 120.0)


def design_bandpass(low_hz: float, high_hz: float, fs: float, order: int):
    nyquist = fs / 2.0
    if not 0 < low_hz < high_hz < nyquist:
        raise ValueError(f"Invalid band ({low_hz}, {high_hz}) Hz at fs={fs} Hz")
    wn = [low_hz / nyquist, high_hz / nyquist]
    return butter(order, wn, btype="bandpass", output="sos"), butter(
        order, wn, btype="bandpass", output="ba"
    )


def filter_signal(signal: np.ndarray, low_hz: float, high_hz: float,
                  fs: float, order: int, condition: str,
                  causal_filter: str) -> np.ndarray:
    sos, ba = design_bandpass(low_hz, high_hz, fs, order)
    if condition == "causal":
        # The reference outputs use direct-form lfilter. SOS is available as
        # an explicitly selected stable realization for follow-up analyses.
        if causal_filter == "lfilter":
            return lfilter(*ba, signal)
        if causal_filter == "sos":
            return sosfilt(sos, signal)
        raise ValueError(f"Unsupported causal filter realization: {causal_filter}")
    if condition == "zero_phase":
        # Forward-backward filter; uses future samples and removes phase delay.
        return filtfilt(*ba, signal)
    raise ValueError(f"Unsupported filter condition: {condition}")


def build_encoder_drive(eeg: np.ndarray, *, fs: float, mode: str,
                        condition: str, gain: float, order: int,
                        fixed_tau_s: float, causal_filter: str
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Return channel-major analog drives [neurons, samples] and tau per neuron."""
    eeg = np.asarray(eeg, dtype=np.float64)
    if eeg.ndim != 2:
        raise ValueError(f"EEG must have shape [samples, channels], got {eeg.shape}")
    n_samples, n_channels = eeg.shape

    if mode == "wideband":
        bands = [("Wideband", WIDEBAND_HZ)]
    elif mode in {"bio", "fixed"}:
        bands = list(BANDS_HZ.items())
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    drives = np.empty((n_channels, len(bands), n_samples), dtype=np.float32)
    taus = []
    for ch in range(n_channels):
        for band_index, (_name, (low_hz, high_hz)) in enumerate(bands):
            filtered = filter_signal(eeg[:, ch], low_hz, high_hz, fs, order,
                                     condition, causal_filter)
            rectified = np.abs(filtered)
            # Match the exported pipeline: rectify, apply gain, per-neuron
            # recording-level min-max normalization, then apply gain again.
            scaled = rectified * gain
            lo = float(np.min(scaled))
            hi = float(np.max(scaled))
            drives[ch, band_index] = ((scaled - lo) / (hi - lo + 1e-8) * gain)
            if mode == "bio":
                center_hz = (low_hz + high_hz) / 2.0
                taus.append(1.0 / (2.0 * np.pi * center_hz))
            else:
                taus.append(fixed_tau_s)

    return drives.reshape(n_channels * len(bands), n_samples), np.asarray(taus, dtype=np.float32)


def build_calibrated_encoder_drive(
    eeg: np.ndarray, *, fs: float, mode: str, condition: str, order: int,
    fixed_tau_s: float, causal_filter: str, calibration_start_s: float,
    calibration_seconds: float, calibration_quantile: float,
    target_drive: float,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Calibrate from an initial baseline window and return only post-calibration drive.

    For each channel/band, the selected quantile of the rectified filtered
    envelope during the calibration window is mapped to ``target_drive``.
    No statistics from later samples enter the scale estimate. The returned
    drive begins at the end of calibration, so inference starts only after the
    calibration period has completed.
    """
    eeg = np.asarray(eeg, dtype=np.float64)
    if eeg.ndim != 2:
        raise ValueError(f"EEG must have shape [samples, channels], got {eeg.shape}")
    calibration_values = (fs, calibration_start_s, calibration_seconds,
                          calibration_quantile, target_drive)
    if not all(np.isfinite(value) for value in calibration_values):
        raise ValueError("Calibration settings and sampling rate must be finite.")
    if fs <= 0:
        raise ValueError("Sampling frequency must be positive.")
    if calibration_start_s < 0 or calibration_seconds <= 0:
        raise ValueError("Calibration start must be nonnegative and duration positive.")
    if not 0 < calibration_quantile < 1:
        raise ValueError("Calibration quantile must lie strictly between 0 and 1.")
    if target_drive <= 0:
        raise ValueError("Target drive must be positive.")

    n_samples, n_channels = eeg.shape
    calibration_start = int(round(calibration_start_s * fs))
    calibration_stop = int(round((calibration_start_s + calibration_seconds) * fs))
    if calibration_stop <= calibration_start:
        raise ValueError("Calibration interval contains no samples at the chosen sampling rate.")
    if calibration_stop >= n_samples:
        raise ValueError(
            "The recording is shorter than the requested calibration interval."
        )
    if mode == "wideband":
        bands = [("Wideband", WIDEBAND_HZ)]
    elif mode in {"bio", "fixed"}:
        bands = list(BANDS_HZ.items())
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    n_bands = len(bands)
    drive = np.empty((n_channels * n_bands, n_samples - calibration_stop), dtype=np.float32)
    taus: list[float] = []
    references: list[float] = []
    scales: list[float] = []
    band_names: list[str] = []

    neuron = 0
    for ch in range(n_channels):
        for band_index, (band_name, (low_hz, high_hz)) in enumerate(bands):
            filtered = filter_signal(
                eeg[:, ch], low_hz, high_hz, fs, order, condition, causal_filter
            )
            envelope = np.abs(filtered)
            reference = float(np.quantile(
                envelope[calibration_start:calibration_stop], calibration_quantile
            ))
            if not np.isfinite(reference) or reference <= np.finfo(np.float64).eps:
                raise ValueError(
                    f"Calibration envelope is zero or invalid for channel {ch}, {band_name}."
                )
            scale = target_drive / reference
            drive[neuron] = (envelope[calibration_stop:] * scale).astype(np.float32)
            if mode == "bio":
                center_hz = (low_hz + high_hz) / 2.0
                taus.append(1.0 / (2.0 * np.pi * center_hz))
            else:
                taus.append(fixed_tau_s)
            references.append(reference)
            scales.append(scale)
            band_names.append(band_name)
            neuron += 1

    calibration_end_s = calibration_stop / fs
    details = {
        "method": "per-channel-band baseline quantile calibration",
        "calibration_start_s": calibration_start / fs,
        "calibration_end_s": calibration_end_s,
        "calibration_seconds_used": (calibration_stop - calibration_start) / fs,
        "calibration_quantile": calibration_quantile,
        "target_drive": target_drive,
        "reference_envelope_by_neuron": references,
        "scale_factor_by_neuron": scales,
        "feature_order": "channel-major, then band order",
        "band_name_by_neuron": band_names,
        "startup_policy": "no encoded output during calibration; LIF state starts at zero after calibration",
    }
    return drive, np.asarray(taus, dtype=np.float32), calibration_end_s, details


def encode_numpy(x_drive: np.ndarray, *, fs: float, taus: np.ndarray,
                 threshold: float, reset: float, refractory_s: float,
                 x_init: float) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact-update LIF encoder used for the current reference exports."""
    n_neurons, n_samples = x_drive.shape
    dt = 1.0 / fs
    alpha = np.exp(-dt / taus).astype(np.float32)
    one_minus_alpha = 1.0 - alpha
    membrane = np.full(n_neurons, x_init, dtype=np.float32)
    refractory_steps = int(np.ceil(refractory_s / dt))
    refractory_count = np.zeros(n_neurons, dtype=np.int32)
    times: list[np.ndarray] = []
    ids: list[np.ndarray] = []

    for sample in range(n_samples):
        active = refractory_count == 0
        membrane[active] = (
            alpha[active] * membrane[active]
            + one_minus_alpha[active] * x_drive[active, sample]
        )
        fired = active & (membrane > threshold)
        fired_ids = np.flatnonzero(fired)
        if fired_ids.size:
            times.append(np.full(fired_ids.size, sample * dt, dtype=np.float32))
            ids.append(fired_ids.astype(np.int64))
            membrane[fired] = reset
            refractory_count[fired] = refractory_steps
        refractory = refractory_count > 0
        refractory_count[refractory] -= 1

    if not times:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
    return np.concatenate(times), np.concatenate(ids)


def encode_brian2(x_drive: np.ndarray, *, fs: float, taus: np.ndarray,
                  threshold: float, reset: float, refractory_s: float,
                  x_init: float) -> tuple[np.ndarray, np.ndarray]:
    """Brian2 reference simulation of the same driven LIF bank."""
    try:
        import brian2 as b2
    except ImportError as exc:
        raise RuntimeError("Install Brian2 to use --backend brian2") from exc

    b2.start_scope()
    dt_s = 1.0 / fs
    b2.defaultclock.dt = dt_s * b2.second
    drive = b2.TimedArray(np.asarray(x_drive, dtype=np.float32).T,
                          dt=dt_s * b2.second)
    model = "dx/dt = (-x + drive(t, i)) / tau : 1 (unless refractory)\ntau : second"
    neurons = b2.NeuronGroup(
        len(taus), model=model, method="exact",
        threshold=f"x > {threshold}", reset=f"x = {reset}",
        refractory=refractory_s * b2.second,
    )
    neurons.x = x_init
    neurons.tau = taus * b2.second
    monitor = b2.SpikeMonitor(neurons)
    b2.run(x_drive.shape[1] * dt_s * b2.second)
    times = np.asarray(monitor.t / b2.second, dtype=np.float32)
    ids = np.asarray(monitor.i, dtype=np.int64)
    order = np.argsort(times, kind="stable")
    return times[order], ids[order]


def make_tensors(spike_times: np.ndarray, spike_ids: np.ndarray, *,
                 duration_s: float, bin_s: float, n_neurons: int,
                 preictal_s: float, postictal_s: float) -> tuple[torch.Tensor, torch.Tensor]:
    n_bins = int(round(duration_s / bin_s))
    spikes = np.zeros((n_bins, n_neurons), dtype=np.float32)
    bins = np.floor(spike_times / bin_s).astype(np.int64)
    valid = (bins >= 0) & (bins < n_bins) & (spike_ids >= 0) & (spike_ids < n_neurons)
    spikes[bins[valid], spike_ids[valid]] = 1.0

    ictal_end_s = duration_s - postictal_s
    if ictal_end_s <= preictal_s:
        raise ValueError("Recording duration does not leave a positive ictal interval")
    labels = torch.zeros(n_bins, dtype=torch.long)
    labels[round(preictal_s / bin_s):round(ictal_end_s / bin_s)] = 1
    return torch.from_numpy(spikes), labels


def patient_folder(data_root: Path, patient_id: int) -> Path:
    for name in (f"ID{patient_id}", f"ID{patient_id:02d}"):
        folder = data_root / name
        if folder.is_dir():
            return folder
    raise FileNotFoundError(f"No ID{patient_id} or ID{patient_id:02d} folder under {data_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Folder containing ID2/ID02 folders with Sz*.mat files")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--patients", nargs="+", type=int, required=True)
    parser.add_argument("--seizures", nargs="+", type=int, default=None)
    parser.add_argument("--modes", nargs="+", choices=["bio", "fixed", "wideband"],
                        default=["bio", "fixed", "wideband"])
    parser.add_argument("--conditions", nargs="+", choices=["causal", "zero_phase"],
                        default=["causal", "zero_phase"])
    parser.add_argument("--backend", choices=["numpy", "brian2"], default="numpy")
    parser.add_argument("--causal-filter", choices=["lfilter", "sos"], default="lfilter",
                        help="Reference path uses direct-form lfilter; sos selects the later stable realization.")
    parser.add_argument("--fs", type=float, default=512.0)
    parser.add_argument("--bin-size", type=float, default=0.1)
    parser.add_argument("--preictal", type=float, default=180.0)
    parser.add_argument("--postictal", type=float, default=180.0)
    parser.add_argument("--normalization", choices=["legacy_minmax", "baseline_calibration"],
                        default="baseline_calibration",
                        help="Default uses initial baseline calibration; select legacy_minmax for exact paper-reference tensors.")
    parser.add_argument("--gain", type=float, default=20.0)
    parser.add_argument("--calibration-start", type=float, default=1.0,
                        help="Seconds after recording start at which calibration begins.")
    parser.add_argument("--calibration-seconds", type=float, default=5.0,
                        help="Duration of the initial amplitude-calibration window.")
    parser.add_argument("--calibration-quantile", type=float, default=0.95,
                        help="Quantile of the rectified baseline envelope used for calibration.")
    parser.add_argument("--target-drive", type=float, default=2.0,
                        help="Drive value mapped to the calibration quantile; LIF threshold defaults to 1.")
    parser.add_argument("--filter-order", type=int, default=4)
    parser.add_argument("--fixed-tau", type=float, default=0.02)
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--reset", type=float, default=0.5)
    parser.add_argument("--refractory", type=float, default=0.002)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    metadata = {
        "source_mat_key": "EEG",
        "input_shape": "[samples, channels]",
        "sampling_frequency_hz": args.fs,
        "condition_name": None,
        "experiment": "causal versus zero-phase preprocessing comparison",
        "filter_order": args.filter_order,
        "filter_conditions": {
            "causal": f"scipy.signal.{args.causal_filter}, forward-only, zero initial state",
            "zero_phase": "scipy.signal.filtfilt, forward-backward, uses future samples",
        },
        "filter_function": None,
        "multiband_filters_hz": BANDS_HZ,
        "wideband_filter_hz": {"low": WIDEBAND_HZ[0], "high": WIDEBAND_HZ[1]},
        "wideband_filter_applied": True,
        "rectification": "full-wave absolute value",
        "normalization": (
            "per recording and encoder neuron min-max, then gain scaling"
            if args.normalization == "legacy_minmax"
            else "per channel-band calibration from an initial rectified-envelope quantile; post-calibration samples only"
        ),
        "normalization_mode": args.normalization,
        "gain": args.gain if args.normalization == "legacy_minmax" else None,
        "calibration": (
            None if args.normalization == "legacy_minmax" else {
                "start_s": args.calibration_start,
                "duration_s": args.calibration_seconds,
                "quantile": args.calibration_quantile,
                "target_drive": args.target_drive,
                "warmup_excluded_from_output": True,
            }
        ),
        "backend": args.backend,
        "encoder_implementation": "vectorized NumPy LIF" if args.backend == "numpy" else "Brian2 NeuronGroup LIF",
        "lif_equation": "dx/dt=(-x+u)/tau; threshold x>1; reset 0.5; refractory 2 ms",
        "bio_tau": "1/(2*pi*arithmetic band center), seconds",
        "bio_tau_definition": "1/(2*pi*arithmetic band center)",
        "fixed_and_wideband_tau_s": args.fixed_tau,
        "fixed_tau_seconds": args.fixed_tau,
        "threshold": args.threshold,
        "reset": args.reset,
        "refractory_period_seconds": args.refractory,
        "bin_size_s": args.bin_size,
        "tensor": "binary spike occupancy [time bins, neurons]",
        "classifier_tensor_type": "binary spike occupancy",
        "labels": "0 preictal, 1 ictal, 0 postictal; onset/offset from configured margins",
        "preictal_seconds": args.preictal,
        "postictal_seconds": args.postictal,
        "save_raw_encoder_outputs": True,
        "notch_filter": "none",
    }

    for condition in args.conditions:
        condition_dir = args.output_root / condition
        if args.normalization == "baseline_calibration":
            condition_dir = condition_dir / "baseline_calibration"
        condition_dir.mkdir(parents=True, exist_ok=True)
        for patient_id in args.patients:
            folder = patient_folder(args.data_root, patient_id)
            files = sorted(folder.glob("Sz*.mat"), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
            if args.seizures:
                files = [p for p in files if int(re.search(r"(\d+)", p.stem).group(1)) in args.seizures]
            if not files:
                raise FileNotFoundError(f"No matching Sz*.mat files for patient {patient_id}")

            for mat_path in files:
                seizure_id = int(re.search(r"(\d+)", mat_path.stem).group(1))
                mat = scipy.io.loadmat(mat_path)
                if "EEG" not in mat:
                    raise KeyError(f"'EEG' variable missing from {mat_path}")
                eeg = np.asarray(mat["EEG"])
                for mode in args.modes:
                    time_offset_s = 0.0
                    calibration_details = None
                    if args.normalization == "legacy_minmax":
                        x_drive, taus = build_encoder_drive(
                            eeg, fs=args.fs, mode=mode, condition=condition,
                            gain=args.gain, order=args.filter_order,
                            fixed_tau_s=args.fixed_tau, causal_filter=args.causal_filter,
                        )
                    else:
                        x_drive, taus, time_offset_s, calibration_details = build_calibrated_encoder_drive(
                            eeg, fs=args.fs, mode=mode, condition=condition,
                            order=args.filter_order, fixed_tau_s=args.fixed_tau,
                            causal_filter=args.causal_filter,
                            calibration_start_s=args.calibration_start,
                            calibration_seconds=args.calibration_seconds,
                            calibration_quantile=args.calibration_quantile,
                            target_drive=args.target_drive,
                        )
                        if args.preictal <= time_offset_s:
                            raise ValueError(
                                "Calibration must end before the configured seizure onset."
                            )
                    encoder = encode_numpy if args.backend == "numpy" else encode_brian2
                    times, ids = encoder(
                        x_drive, fs=args.fs, taus=taus,
                        threshold=args.threshold, reset=args.reset,
                        refractory_s=args.refractory, x_init=0.0,
                    )
                    spikes, labels = make_tensors(
                        times, ids,
                        duration_s=eeg.shape[0] / args.fs - time_offset_s,
                        bin_s=args.bin_size, n_neurons=x_drive.shape[0],
                        preictal_s=args.preictal - time_offset_s,
                        postictal_s=args.postictal,
                    )
                    stem = f"ID{patient_id:02d}_Sz{seizure_id}_mode-{mode}"
                    spike_path = condition_dir / f"{stem}_spikes.pt"
                    label_path = condition_dir / f"{stem}_labels.pt"
                    raw_dir = condition_dir / "raw_encoder_outputs"
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    times_path = raw_dir / f"{stem}_spike-times.npy"
                    ids_path = raw_dir / f"{stem}_spike-ids.npy"
                    calibration_path = condition_dir / "calibration_metadata" / f"{stem}_calibration.json"
                    output_paths = (spike_path, label_path, times_path, ids_path)
                    if calibration_details is not None:
                        output_paths += (calibration_path,)
                    if not args.overwrite and any(path.exists() for path in output_paths):
                        raise FileExistsError(f"Refusing to overwrite {stem}; pass --overwrite")
                    torch.save(spikes.contiguous(), spike_path)
                    torch.save(labels.contiguous(), label_path)
                    # Keep exact events for channel/band-rate analyses and heatmaps.
                    raw_event_times = times + np.float32(time_offset_s)
                    np.save(times_path, raw_event_times.astype(np.float32, copy=False))
                    np.save(ids_path, ids.astype(np.int64, copy=False))
                    if calibration_details is not None:
                        calibration_path.parent.mkdir(parents=True, exist_ok=True)
                        calibration_record = {
                            "patient": f"ID{patient_id:02d}",
                            "seizure": seizure_id,
                            "mode": mode,
                            "condition": condition,
                            "recording_time_offset_s": time_offset_s,
                            "calibration": calibration_details,
                        }
                        calibration_path.write_text(json.dumps(calibration_record, indent=2))
                    print(f"Saved {spike_path.name}: {tuple(spikes.shape)}; "
                          f"{label_path.name}: {tuple(labels.shape)}; events={len(times)}")

        condition_metadata = dict(
            metadata,
            condition_name=condition,
            filter_function=(
                f"scipy.signal.{args.causal_filter}"
                if condition == "causal"
                else "scipy.signal.filtfilt"
            ),
        )
        (condition_dir / "metadata.json").write_text(
            json.dumps(condition_metadata, indent=2)
        )


if __name__ == "__main__":
    main()
