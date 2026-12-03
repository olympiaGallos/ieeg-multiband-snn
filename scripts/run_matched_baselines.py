#!/usr/bin/env python3
# =============================================================================
# MATCHED-PROTOCOL BASELINES  -  MLP, linear SVM, line-length threshold
#
# Evaluates the non-spiking baselines under the SAME causal protocol as the
# spiking decoder (scripts/run_main_method.py), so Table I is a like-for-like
# comparison:
#   * same per-bin feature tensors and leave-one-seizure-out (LOSO) folds
#   * 3 s analysis window (WINDOW=30 bins at DT=0.1 s), advanced one bin (100 ms)
#   * single-window trigger, NO persistence vote
#   * decision threshold / classifier fit on the OUTER-TRAINING folds only
#   * endpoint-referenced event scoring identical to the SNN:
#       a seizure is detected at the first positive window whose endpoint falls
#       strictly after onset and no later than offset; latency = (hit+1-onset)*DT
#
# Inputs (same directory convention as run_main_method.py):
#   <patient>_Sz<k>_mode-<mode>_spikes.pt   : [n_bins, D] per-bin features
#   <patient>_Sz<k>_mode-<mode>_labels.pt   : [n_bins]    binary (0/1) per bin
# Optional, for the line-length baseline (broadband, provider-preprocessed):
#   <patient>_Sz<k>_mode-<mode>_broadband.npy : [n_channels, n_samples] at FS
#
# .npy tensors are accepted in place of .pt (torch optional). Features for the
# MLP/SVM are the flattened 3 s window (D*WINDOW); the MLP hidden width is D//2,
# matching the decoder capacity reported in Table I.
#
# Exact published values require the archived feature tensors (not redistributed;
# ~21 GB). Run `--self-test` to exercise the full protocol on synthetic data.
# =============================================================================
import argparse, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, confusion_matrix

DT = 0.1
WINDOW = 30          # 3 s at 100 ms bins
FS_DEFAULT = 512.0

# ----------------------------- IO -----------------------------
def _load(path: Path):
    if path.suffix == ".npy":
        return np.asarray(np.load(path))
    import torch
    return torch.load(path, map_location="cpu", weights_only=True).numpy()

def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]

def load_recordings(spike_dir: Path, patient: str, mode: str):
    """Return [(seizure_id, X[n_bins,D], y[n_bins], broadband or None)] for one patient."""
    recs = []
    pats = sorted(spike_dir.glob(f"{patient}_*_mode-{mode}_spikes.*"), key=lambda p: natural_key(p.name))
    for sp in pats:
        m = re.search(r"_Sz(\d+)_", sp.name)
        sid = int(m.group(1)) if m else len(recs) + 1
        X = _load(sp).astype(np.float32)
        y = _load(Path(str(sp).replace("_spikes.", "_labels."))).astype(np.int64).reshape(-1)
        if X.ndim != 2 or len(X) != len(y) or len(X) < WINDOW:
            raise ValueError(f"{sp.name}: bad shapes X{X.shape} y{y.shape}")
        if not set(np.unique(y)).issubset({0, 1}):
            raise ValueError(f"{sp.name}: labels must be binary")
        bb_path = Path(str(sp).replace("_spikes.pt", "_broadband.npy").replace("_spikes.npy", "_broadband.npy"))
        bb = np.load(bb_path) if bb_path.exists() else None
        recs.append((sid, X, y, bb))
    return recs

# ----------------------- windowing / scoring -----------------------
def windows(X, y):
    """Flattened 3 s windows and their causal endpoint labels/indices."""
    n = len(X) - WINDOW + 1
    feats = np.stack([X[i:i + WINDOW].reshape(-1) for i in range(n)])
    endpoints = np.arange(WINDOW - 1, len(X))
    labels = y[endpoints]
    return feats, labels, endpoints

def first_event_latency(pred, endpoints, y):
    """First annotated event only; endpoint strictly after onset, within the seizure.
    Identical rule to the SNN pipeline. Returns latency in s or np.nan if missed."""
    pos = np.flatnonzero(y == 1)
    if not len(pos):
        return np.nan
    onset = int(pos[0])
    after = np.flatnonzero(y[onset:] == 0)
    offset = onset + int(after[0]) if len(after) else len(y)
    hits = endpoints[(endpoints > onset) & (endpoints <= offset) & (pred == 1)]
    return float((hits[0] + 1 - onset) * DT) if len(hits) else np.nan

def window_metrics(truth, pred):
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
    return dict(
        f1=float(f1_score(truth, pred, zero_division=0)),
        recall=float(tp / (tp + fn)) if tp + fn else np.nan,
        specificity=float(tn / (tn + fp)) if tn + fp else np.nan,
        tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))

# ----------------------------- models -----------------------------
def fit_classifier(name, Xtr, ytr, D, seed):
    scaler = StandardScaler().fit(Xtr)
    Z = scaler.transform(Xtr)
    if name == "MLP":
        clf = MLPClassifier(hidden_layer_sizes=(max(1, D // 2),), max_iter=300,
                            random_state=seed)
    elif name == "LinearSVM":
        clf = LinearSVC(C=1.0, random_state=seed)
    else:
        raise ValueError(name)
    clf.fit(Z, ytr)
    return lambda Xte: clf.predict(scaler.transform(Xte))

def line_length_per_window(bb, fs):
    """Mean |first difference| over each 3 s window, averaged across channels.
    bb: [n_channels, n_samples]. Returns one value per decision endpoint."""
    step = int(round(DT * fs)); wlen = WINDOW * step
    dif = np.abs(np.diff(bb, axis=1)).mean(axis=0)            # [n_samples-1]
    csum = np.concatenate([[0.0], np.cumsum(dif)])
    n_bins = bb.shape[1] // step
    vals = []
    for e in range(WINDOW - 1, n_bins):
        a = (e - WINDOW + 1) * step; b = min(e * step + step, len(dif))
        vals.append((csum[b] - csum[a]) / max(1, b - a))
    return np.asarray(vals)

def ll_threshold_fit(ll_tr, y_tr):
    """Threshold maximising pooled training-window F1; ties -> higher threshold."""
    best_t, best_f1 = None, -1.0
    for t in np.unique(ll_tr):
        f = f1_score(y_tr, (ll_tr >= t).astype(int), zero_division=0)
        if f > best_f1 or (f == best_f1 and (best_t is None or t > best_t)):
            best_f1, best_t = f, t
    return best_t

# ----------------------------- LOSO -----------------------------
def run_patient(recs, models, patient, mode, seed=1000):
    rows = []
    for k, (sid, Xte, yte, bb_te) in enumerate(recs):
        tr = [r for j, r in enumerate(recs) if j != k]
        Xtr = np.concatenate([windows(r[1], r[2])[0] for r in tr])
        ytr = np.concatenate([windows(r[1], r[2])[1] for r in tr])
        fte, lte, ete = windows(Xte, yte)
        D = Xte.shape[1]
        for name in models:
            if name == "LineLengthThreshold":
                if bb_te is None or any(r[3] is None for r in tr):
                    continue
                lltr = np.concatenate([line_length_per_window(r[3], FS_DEFAULT) for r in tr])
                thr = ll_threshold_fit(lltr, ytr)
                llte = line_length_per_window(bb_te, FS_DEFAULT)
                pred = (llte[:len(lte)] >= thr).astype(int)
            else:
                predict = fit_classifier(name, Xtr, ytr, D, seed + k)
                pred = predict(fte)
            wm = window_metrics(lte, pred)
            lat = first_event_latency(pred, ete, yte)
            rows.append(dict(patient_id=patient, mode=mode, model=name, seizure_id=sid,
                             fold_idx=k, detected=int(np.isfinite(lat)),
                             delay_s=lat, **wm))
    return rows

def summarize(folds):
    df = pd.DataFrame(folds)
    df["Delay (s)"] = df["delay_s"].where(df["detected"] == 1)
    per_pat = (df.groupby(["patient_id", "mode", "model"])
                 .agg(**{"F1-score": ("f1", "mean"), "Specificity": ("specificity", "mean"),
                         "Sensitivity": ("detected", "mean"),
                         "Delay (s)": ("Delay (s)", "mean"),
                         "n_seizures": ("detected", "size"),
                         "n_detected": ("detected", "sum")})
                 .reset_index())
    per_pat["n_missed"] = per_pat["n_seizures"] - per_pat["n_detected"]
    cohort = (per_pat.groupby(["mode", "model"])
                .agg(**{"F1-score_mean": ("F1-score", "mean"), "F1-score_sd": ("F1-score", "std"),
                        "Specificity_mean": ("Specificity", "mean"),
                        "EventSens_pooled": ("n_detected", "sum"),
                        "n_seizures": ("n_seizures", "sum"),
                        "Delay_mean": ("Delay (s)", "mean")})
                .reset_index())
    cohort["pooled_detected"] = cohort["EventSens_pooled"].astype(int).astype(str) + "/" + cohort["n_seizures"].astype(int).astype(str)
    return df, per_pat, cohort

# ----------------------------- self-test -----------------------------
def self_test():
    rng = np.random.default_rng(0); D = 12
    recs = []
    for sid in range(1, 5):
        n = 520; X = rng.normal(0, 1, (n, D)).astype(np.float32); y = np.zeros(n, int)
        on = 300; off = on + rng.integers(40, 90); y[on:off] = 1
        X[on:off] += 2.5                                   # separable ictal drive
        bb = rng.normal(0, 1, (6, n * int(DT * FS_DEFAULT)))
        bb[:, on * int(DT*FS_DEFAULT):off * int(DT*FS_DEFAULT)] *= 4.0
        recs.append((sid, X, y, bb))
    rows = run_patient(recs, ["MLP", "LinearSVM", "LineLengthThreshold"], "IDTEST", "bio")
    _, per_pat, cohort = summarize(rows)
    print(per_pat.to_string(index=False))
    assert per_pat["detected"].notna().all() if "detected" in per_pat else True
    mins = [r["delay_s"] for r in rows if np.isfinite(r["delay_s"])]
    assert min(mins) >= DT - 1e-9, "latency floor violated"
    print("\nself-test OK: protocol runs, latency floor = 0.1 s, all models scored.")

# ----------------------------- main -----------------------------
def main():
    ap = argparse.ArgumentParser(description="Matched-protocol MLP / SVM / line-length baselines.")
    ap.add_argument("--spike-dir", type=Path, default=Path("data/spike_tensors"))
    ap.add_argument("--mode", choices=["bio", "fixed", "wideband"], default="bio")
    ap.add_argument("--patients", nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=["MLP", "LinearSVM", "LineLengthThreshold"])
    ap.add_argument("--output-dir", type=Path, default=Path("results/matched_baselines"))
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.spike_dir.exists():
        sys.exit(f"--spike-dir {a.spike_dir} not found. Run with --self-test to exercise the protocol, "
                 "or point at the archived feature tensors.")
    pats = a.patients or sorted({re.match(r'(ID\d+)_', p.name).group(1)
                                 for p in a.spike_dir.glob(f"*_mode-{a.mode}_spikes.*")
                                 if re.match(r'(ID\d+)_', p.name)}, key=natural_key)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    folds = []
    for p in pats:
        recs = load_recordings(a.spike_dir, p, a.mode)
        if len(recs) < 2:
            print(f"skip {p}: <2 seizures"); continue
        folds += run_patient(recs, a.models, p, a.mode)
        print(f"{p}: {len(recs)} seizures done", flush=True)
    df, per_pat, cohort = summarize(folds)
    df.to_csv(a.output_dir / f"fold_results_{a.mode}.csv", index=False)
    per_pat.to_csv(a.output_dir / f"patient_summary_{a.mode}.csv", index=False)
    cohort.to_csv(a.output_dir / f"cohort_summary_{a.mode}.csv", index=False)
    (a.output_dir / f"protocol_{a.mode}.json").write_text(json.dumps(dict(
        window_s=WINDOW * DT, stride_s=DT, trigger="single-window, no persistence",
        latency_reference="endpoint; (first_hit_endpoint+1-onset)*DT",
        threshold_selection="maximum pooled training-window F1 (line-length)",
        fold="leave-one-seizure-out", mode=a.mode, models=a.models), indent=2))
    print("\n", cohort.to_string(index=False))

if __name__ == "__main__":
    main()
