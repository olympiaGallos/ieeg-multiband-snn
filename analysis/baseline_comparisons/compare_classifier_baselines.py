"""Summarize classifier results and compare each configuration to one reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


METRICS = ["F1-score", "Accuracy", "Sensitivity", "Specificity", "Delay (s)"]


def holm_adjust(p_values: list[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def parse_config(value: str) -> tuple[str, str]:
    if ":" not in value:
        raise argparse.ArgumentTypeError("Configuration must be ENCODING:MODEL")
    return tuple(value.split(":", 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient-results", type=Path, required=True,
                        help="Long-form per-patient metrics CSV")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--reference", type=parse_config, default=("Multiband", "SNN"),
                        help="Reference as ENCODING:MODEL; default Multiband:SNN")
    args = parser.parse_args()

    frame = pd.read_csv(args.patient_results)
    required = {"patient_id", "Encoding", "model", *METRICS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame.duplicated(["patient_id", "Encoding", "model"]).any():
        raise ValueError("Expected one row per patient/configuration")
    for metric in METRICS:
        frame[metric] = pd.to_numeric(frame[metric], errors="coerce")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    grouped = frame.groupby(["Encoding", "model"], sort=True, dropna=False)
    summary_rows = []
    for (encoding, model), group in grouped:
        row = {"Encoding": encoding, "model": model, "n_patients": group.patient_id.nunique()}
        for metric in METRICS:
            values = group[metric].dropna()
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(args.output_dir / "cohort_summary.csv", index=False)

    ref_encoding, ref_model = args.reference
    reference = frame[(frame.Encoding == ref_encoding) & (frame.model == ref_model)]
    if reference.empty:
        raise ValueError(f"Reference {ref_encoding}:{ref_model} is absent from the input")
    reference = reference.set_index("patient_id")
    comparison_rows = []
    for (encoding, model), group in grouped:
        if (encoding, model) == args.reference:
            continue
        candidate = group.set_index("patient_id")
        shared = sorted(set(reference.index) & set(candidate.index))
        if len(shared) < 2:
            continue
        for metric in METRICS:
            a = pd.to_numeric(reference.loc[shared, metric], errors="coerce")
            b = pd.to_numeric(candidate.loc[shared, metric], errors="coerce")
            valid = a.notna() & b.notna()
            differences = (a[valid] - b[valid]).to_numpy(dtype=float)
            if not len(differences):
                continue
            if np.all(differences == 0):
                p_value, method = 1.0, "all paired differences zero"
            else:
                result = wilcoxon(differences, alternative="two-sided", method="auto")
                p_value, method = float(result.pvalue), "scipy wilcoxon (auto)"
            comparison_rows.append({
                "reference_encoding": ref_encoding,
                "reference_model": ref_model,
                "comparison_encoding": encoding,
                "comparison_model": model,
                "metric": metric,
                "n_paired_patients": int(valid.sum()),
                "mean_difference_reference_minus_comparison": float(np.mean(differences)),
                "median_difference_reference_minus_comparison": float(np.median(differences)),
                "p_raw": p_value,
                "test": method,
            })

    comparisons = pd.DataFrame(comparison_rows)
    if not comparisons.empty:
        comparisons["p_holm_within_metric"] = np.nan
        for _metric, indices in comparisons.groupby("metric").groups.items():
            comparisons.loc[indices, "p_holm_within_metric"] = holm_adjust(
                comparisons.loc[indices, "p_raw"].tolist()
            )
    comparisons.to_csv(args.output_dir / "paired_comparisons.csv", index=False)
    protocol = {
        "input": str(args.patient_results.resolve()),
        "reference": {"encoding": ref_encoding, "model": ref_model},
        "required_columns": sorted(required),
        "paired_test": "two-sided Wilcoxon signed-rank; scipy method=auto",
        "multiplicity": "Holm adjustment separately within each metric family",
        "n_comparisons": len(comparisons),
        "note": "Input rows come from the selected patient-level CSV; verify authorization before redistributing any resulting tables.",
    }
    (args.output_dir / "comparison_protocol.json").write_text(json.dumps(protocol, indent=2))
    print(f"Wrote summary and {len(comparisons)} paired contrasts to {args.output_dir}")


if __name__ == "__main__":
    main()
