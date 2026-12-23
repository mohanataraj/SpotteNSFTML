#!/usr/bin/env python3
"""Analyze Spotte evaluation predictions without rerunning model inference.

Input: predictions.csv produced by evaluate_predict_one.py.
Outputs:
  threshold_sweep.csv             metrics at each requested NSFW threshold
  source_breakdown.csv            per-source confusion counts and metrics
  source_error_breakdown.csv      mistakes grouped by error type and source
  misclassified_at_threshold.csv  errors at the selected threshold
  analysis_summary.json           machine-readable summary
  analysis_report.txt              readable console-style report

Expected prediction columns include: true_label, nsfw_score, relative_path.
The source name is inferred from paths such as nsfw/cashbox_l3/image.jpg.
Images directly inside nsfw/ or sfw/ are grouped as base_v2_root by default.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any


def safe_div(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100:.2f}%"


def parse_thresholds(raw: str, selected: float) -> list[float]:
    values: list[float] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            value = float(item)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid threshold: {item}") from exc
        if not 0.0 < value < 1.0:
            raise argparse.ArgumentTypeError(f"Threshold must be between 0 and 1: {value}")
        if value not in values:
            values.append(value)
    if selected not in values:
        values.append(selected)
    return sorted(values)


def infer_source(relative_path: str, source_depth: int, base_source_name: str) -> str:
    """Infer source folder beneath nsfw/ or sfw/ using POSIX-style CSV paths."""
    parts = PurePosixPath(relative_path.replace("\\", "/")).parts
    class_index = next(
        (i for i, part in enumerate(parts) if part.lower() in {"nsfw", "sfw"}),
        None,
    )
    if class_index is None:
        return base_source_name
    source_index = class_index + source_depth
    # The final path component is the filename, not a source folder.
    if source_index < len(parts) - 1:
        return parts[source_index]
    return base_source_name


def classification_counts(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    tp = fn = fp = tn = 0
    for row in rows:
        actual = row["true_label"]
        predicted = "nsfw" if row["nsfw_score"] >= threshold else "sfw"
        if actual == "nsfw" and predicted == "nsfw":
            tp += 1
        elif actual == "nsfw" and predicted == "sfw":
            fn += 1
        elif actual == "sfw" and predicted == "nsfw":
            fp += 1
        else:
            tn += 1

    total = tp + fn + fp + tn
    accuracy = safe_div(tp + tn, total)
    nsfw_recall = safe_div(tp, tp + fn)
    sfw_recall = safe_div(tn, tn + fp)
    nsfw_precision = safe_div(tp, tp + fp)
    nsfw_f1 = (
        safe_div(2 * nsfw_precision * nsfw_recall, nsfw_precision + nsfw_recall)
        if nsfw_precision is not None and nsfw_recall is not None
        else None
    )
    balanced_accuracy = (
        (nsfw_recall + sfw_recall) / 2
        if nsfw_recall is not None and sfw_recall is not None
        else None
    )

    return {
        "threshold": threshold,
        "images": total,
        "tp_nsfw_correct": tp,
        "fn_nsfw_missed_as_sfw": fn,
        "fp_sfw_rejected_as_nsfw": fp,
        "tn_sfw_correct": tn,
        "accuracy": accuracy,
        "nsfw_recall": nsfw_recall,
        "sfw_recall": sfw_recall,
        "nsfw_precision": nsfw_precision,
        "nsfw_f1": nsfw_f1,
        "balanced_accuracy": balanced_accuracy,
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze Spotte predictions: threshold trade-offs and source-level mistakes."
    )
    parser.add_argument("--predictions", type=Path, required=True, help="predictions.csv from evaluate_predict_one.py")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for analysis reports")
    parser.add_argument("--threshold", type=float, default=0.50, help="Threshold used for source/error breakdown")
    parser.add_argument(
        "--thresholds",
        default="0.30,0.35,0.40,0.45,0.50,0.55,0.60",
        help="Comma-separated thresholds for sweep",
    )
    parser.add_argument(
        "--source-depth",
        type=int,
        default=1,
        help="Folder depth below nsfw/ or sfw/ used as source (default: first folder)",
    )
    parser.add_argument("--base-source-name", default="base_v2_root", help="Name for images directly inside nsfw/ or sfw/")
    args = parser.parse_args()

    if not 0.0 < args.threshold < 1.0:
        parser.error("--threshold must be between 0 and 1")
    if args.source_depth < 1:
        parser.error("--source-depth must be at least 1")

    predictions_path = args.predictions.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Predictions CSV not found: {predictions_path}")

    with predictions_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"true_label", "nsfw_score", "relative_path"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "predictions.csv is missing required columns: " + ", ".join(sorted(missing))
            )
        raw_rows = list(reader)

    rows: list[dict[str, Any]] = []
    skipped = 0
    for line_number, row in enumerate(raw_rows, start=2):
        label = (row.get("true_label") or "").strip().lower()
        if label not in {"nsfw", "sfw"}:
            skipped += 1
            continue
        try:
            score = float(row["nsfw_score"])
        except (TypeError, ValueError):
            raise ValueError(f"Invalid nsfw_score on CSV line {line_number}: {row.get('nsfw_score')}")
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"nsfw_score must be finite and between 0 and 1 on line {line_number}")

        relative_path = row.get("relative_path") or row.get("image_path") or ""
        source = infer_source(relative_path, args.source_depth, args.base_source_name)
        rows.append({
            **row,
            "true_label": label,
            "nsfw_score": score,
            "relative_path": relative_path,
            "source": source,
        })

    if not rows:
        raise RuntimeError("No valid prediction rows were found.")

    thresholds = parse_thresholds(args.thresholds, args.threshold)
    sweep = [classification_counts(rows, threshold) for threshold in thresholds]
    selected_metrics = classification_counts(rows, args.threshold)

    # Source-level metrics and error breakdown at the selected threshold.
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    error_counter: Counter[tuple[str, str]] = Counter()
    mistakes: list[dict[str, Any]] = []
    for row in rows:
        predicted = "nsfw" if row["nsfw_score"] >= args.threshold else "sfw"
        correct = predicted == row["true_label"]
        if correct:
            error_type = ""
        elif row["true_label"] == "nsfw":
            error_type = "nsfw_missed_as_sfw"
        else:
            error_type = "sfw_false_positive"

        enriched = {
            **row,
            "predicted_at_selected_threshold": predicted,
            "correct_at_selected_threshold": correct,
            "error_type_at_selected_threshold": error_type,
            "distance_from_threshold": abs(row["nsfw_score"] - args.threshold),
        }
        by_source[row["source"]].append(enriched)
        if error_type:
            error_counter[(error_type, row["source"])] += 1
            mistakes.append(enriched)

    source_rows: list[dict[str, Any]] = []
    for source, source_images in sorted(by_source.items()):
        metrics = classification_counts(source_images, args.threshold)
        source_rows.append({
            "source": source,
            "images": metrics["images"],
            "actual_nsfw": metrics["tp_nsfw_correct"] + metrics["fn_nsfw_missed_as_sfw"],
            "actual_sfw": metrics["tn_sfw_correct"] + metrics["fp_sfw_rejected_as_nsfw"],
            "nsfw_correct": metrics["tp_nsfw_correct"],
            "nsfw_missed_as_sfw": metrics["fn_nsfw_missed_as_sfw"],
            "sfw_rejected_as_nsfw": metrics["fp_sfw_rejected_as_nsfw"],
            "sfw_correct": metrics["tn_sfw_correct"],
            "accuracy": metrics["accuracy"],
            "nsfw_recall": metrics["nsfw_recall"],
            "sfw_recall": metrics["sfw_recall"],
            "nsfw_precision": metrics["nsfw_precision"],
        })

    source_error_rows = [
        {"error_type": error_type, "source": source, "count": count}
        for (error_type, source), count in sorted(
            error_counter.items(), key=lambda item: (-item[1], item[0][0], item[0][1])
        )
    ]

    mistakes.sort(key=lambda row: row["distance_from_threshold"])
    # Retain original prediction fields plus source and selected-threshold decision.
    mistake_fields = list(dict.fromkeys(
        list(rows[0].keys())
        + ["predicted_at_selected_threshold", "correct_at_selected_threshold",
           "error_type_at_selected_threshold", "distance_from_threshold"]
    ))

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "threshold_sweep.csv", sweep)
    write_csv(output_dir / "source_breakdown.csv", source_rows)
    write_csv(
        output_dir / "source_error_breakdown.csv",
        source_error_rows,
        ["error_type", "source", "count"],
    )
    write_csv(output_dir / "misclassified_at_threshold.csv", mistakes, mistake_fields)

    evaluation_summary_path = predictions_path.parent / "summary.json"
    evaluation_summary = None
    if evaluation_summary_path.is_file():
        try:
            evaluation_summary = json.loads(evaluation_summary_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            evaluation_summary = None

    summary = {
        "predictions_csv": str(predictions_path),
        "selected_threshold": args.threshold,
        "thresholds_evaluated": thresholds,
        "images_analyzed": len(rows),
        "rows_skipped_invalid_label": skipped,
        "source_depth": args.source_depth,
        "base_source_name": args.base_source_name,
        "selected_threshold_metrics": selected_metrics,
        "source_breakdown": source_rows,
        "source_error_breakdown": source_error_rows,
        "evaluation_summary_if_available": evaluation_summary,
    }
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    report_lines = [
        "SPOTTE EVALUATION ANALYSIS",
        "==========================",
        f"Predictions: {predictions_path}",
        f"Images analyzed: {len(rows)}",
        f"Selected threshold: {args.threshold:.2f}",
        "",
        "THRESHOLD SWEEP",
        "---------------",
        f"{'Threshold':>9} {'Accuracy':>10} {'NSFW recall':>12} {'SFW recall':>11} {'Precision':>10} {'NSFW missed':>12} {'SFW rejected':>13}",
    ]
    for metric in sweep:
        report_lines.append(
            f"{metric['threshold']:9.2f} {pct(metric['accuracy']):>10} "
            f"{pct(metric['nsfw_recall']):>12} {pct(metric['sfw_recall']):>11} "
            f"{pct(metric['nsfw_precision']):>10} "
            f"{metric['fn_nsfw_missed_as_sfw']:12} {metric['fp_sfw_rejected_as_nsfw']:13}"
        )
    report_lines += [
        "",
        f"SOURCE ERROR BREAKDOWN at threshold {args.threshold:.2f}",
        "-" * 62,
        f"{'ERROR':30} {'SOURCE':25} {'COUNT':>7}",
    ]
    if source_error_rows:
        for item in source_error_rows:
            report_lines.append(f"{item['error_type']:30} {item['source']:25} {item['count']:7}")
    else:
        report_lines.append("No errors at selected threshold.")
    report_lines += [
        "",
        "SOURCE METRICS",
        "--------------",
        f"{'SOURCE':30} {'IMAGES':>8} {'NSFW miss':>10} {'SFW reject':>11} {'ACCURACY':>10}",
    ]
    for item in sorted(source_rows, key=lambda x: x["images"], reverse=True):
        report_lines.append(
            f"{item['source']:30} {item['images']:8} "
            f"{item['nsfw_missed_as_sfw']:10} {item['sfw_rejected_as_nsfw']:11} "
            f"{pct(item['accuracy']):>10}"
        )
    report_lines += [
        "",
        "OUTPUT FILES",
        "------------",
        f"{output_dir / 'threshold_sweep.csv'}",
        f"{output_dir / 'source_breakdown.csv'}",
        f"{output_dir / 'source_error_breakdown.csv'}",
        f"{output_dir / 'misclassified_at_threshold.csv'}",
        f"{output_dir / 'analysis_summary.json'}",
    ]
    report_text = "\n".join(report_lines) + "\n"
    (output_dir / "analysis_report.txt").write_text(report_text, encoding="utf-8")
    print(report_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
