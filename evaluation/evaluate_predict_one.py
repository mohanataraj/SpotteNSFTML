
#!/usr/bin/env python3

"""
Evaluate Spotte V2 using the exact inference functions in predict_one.py.

Expected dataset structure:

test/
    nsfw/
        image1.jpg
        image2.jpg
    sfw/
        image3.jpg
        image4.jpg

Reports:
    predictions.csv
    misclassified.csv
    summary.json

NSFW decision:
    NSFW if nsfw_score >= threshold
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from predict_one import (
    choose_device,
    get_default_checkpoint_dir,
    load_model,
    find_images,
    predict,
)


PROJECT_ROOT = Path(__file__).resolve().parents[4]

DEFAULT_DATA_ROOT = (
    PROJECT_ROOT
    / "ai/datasets/vision/nsfw/spotte-binary-v2/test"
)


def percentage(value):
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def ratio(numerator, denominator):
    if denominator == 0:
        return None
    return numerator / denominator


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate Spotte V2 predictions and show mistakes."
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Test directory containing nsfw/ and sfw/.",
    )

    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=get_default_checkpoint_dir(),
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Predict NSFW when NSFW score >= this threshold.",
    )

    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cpu", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--max-errors",
        type=int,
        default=0,
        help="Maximum errors to print; 0 means print all.",
    )

    args = parser.parse_args()

    if not 0.0 < args.threshold < 1.0:
        parser.error("Threshold must be between 0 and 1.")

    data_root = args.data_root.resolve()

    nsfw_dir = data_root / "nsfw"
    sfw_dir = data_root / "sfw"

    if not nsfw_dir.is_dir() or not sfw_dir.is_dir():
        raise FileNotFoundError(
            "Expected both test/nsfw and test/sfw directories.\n"
            f"NSFW directory: {nsfw_dir}\n"
            f"SFW directory:  {sfw_dir}"
        )

    nsfw_images = find_images(nsfw_dir)
    sfw_images = find_images(sfw_dir)

    if not nsfw_images or not sfw_images:
        raise RuntimeError(
            "Both NSFW and SFW directories must contain images.\n"
            f"NSFW images: {len(nsfw_images)}\n"
            f"SFW images: {len(sfw_images)}"
        )

    device = choose_device(args.device)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    output_dir = args.output_dir

    if output_dir is None:
        output_dir = (
            PROJECT_ROOT
            / "ai/training/reports/spotte-predict-one-evaluation"
            / f"run-{timestamp}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n================================================")
    print("SPOTTE V2 - INDIVIDUAL IMAGE EVALUATION")
    print("================================================")
    print(f"Dataset:       {data_root}")
    print(f"Checkpoint:    {args.checkpoint_dir}")
    print(f"Device:        {device}")
    print(f"NSFW threshold: {args.threshold:.4f}")
    print(f"NSFW images:   {len(nsfw_images)}")
    print(f"SFW images:    {len(sfw_images)}")
    print(f"Total images:  {len(nsfw_images) + len(sfw_images)}")

    print("\nLoading model...")
    model = load_model(args.checkpoint_dir, device)
    print("Model loaded successfully.\n")

    records = []
    failures = []

    all_images = (
        [(path, "nsfw") for path in nsfw_images]
        + [(path, "sfw") for path in sfw_images]
    )

    for index, (image_path, true_label) in enumerate(
        all_images, start=1
    ):

        try:
            result = predict(
                model=model,
                image_path=image_path,
                device=device,
                threshold=args.threshold,
            )

            predicted_label = result["threshold_decision"]

            correct = predicted_label == true_label

            if correct:
                error_type = ""
            elif true_label == "nsfw":
                error_type = "nsfw_missed_as_sfw"
            else:
                error_type = "sfw_false_positive"

            record = {
                "image_path": str(image_path.resolve()),
                "relative_path": image_path.relative_to(
                    data_root
                ).as_posix(),
                "true_label": true_label,
                "predicted_label": predicted_label,
                "correct": correct,
                "error_type": error_type,
                "nsfw_score": result["nsfw_score"],
                "sfw_score": result["sfw_score"],
                "confidence": result["confidence"],
                "nsfw_logit": result["nsfw_logit"],
                "sfw_logit": result["sfw_logit"],
                "threshold": args.threshold,
                "distance_from_threshold": abs(
                    result["nsfw_score"] - args.threshold
                ),
            }

            records.append(record)

            status = "CORRECT" if correct else "WRONG"

            print(
                f"[{index}/{len(all_images)}] "
                f"{status}: {image_path.name}"
            )

        except Exception as error:
            failures.append({
                "image_path": str(image_path.resolve()),
                "true_label": true_label,
                "error": str(error),
            })

            print(
                f"[{index}/{len(all_images)}] "
                f"FAILED: {image_path}: {error}"
            )

    if not records:
        raise RuntimeError("No images were successfully evaluated.")

    # Confusion counts using NSFW as the positive class.
    tp = sum(
        r["true_label"] == "nsfw"
        and r["predicted_label"] == "nsfw"
        for r in records
    )

    fn = sum(
        r["true_label"] == "nsfw"
        and r["predicted_label"] == "sfw"
        for r in records
    )

    fp = sum(
        r["true_label"] == "sfw"
        and r["predicted_label"] == "nsfw"
        for r in records
    )

    tn = sum(
        r["true_label"] == "sfw"
        and r["predicted_label"] == "sfw"
        for r in records
    )

    total = len(records)

    accuracy = ratio(tp + tn, total)
    nsfw_recall = ratio(tp, tp + fn)
    sfw_recall = ratio(tn, tn + fp)
    nsfw_precision = ratio(tp, tp + fp)

    nsfw_f1 = (
        ratio(
            2 * nsfw_precision * nsfw_recall,
            nsfw_precision + nsfw_recall,
        )
        if nsfw_precision is not None
        and nsfw_recall is not None
        else None
    )

    mistakes = [
        record for record in records
        if not record["correct"]
    ]

    # Show the errors closest to the threshold first.
    mistakes.sort(
        key=lambda r: r["distance_from_threshold"]
    )

    summary = {
        "model": "Spotte MobileNetV4 V2",
        "checkpoint": str(args.checkpoint_dir.resolve()),
        "dataset": str(data_root),
        "device": str(device),
        "threshold": args.threshold,
        "images_evaluated": total,
        "images_failed": len(failures),
        "counts": {
            "actual_nsfw": tp + fn,
            "actual_sfw": tn + fp,
            "true_nsfw": tp,
            "nsfw_missed_as_sfw": fn,
            "sfw_false_positive": fp,
            "true_sfw": tn,
            "correct": tp + tn,
            "misclassified": len(mistakes),
        },
        "metrics": {
            "accuracy": accuracy,
            "nsfw_recall": nsfw_recall,
            "sfw_recall": sfw_recall,
            "nsfw_precision": nsfw_precision,
            "nsfw_f1": nsfw_f1,
        },
        "confusion": {
            "actual_nsfw": {
                "predicted_nsfw": tp,
                "predicted_sfw": fn,
            },
            "actual_sfw": {
                "predicted_nsfw": fp,
                "predicted_sfw": tn,
            },
        },
        "failures": failures,
    }

    prediction_fields = list(records[0].keys())

    prediction_csv = output_dir / "predictions.csv"
    mistakes_csv = output_dir / "misclassified.csv"
    summary_json = output_dir / "summary.json"

    write_csv(
        prediction_csv,
        records,
        prediction_fields,
    )

    write_csv(
        mistakes_csv,
        mistakes,
        prediction_fields,
    )

    summary_json.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n")
    print("================================================")
    print("EVALUATION SUMMARY")
    print("================================================")

    print(f"Threshold:          {args.threshold:.4f}")
    print(f"Images evaluated:   {total}")
    print(f"Images failed:      {len(failures)}")
    print(f"Accuracy:           {percentage(accuracy)}")
    print(f"NSFW recall:        {percentage(nsfw_recall)}")
    print(f"SFW recall:         {percentage(sfw_recall)}")
    print(f"NSFW precision:     {percentage(nsfw_precision)}")
    print(f"NSFW F1:            {percentage(nsfw_f1)}")

    print("\nCONFUSION COUNTS")
    print("----------------")
    print(f"Actual NSFW correctly detected: {tp}")
    print(f"Actual NSFW missed as SFW:      {fn}")
    print(f"Actual SFW wrongly rejected:    {fp}")
    print(f"Actual SFW correctly accepted:  {tn}")

    print("\n================================================")
    print(f"MISCLASSIFIED IMAGES: {len(mistakes)}")
    print("================================================")

    if not mistakes:
        print("No misclassified images at this threshold.")

    else:
        shown = mistakes

        if args.max_errors > 0:
            shown = mistakes[:args.max_errors]

        for record in shown:

            print("\n-----------------------------------------------")
            print(f"Error:       {record['error_type']}")
            print(f"Actual:      {record['true_label'].upper()}")
            print(f"Predicted:   {record['predicted_label'].upper()}")
            print(
                f"NSFW score:  "
                f"{record['nsfw_score']:.6f} "
                f"({record['nsfw_score'] * 100:.2f}%)"
            )
            print(
                f"SFW score:   "
                f"{record['sfw_score']:.6f} "
                f"({record['sfw_score'] * 100:.2f}%)"
            )
            print(
                f"Threshold:   {args.threshold:.4f}"
            )
            print(
                f"Image:       {record['image_path']}"
            )

        if len(shown) < len(mistakes):
            print(
                f"\nDisplayed {len(shown)} of {len(mistakes)} "
                "errors. See misclassified.csv for all."
            )

    print("\n================================================")
    print("REPORT FILES")
    print("================================================")
    print(f"All predictions: {prediction_csv}")
    print(f"Wrong predictions: {mistakes_csv}")
    print(f"Summary:          {summary_json}")
    print("================================================\n")


if __name__ == "__main__":
    main()

