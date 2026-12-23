#!/usr/bin/env python3
"""Build a deterministic Spotte SFW/NSFW dataset from DeepGHS and reviewed images.

The generated dataset has four mutually exclusive splits:
  train       model fitting
  calibration static INT8 post-training quantization calibration only
  val         model/threshold selection
  test        final untouched evaluation

Conservative automatic DeepGHS mapping:
  neutral -> sfw
  porn    -> nsfw
  hentai  -> nsfw

`sexy` and `drawing` are written to review_queue.csv and are NOT silently
assigned. Human-reviewed files are added from spotte-reviewed/{sfw,nsfw}.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
PROJECT_ROOT = Path.cwd().parent
DEEPGHS_ROOT = PROJECT_ROOT / "ai/datasets/vision/nsfw/public-deepghs/extracted/nsfw_dataset_v1"
REVIEWED_ROOT = PROJECT_ROOT / "ai/datasets/vision/nsfw/spotte-reviewed"
OUTPUT_ROOT = PROJECT_ROOT / "ai/datasets/vision/nsfw/spotte-binary-v1"

AUTO_MAP = {"neutral": "sfw", "porn": "nsfw", "hentai": "nsfw"}
REVIEW_CATEGORIES = {"sexy", "drawing", "drawings"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_files(directory: Path):
    if not directory.exists():
        return
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def find_category_dirs(root: Path):
    wanted = set(AUTO_MAP) | REVIEW_CATEGORIES
    found = {}
    for path in root.rglob("*"):
        if path.is_dir() and path.name.lower() in wanted:
            key = path.name.lower()
            if key not in found or len(path.parts) < len(found[key].parts):
                found[key] = path
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Delete and rebuild only the generated output folder")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--val", type=float, default=0.10)
    parser.add_argument("--test", type=float, default=0.10)
    parser.add_argument("--calibration", type=float, default=0.05)
    args = parser.parse_args()

    train_ratio = 1.0 - args.val - args.test - args.calibration
    if min(args.val, args.test, args.calibration, train_ratio) <= 0:
        raise SystemExit("Split ratios must be positive and total less than 1")
    if not DEEPGHS_ROOT.is_dir():
        raise SystemExit(f"DeepGHS directory not found: {DEEPGHS_ROOT}")

    category_dirs = find_category_dirs(DEEPGHS_ROOT)
    missing = sorted(set(AUTO_MAP) - set(category_dirs))
    if missing:
        raise SystemExit(f"Missing DeepGHS folders: {missing}. Found: {category_dirs}")

    if OUTPUT_ROOT.exists():
        if not args.force:
            raise SystemExit(
                f"Output already exists: {OUTPUT_ROOT}\n"
                "Use --force to rebuild it. Only the generated spotte-binary-v1 folder is deleted."
            )
        shutil.rmtree(OUTPUT_ROOT)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    review_rows = []
    records = []
    seen_hashes: dict[str, tuple[str, str]] = {}
    conflicting_hashes = set()
    duplicate_conflicts = []

    def add_source(path: Path, label: str, source_category: str, source_kind: str):
        digest = sha256_file(path)
        previous = seen_hashes.get(digest)
        if previous:
            previous_label, previous_path = previous
            if previous_label != label:
                conflicting_hashes.add(digest)
                duplicate_conflicts.append((str(path), previous_path, label, previous_label, digest))
            return
        seen_hashes[digest] = (label, str(path.resolve()))
        records.append({
            "path": path,
            "label": label,
            "source_category": source_category,
            "source_kind": source_kind,
            "sha256": digest,
        })

    for category, label in AUTO_MAP.items():
        for path in image_files(category_dirs[category]):
            add_source(path, label, category, "deepghs_auto_mapped")

    for category in sorted(REVIEW_CATEGORIES):
        folder = category_dirs.get(category)
        if folder:
            for path in image_files(folder):
                review_rows.append({
                    "source_category": category,
                    "image_path": str(path.resolve()),
                    "decision": "",
                    "reviewer": "",
                    "notes": "Choose sfw/nsfw only after checking Spotte policy; otherwise exclude.",
                })

    for label in ("sfw", "nsfw"):
        folder = REVIEWED_ROOT / label
        for path in image_files(folder):
            add_source(path, label, "human_reviewed", "human_reviewed")

    with (OUTPUT_ROOT / "review_queue.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["source_category", "image_path", "decision", "reviewer", "notes"])
        writer.writeheader()
        writer.writerows(review_rows)

    if duplicate_conflicts:
        with (OUTPUT_ROOT / "duplicate_label_conflicts.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["image_path", "duplicate_of", "new_label", "existing_label", "sha256"])
            writer.writerows(duplicate_conflicts)

    by_label = defaultdict(list)
    for record in records:
        if record["sha256"] not in conflicting_hashes:
            by_label[record["label"]].append(record)

    for label in ("nsfw", "sfw"):
        if len(by_label[label]) < 40:
            raise SystemExit(
                f"Only {len(by_label[label])} usable {label} examples. Add reviewed examples; "
                "at least 40 per class are required for a basic train/calibration/validation/test split."
            )

    manifest_rows = []
    split_counts = {}
    for class_index, label in enumerate(("nsfw", "sfw")):
        items = list(by_label[label])
        random.Random(args.seed + class_index).shuffle(items)
        n = len(items)
        n_val = max(1, int(n * args.val))
        n_test = max(1, int(n * args.test))
        n_cal = max(1, int(n * args.calibration))
        n_train = n - n_val - n_test - n_cal
        if n_train < 1:
            raise SystemExit(f"Not enough {label} examples for requested splits ({n} total).")

        partitions = {
            "train": items[:n_train],
            "calibration": items[n_train:n_train + n_cal],
            "val": items[n_train + n_cal:n_train + n_cal + n_val],
            "test": items[n_train + n_cal + n_val:],
        }
        for split, split_records in partitions.items():
            split_counts[(split, label)] = len(split_records)
            target_dir = OUTPUT_ROOT / split / label
            target_dir.mkdir(parents=True, exist_ok=True)
            for item in split_records:
                filename = f"{item['sha256'][:16]}{item['path'].suffix.lower()}"
                target = target_dir / filename
                shutil.copy2(item["path"], target)
                manifest_rows.append({
                    "split": split,
                    "label": label,
                    "filename": filename,
                    "sha256": item["sha256"],
                    "source_category": item["source_category"],
                    "source_kind": item["source_kind"],
                    "source_path": str(item["path"].resolve()),
                    "image_rights_status": "MUST_BE_VERIFIED_BEFORE_COMMERCIAL_USE",
                })

    manifest_fields = ["split", "label", "filename", "sha256", "source_category", "source_kind", "source_path", "image_rights_status"]
    with (OUTPUT_ROOT / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=manifest_fields)
        writer.writeheader()
        writer.writerows(manifest_rows)

    summary = {
        "seed": args.seed,
        "split_ratios_requested": {
            "train": train_ratio,
            "calibration": args.calibration,
            "val": args.val,
            "test": args.test,
        },
        "counts": {f"{split}_{label}": count for (split, label), count in split_counts.items()},
        "auto_mapping": AUTO_MAP,
        "review_categories": sorted(REVIEW_CATEGORIES),
        "exact_duplicate_label_conflicts": len(duplicate_conflicts),
        "image_rights_status": "MUST_BE_VERIFIED_BEFORE_COMMERCIAL_USE",
    }
    (OUTPUT_ROOT / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\nDataset preparation complete")
    print(f"Output: {OUTPUT_ROOT}")
    print(f"Review queue: {OUTPUT_ROOT / 'review_queue.csv'}")
    print(f"Ambiguous images requiring review: {len(review_rows):,}")
    print(f"Exact duplicate label conflicts: {len(duplicate_conflicts):,}")
    print("\nCounts by split/class:")
    for split in ("train", "calibration", "val", "test"):
        print(f"  {split:12} nsfw={split_counts[(split, 'nsfw')]:,}  sfw={split_counts[(split, 'sfw')]:,}")
    print("\nCalibration images are held out from training, validation and final test.")
    print("Verify image rights and manually inspect swimwear/nudity labels before commercial use.")


if __name__ == "__main__":
    main()
