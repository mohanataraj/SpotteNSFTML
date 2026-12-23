#!/usr/bin/env python3
"""Reusable Spotte binary dataset + MobileNetV4 train/export pipeline.

Flat layout: helper scripts are resolved beside this file; data/checkpoint paths are supplied as arguments.
The pipeline preserves a prepared base dataset, adds repeatable SFW/NSFW
source directories, deduplicates by SHA-256, creates deterministic splits for
new images, and optionally calls the existing V2 trainer and exporter.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover - environment diagnostic
    raise SystemExit(
        "Pillow is required. Activate the existing .venv-training environment "
        "or run v2/setup_and_download_v2.sh first."
    ) from exc

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "calibration", "val", "test")
CLASS_NAMES = ("nsfw", "sfw")  # ImageFolder sorts these alphabetically: nsfw=0, sfw=1.
SPLIT_RATIOS = {"train": 0.75, "calibration": 0.05, "val": 0.10}


@dataclass(frozen=True)
class Source:
    name: str
    label: str
    path: Path


@dataclass
class ImageRecord:
    source: str
    label: str
    path: Path
    digest: str
    width: int
    height: int
    suffix: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_name(value: str, what: str) -> str:
    value = value.strip().lower()
    if not value or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", value):
        raise ValueError(
            f"Invalid {what} '{value}'. Use 1-64 lowercase letters, digits, '_' or '-'; "
            "the first character must be a letter or digit."
        )
    return value


def parse_source(value: str, label: str) -> Source:
    if "=" not in value:
        raise ValueError(f"Expected --{label} name=/absolute/or/relative/path, got: {value}")
    name, raw_path = value.split("=", 1)
    name = safe_name(name, "source name")
    if not raw_path.strip():
        raise ValueError(f"Source '{name}' has an empty path.")
    path = Path(raw_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Source directory does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Source path must be a directory: {path}")
    return Source(name=name, label=label, path=path)


def iter_image_paths(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and not any(part.startswith(".") for part in p.parts)
    )


def inspect_image(path: Path) -> tuple[int, int]:
    """Fully decode enough to reject broken image files; return width,height."""
    if path.stat().st_size <= 0:
        raise ValueError("empty file")
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        width, height = image.size
        if width < 1 or height < 1:
            raise ValueError(f"invalid dimensions {width}x{height}")
        image.load()
    return width, height


def ensure_base_dataset(base: Path) -> None:
    if not base.is_dir():
        raise FileNotFoundError(f"Base dataset directory not found: {base}")
    for split in SPLITS:
        for label in CLASS_NAMES:
            folder = base / split / label
            if not folder.is_dir():
                raise FileNotFoundError(
                    f"Base dataset is missing {split}/{label}: {folder}\n"
                    "Expected train, calibration, val and test, each with nsfw and sfw folders."
                )


def collect_base_hashes(base: Path) -> tuple[dict[str, tuple[str, str]], dict[str, int]]:
    """Map digest -> (label, path); fail if base itself has cross-label collisions."""
    hashes: dict[str, tuple[str, str]] = {}
    counts = Counter()
    for split in SPLITS:
        for label in CLASS_NAMES:
            for path in iter_image_paths(base / split / label):
                digest = sha256_file(path)
                counts[(split, label)] += 1
                previous = hashes.get(digest)
                if previous and previous[0] != label:
                    raise RuntimeError(
                        "Base dataset already contains the same exact image under conflicting labels:\n"
                        f"  {previous[0]}: {previous[1]}\n  {label}: {path}"
                    )
                if not previous:
                    hashes[digest] = (label, str(path))
    return hashes, {f"{split}_{label}": counts[(split, label)] for split in SPLITS for label in CLASS_NAMES}


def collect_sources(
    sources: list[Source],
    base_hashes: dict[str, tuple[str, str]],
) -> tuple[dict[str, list[ImageRecord]], list[dict[str, str]], list[dict[str, str]], dict[str, dict[str, int]]]:
    """Read sources, validate, deduplicate against base and earlier source groups."""
    groups: dict[str, list[ImageRecord]] = {}
    duplicate_rows: list[dict[str, str]] = []
    rejected_rows: list[dict[str, str]] = []
    source_stats: dict[str, dict[str, int]] = {}
    seen_new: dict[str, tuple[str, str, str]] = {}

    for source in sources:
        paths = iter_image_paths(source.path)
        valid: list[ImageRecord] = []
        local_seen: set[str] = set()
        invalid_count = 0
        duplicate_count = 0
        for path in paths:
            try:
                width, height = inspect_image(path)
                digest = sha256_file(path)
            except Exception as exc:
                invalid_count += 1
                rejected_rows.append({
                    "source": source.name,
                    "label": source.label,
                    "path": str(path),
                    "reason": f"{type(exc).__name__}: {exc}",
                })
                continue

            base_match = base_hashes.get(digest)
            if base_match:
                if base_match[0] != source.label:
                    raise RuntimeError(
                        "Exact duplicate has conflicting labels between base dataset and new source:\n"
                        f"  base label={base_match[0]} path={base_match[1]}\n"
                        f"  new label={source.label} path={path}\n"
                        "Resolve the label conflict before building."
                    )
                duplicate_count += 1
                duplicate_rows.append({
                    "source": source.name, "label": source.label, "path": str(path),
                    "duplicate_of": base_match[1], "reason": "same_sha256_as_base_dataset",
                })
                continue

            previous_new = seen_new.get(digest)
            if previous_new:
                prev_label, prev_source, prev_path = previous_new
                if prev_label != source.label:
                    raise RuntimeError(
                        "Exact duplicate has conflicting labels between new sources:\n"
                        f"  {prev_label} source={prev_source} path={prev_path}\n"
                        f"  {source.label} source={source.name} path={path}\n"
                        "Resolve the label conflict before building."
                    )
                duplicate_count += 1
                duplicate_rows.append({
                    "source": source.name, "label": source.label, "path": str(path),
                    "duplicate_of": prev_path, "reason": "same_sha256_as_another_new_source",
                })
                continue

            if digest in local_seen:
                duplicate_count += 1
                duplicate_rows.append({
                    "source": source.name, "label": source.label, "path": str(path),
                    "duplicate_of": "same source group", "reason": "same_sha256_within_source",
                })
                continue

            local_seen.add(digest)
            seen_new[digest] = (source.label, source.name, str(path))
            valid.append(ImageRecord(
                source=source.name, label=source.label, path=path, digest=digest,
                width=width, height=height, suffix=path.suffix.lower() or ".jpg",
            ))

        groups[source.name] = valid
        source_stats[source.name] = {
            "label": source.label,
            "files_found": len(paths),
            "valid_unique_added": len(valid),
            "invalid_rejected": invalid_count,
            "exact_duplicates_skipped": duplicate_count,
        }
    return groups, duplicate_rows, rejected_rows, source_stats


def deterministic_split(records: list[ImageRecord], seed: int, source_name: str) -> dict[str, list[ImageRecord]]:
    ordered = sorted(
        records,
        key=lambda r: hashlib.sha256(f"{seed}:{source_name}:{r.digest}".encode("utf-8")).hexdigest(),
    )
    n = len(ordered)
    n_train = int(n * SPLIT_RATIOS["train"])
    n_cal = int(n * SPLIT_RATIOS["calibration"])
    n_val = int(n * SPLIT_RATIOS["val"])
    # Remainder goes to test, preserving the requested 75/5/10/10 ratio.
    return {
        "train": ordered[:n_train],
        "calibration": ordered[n_train:n_train + n_cal],
        "val": ordered[n_train + n_cal:n_train + n_cal + n_val],
        "test": ordered[n_train + n_cal + n_val:],
    }


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def validate_output_dataset(dataset: Path) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        counts[split] = {}
        for label in CLASS_NAMES:
            folder = dataset / split / label
            if not folder.is_dir():
                raise RuntimeError(f"Output dataset is missing required folder: {folder}")
            counts[split][label] = len(iter_image_paths(folder))
    return counts


def build_dataset(args: argparse.Namespace, sources: list[Source]) -> Path:
    base = Path(args.base_dataset).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    ensure_base_dataset(base)
    if output == base:
        raise ValueError("Output dataset cannot be the same directory as the base dataset.")
    if base in output.parents or output in base.parents:
        raise ValueError("Base dataset and output dataset must not contain one another.")
    if output.exists() and not args.dry_run:
        raise FileExistsError(
            f"Output dataset already exists: {output}\n"
            "Nothing was overwritten. Use --reuse-existing to train/export from it, "
            "or choose a new --output path to build another dataset."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".building")
    if not args.dry_run and temp.exists():
        raise FileExistsError(
            f"Temporary build directory already exists: {temp}\n"
            "Inspect it and remove it manually only if it is an abandoned incomplete build."
        )

    base_hashes, base_counts = collect_base_hashes(base)
    groups, duplicate_rows, rejected_rows, source_stats = collect_sources(sources, base_hashes)

    source_split_counts: dict[str, dict[str, int]] = {}
    total_additions = Counter()
    for source in sources:
        split_groups = deterministic_split(groups[source.name], args.seed, source.name)
        source_split_counts[source.name] = {}
        for split in SPLITS:
            count = len(split_groups[split])
            source_split_counts[source.name][split] = count
            total_additions[(split, source.label)] += count

    if args.dry_run:
        print_preflight(base, output, sources, base_counts, source_stats, source_split_counts, total_additions)
        return output

    try:
        shutil.copytree(base, temp)
        manifest_rows: list[dict[str, str]] = []
        for source in sources:
            split_groups = deterministic_split(groups[source.name], args.seed, source.name)
            for split in SPLITS:
                for record in split_groups[split]:
                    destination_dir = temp / split / record.label / source.name
                    destination_dir.mkdir(parents=True, exist_ok=True)
                    destination = destination_dir / f"{record.digest[:20]}{record.suffix}"
                    if destination.exists():
                        raise FileExistsError(f"Unexpected output filename collision: {destination}")
                    shutil.copy2(record.path, destination)
                    manifest_rows.append({
                        "split": split,
                        "label": record.label,
                        "source": source.name,
                        "source_path": str(record.path),
                        "output_path": str(output / destination.relative_to(temp)),
                        "sha256": record.digest,
                        "width": str(record.width),
                        "height": str(record.height),
                    })

        counts = validate_output_dataset(temp)
        write_csv(
            temp / "v3_added_manifest.csv", manifest_rows,
            ["split", "label", "source", "source_path", "output_path", "sha256", "width", "height"],
        )
        write_csv(
            temp / "duplicates_skipped.csv", duplicate_rows,
            ["source", "label", "path", "duplicate_of", "reason"],
        )
        write_csv(
            temp / "rejected_images.csv", rejected_rows,
            ["source", "label", "path", "reason"],
        )
        summary = {
            "dataset": output.name,
            "created_at": utc_now(),
            "base_dataset": str(base),
            "output_dataset": str(output),
            "seed": args.seed,
            "new_source_split_ratio": {"train": 0.75, "calibration": 0.05, "val": 0.10, "test": 0.10},
            "sources": source_stats,
            "new_images_by_source_and_split": source_split_counts,
            "base_counts_by_split": base_counts,
            "final_counts_by_split": counts,
            "new_image_count": len(manifest_rows),
            "exact_duplicates_skipped": len(duplicate_rows),
            "invalid_images_rejected": len(rejected_rows),
            "class_to_idx_expected": {"nsfw": 0, "sfw": 1},
            "notes": [
                "Base dataset files and split assignments were copied unchanged.",
                "New sources were split independently and deterministically.",
                "Exact duplicates were removed by SHA-256; resized/cropped near-duplicates are not detected.",
                "No image was automatically relabelled; source labels are supplied by the operator.",
            ],
        }
        (temp / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, output)
        print_preflight(base, output, sources, base_counts, source_stats, source_split_counts, total_additions)
        print("\nDATASET BUILD COMPLETE")
        print(f"Dataset: {output}")
        print(f"Summary: {output / 'dataset_summary.json'}")
        return output
    except BaseException:
        if temp.exists():
            shutil.rmtree(temp, ignore_errors=True)
        raise


def print_preflight(
    base: Path,
    output: Path,
    sources: list[Source],
    base_counts: dict[str, int],
    source_stats: dict[str, dict[str, int]],
    source_split_counts: dict[str, dict[str, int]],
    additions: Counter,
) -> None:
    print("\n=== SPOTTE REUSABLE PIPELINE: DATASET PREFLIGHT ===")
    print(f"Base dataset: {base}")
    print(f"Output:       {output}")
    print("\nNew source counts (files / valid unique added):")
    for source in sources:
        stats = source_stats[source.name]
        print(
            f"  {source.label.upper():4} {source.name:28} "
            f"{stats['files_found']:>8,} / {stats['valid_unique_added']:>8,}"
            f"  invalid={stats['invalid_rejected']:,} duplicates={stats['exact_duplicates_skipped']:,}"
        )
    print("\nNew images per split:")
    for split in SPLITS:
        print(
            f"  {split:12} nsfw={additions[(split, 'nsfw')]:>8,} "
            f"sfw={additions[(split, 'sfw')]:>8,} "
            f"total={additions[(split, 'nsfw')] + additions[(split, 'sfw')]:>8,}"
        )
    print("\nNew image split by source:")
    for source in sources:
        counts = source_split_counts[source.name]
        print(
            f"  {source.name:28} " + " ".join(f"{split}={counts[split]:,}" for split in SPLITS)
        )
    print("\nBase dataset split counts:")
    for split in SPLITS:
        print(
            f"  {split:12} nsfw={base_counts[f'{split}_nsfw']:,} "
            f"sfw={base_counts[f'{split}_sfw']:,}"
        )


def runtime_paths() -> dict[str, Path]:
    # All orchestration helpers are located beside this pipeline file.
    run_root = Path(__file__).resolve().parent
    return {
        "run_root": run_root,
        "train_script": run_root / "train_mobilenetv4_binary_v2.py",
        "export_script": run_root / "export_mobilenetv4_fp32_int8_xnnpack_v2.py",
    }


def check_existing_dataset(dataset: Path) -> dict[str, dict[str, int]]:
    if not dataset.is_dir():
        raise FileNotFoundError(f"Dataset does not exist: {dataset}")
    counts = validate_output_dataset(dataset)
    # Also enforce exact ImageFolder top-level classes and ordering.
    for split in SPLITS:
        children = sorted(p.name for p in (dataset / split).iterdir() if p.is_dir())
        if children != ["nsfw", "sfw"]:
            raise RuntimeError(f"{split} must contain exactly nsfw/ and sfw/ class folders; found {children}")
    return counts


def run_model_stages(args: argparse.Namespace, dataset: Path) -> None:
    paths = runtime_paths()
    # Do not call Path.resolve(): on macOS the venv executable may be a symlink
    # to the base interpreter, which would bypass the venv's installed packages.
    python = Path(sys.executable)
    run_root = paths["run_root"]
    train_script = paths["train_script"]
    export_script = paths["export_script"]

    if args.train and not train_script.is_file():
        raise FileNotFoundError(f"Place {train_script.name} beside spotte_pipeline.py: {train_script}")
    if args.export and not export_script.is_file():
        raise FileNotFoundError(f"Place {export_script.name} beside spotte_pipeline.py: {export_script}")

    run_id = safe_name(args.run_id, "run id")
    dataset_tag = safe_name(dataset.name.replace("spotte-binary-", "") or dataset.name, "dataset tag")
    default_model_output = run_root / "artifacts" / f"spotte-mobilenetv4-binary-{dataset_tag}-{run_id}"
    model_output = Path(args.model_output_dir).expanduser().resolve() if args.model_output_dir else default_model_output
    export_output = (
        Path(args.export_output_dir).expanduser().resolve()
        if args.export_output_dir
        else model_output / "executorch-xnnpack"
    )
    checkpoint = model_output / "mobilenetv4_spotte_binary.safetensors"
    metadata = model_output / "metadata.json"

    if args.train:
        if model_output.exists() and not args.overwrite_model_output:
            raise FileExistsError(
                f"Model run output already exists: {model_output}\n"
                "Choose a new --run-id/--model-output-dir, or explicitly pass --overwrite-model-output."
            )

        train_args = [
            str(python), str(train_script),
            "--data", str(dataset),
            "--output", str(model_output),
            "--init-from", args.init_from,
            "--batch-size", str(args.batch_size),
            "--head-epochs", str(args.head_epochs),
            "--finetune-epochs", str(args.finetune_epochs),
            "--backbone-lr", str(args.backbone_lr),
            "--finetune-head-lr", str(args.finetune_head_lr),
            "--seed", str(args.seed),
            "--device", args.device,
            "--workers", str(args.workers),
        ]

        if args.init_from == "spotte-v1":
            if not args.init_checkpoint or not args.init_metadata:
                raise ValueError(
                    "For --init-from spotte-v1, supply both --init-checkpoint and --init-metadata. "
                    "The checkpoint may be V1, V2, V3 or another compatible Spotte binary checkpoint."
                )
            init_checkpoint = Path(args.init_checkpoint).expanduser().resolve()
            init_metadata = Path(args.init_metadata).expanduser().resolve()
            if not init_checkpoint.is_file() or not init_metadata.is_file():
                raise FileNotFoundError(
                    f"Spotte initialization files missing:\n  {init_checkpoint}\n  {init_metadata}"
                )
            train_args += ["--init-checkpoint", str(init_checkpoint), "--init-metadata", str(init_metadata)]
        else:
            if not args.imagenet_weights or not args.imagenet_metadata:
                raise ValueError(
                    "For --init-from imagenet, supply both --imagenet-weights and --imagenet-metadata."
                )
            imagenet_weights = Path(args.imagenet_weights).expanduser().resolve()
            imagenet_metadata = Path(args.imagenet_metadata).expanduser().resolve()
            if not imagenet_weights.is_file() or not imagenet_metadata.is_file():
                raise FileNotFoundError(
                    f"ImageNet initialization files missing:\n  {imagenet_weights}\n  {imagenet_metadata}"
                )
            train_args += [
                "--imagenet-weights", str(imagenet_weights),
                "--imagenet-metadata", str(imagenet_metadata),
            ]

        if args.overwrite_model_output:
            train_args.append("--overwrite-output")

        print("\n=== CALLING LOCAL TRAINER ===")
        print(" ".join(train_args))
        subprocess.run(train_args, check=True, cwd=str(run_root))

    if args.export:
        if not checkpoint.is_file() or not metadata.is_file():
            raise FileNotFoundError(
                "Cannot export: model checkpoint/metadata are missing. "
                "Run with --train, or pass --model-output-dir pointing to an existing trained model:\n"
                f"  {checkpoint}\n  {metadata}"
            )
        if export_output.exists() and not args.overwrite_export_output:
            raise FileExistsError(
                f"ExecuTorch export directory already exists: {export_output}\n"
                "Choose a new --run-id/--export-output-dir, or explicitly pass --overwrite-export-output."
            )

        export_args = [
            str(python), str(export_script),
            "--checkpoint-dir", str(model_output),
            "--data", str(dataset),
            "--output", str(export_output),
            "--calibration-per-class", str(args.calibration_per_class),
            "--runtime-check-images", str(args.runtime_check_images),
            "--seed", str(args.seed),
        ]
        if args.overwrite_export_output:
            export_args.append("--overwrite-output")

        print("\n=== CALLING LOCAL FP32/INT8 EXPORTER ===")
        print(" ".join(export_args))
        subprocess.run(export_args, check=True, cwd=str(run_root))

    print("\n=== PIPELINE RUN COMPLETE ===")
    print(f"Pipeline folder: {run_root}")
    print(f"Dataset:         {dataset}")
    print(f"Model output:    {model_output}")
    if args.export:
        print(f"Export output:   {export_output}")
    print("The source dataset and initialization checkpoint were not modified.")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a reusable Spotte binary dataset from arbitrary SFW/NSFW source folders, then call existing V2 train/export scripts."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Build (or reuse) a dataset and optionally train/export a model.")
    build.add_argument("--base-dataset", help="Prepared base dataset with train/calibration/val/test and nsfw/sfw folders; required when building a new dataset, not needed with --reuse-existing.")
    build.add_argument("--sfw", action="append", default=[], metavar="NAME=PATH", help="Add an SFW source; repeat for multiple sources.")
    build.add_argument("--nsfw", action="append", default=[], metavar="NAME=PATH", help="Add an NSFW source; repeat for multiple sources.")
    build.add_argument("--output", required=True, help="New combined dataset output directory.")
    build.add_argument("--seed", type=int, default=20261221, help="Seed used for deterministic new-source split assignment and trainer run.")
    build.add_argument("--dry-run", action="store_true", help="Validate and report counts without copying or training.")
    build.add_argument("--reuse-existing", action="store_true", help="Skip dataset building and use an already-built --output dataset.")
    build.add_argument("--train", action="store_true", help="Call the existing V2 MobileNetV4 trainer after building/reusing the dataset.")
    build.add_argument("--export", action="store_true", help="Call the existing V2 FP32/INT8 ExecuTorch exporter.")
    build.add_argument("--run-id", default="exp01", help="Unique model-run name; creates a separate artifact directory.")
    build.add_argument("--init-from", choices=("imagenet", "spotte-v1"), default="spotte-v1")
    build.add_argument("--init-checkpoint", help="Explicit Spotte binary checkpoint (V1/V2/V3 or compatible).")
    build.add_argument("--init-metadata", help="Metadata paired with --init-checkpoint.")
    build.add_argument("--imagenet-weights", help="ImageNet MobileNetV4 safetensors file.")
    build.add_argument("--imagenet-metadata", help="Metadata paired with --imagenet-weights.")
    build.add_argument("--model-output-dir", help="Optional model output directory; default is ./artifacts beside this pipeline.")
    build.add_argument("--export-output-dir", help="Optional export output directory; default is model-output/executorch-xnnpack.")
    build.add_argument("--batch-size", type=int, default=8)
    build.add_argument("--head-epochs", type=int, default=0)
    build.add_argument("--finetune-epochs", type=int, default=15)
    build.add_argument("--backbone-lr", type=float, default=0.00001)
    build.add_argument("--finetune-head-lr", type=float, default=0.0001)
    build.add_argument("--device", default="auto", help="Passed to existing trainer (normally auto or mps).")
    build.add_argument("--workers", type=int, default=0)
    build.add_argument("--calibration-per-class", type=int, default=256)
    build.add_argument("--runtime-check-images", type=int, default=64)
    build.add_argument("--overwrite-model-output", action="store_true", help="Pass trainer's --overwrite-output for this run directory.")
    build.add_argument("--overwrite-export-output", action="store_true", help="Pass exporter's --overwrite-output for this run directory.")
    return parser


def main() -> int:
    parser = make_parser()
    args = parser.parse_args()
    if args.command != "build":
        parser.error("Unsupported command")

    try:
        output = Path(args.output).expanduser().resolve()
        sources: list[Source] = []
        for item in args.sfw:
            sources.append(parse_source(item, "sfw"))
        for item in args.nsfw:
            sources.append(parse_source(item, "nsfw"))
        if args.reuse_existing:
            if args.base_dataset or sources:
                raise ValueError(
                    "With --reuse-existing, pass only --output and run options. "
                    "Do not pass --base-dataset/--sfw/--nsfw because no new images are added."
                )
        else:
            if not args.base_dataset:
                raise ValueError("--base-dataset is required when building a new dataset.")
            if not sources:
                raise ValueError("Provide at least one --sfw or --nsfw source, unless using --reuse-existing.")
            base = Path(args.base_dataset).expanduser().resolve()
            if output == base:
                raise ValueError("Output dataset cannot be the same directory as the base dataset.")
            if base in output.parents or output in base.parents:
                raise ValueError("Base dataset and output dataset must not contain one another.")
        names = [s.name for s in sources]
        if len(names) != len(set(names)):
            raise ValueError("Source names must be unique across all --sfw and --nsfw arguments.")
        if bool(args.init_checkpoint) != bool(args.init_metadata):
            raise ValueError("Pass both --init-checkpoint and --init-metadata together.")
        if bool(args.imagenet_weights) != bool(args.imagenet_metadata):
            raise ValueError("Pass both --imagenet-weights and --imagenet-metadata together.")
        if args.init_from == "spotte-v1" and (args.imagenet_weights or args.imagenet_metadata):
            raise ValueError("Do not mix ImageNet paths with --init-from spotte-v1.")
        if args.init_from == "imagenet" and (args.init_checkpoint or args.init_metadata):
            raise ValueError("Do not mix Spotte checkpoint paths with --init-from imagenet.")
        if args.batch_size < 1 or args.workers < 0 or args.head_epochs < 0 or args.finetune_epochs < 0:
            raise ValueError("Batch size must be positive; workers and epoch counts cannot be negative.")
        if args.calibration_per_class < 1 or args.runtime_check_images < 1:
            raise ValueError("Export calibration/runtime image counts must be positive.")
        if args.dry_run and (args.train or args.export):
            raise ValueError("--dry-run cannot be combined with --train or --export.")
        if args.export and not args.train and not args.reuse_existing:
            raise ValueError("Use --train --export together, or --reuse-existing --export with an existing checkpoint.")

        if args.reuse_existing:
            counts = check_existing_dataset(output)
            print("\n=== REUSING EXISTING DATASET ===")
            print(f"Dataset: {output}")
            for split in SPLITS:
                print(f"  {split:12} nsfw={counts[split]['nsfw']:,} sfw={counts[split]['sfw']:,}")
            dataset = output
        else:
            dataset = build_dataset(args, sources)
            if args.dry_run:
                print("\nDRY RUN ONLY: no files were copied and no output dataset was created.")
                return 0

        if args.train or args.export:
            run_model_stages(args, dataset)
        else:
            print("\nDataset build finished. Training/export were not requested.")
        return 0
    except subprocess.CalledProcessError as exc:
        print(f"\nERROR: Existing training/export script exited with status {exc.returncode}.", file=sys.stderr)
        return exc.returncode or 1
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
