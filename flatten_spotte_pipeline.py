#!/usr/bin/env python3
"""Patch spotte_pipeline.py to resolve helper scripts beside itself.

The patched pipeline no longer assumes a KIT_ROOT/v2/ai/... layout. It expects
these two external files in the same directory as spotte_pipeline.py:
  train_mobilenetv4_binary_v2.py
  export_mobilenetv4_fp32_int8_xnnpack_v2.py

Dataset and checkpoint paths remain caller-supplied paths. Model/export outputs
are placed under ./artifacts (beside spotte_pipeline.py) unless overridden.
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

RUNTIME_BLOCK = '''def runtime_paths() -> dict[str, Path]:
    # All orchestration helpers are located beside this pipeline file.
    run_root = Path(__file__).resolve().parent
    return {
        "run_root": run_root,
        "train_script": run_root / "train_mobilenetv4_binary_v2.py",
        "export_script": run_root / "export_mobilenetv4_fp32_int8_xnnpack_v2.py",
    }


'''

RUN_MODEL_BLOCK = '''def run_model_stages(args: argparse.Namespace, dataset: Path) -> None:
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
                f"Model run output already exists: {model_output}\\n"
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
                    f"Spotte initialization files missing:\\n  {init_checkpoint}\\n  {init_metadata}"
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
                    f"ImageNet initialization files missing:\\n  {imagenet_weights}\\n  {imagenet_metadata}"
                )
            train_args += [
                "--imagenet-weights", str(imagenet_weights),
                "--imagenet-metadata", str(imagenet_metadata),
            ]

        if args.overwrite_model_output:
            train_args.append("--overwrite-output")

        print("\\n=== CALLING LOCAL TRAINER ===")
        print(" ".join(train_args))
        subprocess.run(train_args, check=True, cwd=str(run_root))

    if args.export:
        if not checkpoint.is_file() or not metadata.is_file():
            raise FileNotFoundError(
                "Cannot export: model checkpoint/metadata are missing. "
                "Run with --train, or pass --model-output-dir pointing to an existing trained model:\\n"
                f"  {checkpoint}\\n  {metadata}"
            )
        if export_output.exists() and not args.overwrite_export_output:
            raise FileExistsError(
                f"ExecuTorch export directory already exists: {export_output}\\n"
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

        print("\\n=== CALLING LOCAL FP32/INT8 EXPORTER ===")
        print(" ".join(export_args))
        subprocess.run(export_args, check=True, cwd=str(run_root))

    print("\\n=== PIPELINE RUN COMPLETE ===")
    print(f"Pipeline folder: {run_root}")
    print(f"Dataset:         {dataset}")
    print(f"Model output:    {model_output}")
    if args.export:
        print(f"Export output:   {export_output}")
    print("The source dataset and initialization checkpoint were not modified.")


'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", type=Path, help="Path to the existing spotte_pipeline.py")
    args = parser.parse_args()
    path = args.pipeline.expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"Pipeline not found: {path}")

    text = path.read_text(encoding="utf-8")
    runtime_re = re.compile(r"(?ms)^def runtime_paths\(\) -> dict\[str, Path\]:\n.*?(?=^def check_existing_dataset\()")
    model_re = re.compile(r"(?ms)^def run_model_stages\(args: argparse\.Namespace, dataset: Path\) -> None:\n.*?(?=^def make_parser\()")

    runtime_matches = list(runtime_re.finditer(text))
    model_matches = list(model_re.finditer(text))
    if len(runtime_matches) != 1 or len(model_matches) != 1:
        raise SystemExit(
            "Expected exactly one runtime_paths() and run_model_stages() block. "
            "No changes made; your pipeline may differ from the supplied version."
        )

    text = runtime_re.sub(lambda _: RUNTIME_BLOCK, text, count=1)
    text = model_re.sub(lambda _: RUN_MODEL_BLOCK, text, count=1)

    # Replace stale layout-specific docstring statement.
    text = text.replace(
        'Expected location: $KIT_ROOT/v2/ai/scripts/spotte_pipeline.py',
        'Flat layout: helper scripts are resolved beside this file; data/checkpoint paths are supplied as arguments.'
    )

    # Add explicit input and output path options after the init-from selector.
    init_line = '    build.add_argument("--init-from", choices=("imagenet", "spotte-v1"), default="spotte-v1")'
    new_args = init_line + '''
    build.add_argument("--init-checkpoint", help="Explicit Spotte binary checkpoint (V1/V2/V3 or compatible).")
    build.add_argument("--init-metadata", help="Metadata paired with --init-checkpoint.")
    build.add_argument("--imagenet-weights", help="ImageNet MobileNetV4 safetensors file.")
    build.add_argument("--imagenet-metadata", help="Metadata paired with --imagenet-weights.")
    build.add_argument("--model-output-dir", help="Optional model output directory; default is ./artifacts beside this pipeline.")
    build.add_argument("--export-output-dir", help="Optional export output directory; default is model-output/executorch-xnnpack.")'''
    if 'build.add_argument("--init-checkpoint"' not in text:
        if text.count(init_line) != 1:
            raise SystemExit("Cannot find unique --init-from argument line. No changes written.")
        text = text.replace(init_line, new_args, 1)

    # Validate paired checkpoint arguments and prevent mixing checkpoint families.
    anchor = '''        names = [s.name for s in sources]
        if len(names) != len(set(names)):
            raise ValueError("Source names must be unique across all --sfw and --nsfw arguments.")
'''
    validation = '''        if bool(args.init_checkpoint) != bool(args.init_metadata):
            raise ValueError("Pass both --init-checkpoint and --init-metadata together.")
        if bool(args.imagenet_weights) != bool(args.imagenet_metadata):
            raise ValueError("Pass both --imagenet-weights and --imagenet-metadata together.")
        if args.init_from == "spotte-v1" and (args.imagenet_weights or args.imagenet_metadata):
            raise ValueError("Do not mix ImageNet paths with --init-from spotte-v1.")
        if args.init_from == "imagenet" and (args.init_checkpoint or args.init_metadata):
            raise ValueError("Do not mix Spotte checkpoint paths with --init-from imagenet.")
'''
    if validation.strip() not in text:
        if text.count(anchor) != 1:
            raise SystemExit("Cannot find validation insertion point. No changes written.")
        text = text.replace(anchor, anchor + validation, 1)

    backup = path.with_suffix(path.suffix + ".pre-flat-layout.bak")
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(text, encoding="utf-8")
    print(f"PATCHED: {path}")
    print(f"BACKUP:  {backup}")
    print("Helper scripts must now be beside spotte_pipeline.py:")
    print("  train_mobilenetv4_binary_v2.py")
    print("  export_mobilenetv4_fp32_int8_xnnpack_v2.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
