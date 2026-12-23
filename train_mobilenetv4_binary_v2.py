#!/usr/bin/env python3
"""Train Spotte's MobileNetV4 SFW/NSFW model on a v2 dataset.

Initialisation modes:
  --init-from imagenet  Load ImageNet-1K MobileNetV4 weights, then replace the
                        1,000-class head with a new two-class head.
  --init-from spotte-v1 Load the previously trained Spotte v1 two-class weights
                         and retain its classifier before fine-tuning on v2.

Only train/ and val/ are opened during normal training. test/ is loaded only
when --evaluate-test is explicitly supplied. calibration/ is reserved for the
separate PT2E quantization exporter and is never used for gradient updates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import ImageFile
from safetensors.torch import load_file, save_file
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

ImageFile.LOAD_TRUNCATED_IMAGES = False

ARCH = "mobilenetv4_conv_small.e2400_r224_in1k"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CLASS_NAMES = ["nsfw", "sfw"]
EXPECTED_MAPPING = {"nsfw": 0, "sfw": 1}
CHECKPOINT_FILENAME = "mobilenetv4_spotte_binary.safetensors"


class MobileNetV4WithEmbeddedNormalization(nn.Module):
    """Accept RGB NCHW float32 [0,1]; apply normalization inside the graph."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone((images - self.mean) / self.std)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_loaders(data_root: Path, batch_size: int, workers: int, evaluate_test: bool):
    train_transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BILINEAR),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.06, hue=0.015),
        transforms.ToTensor(),  # RGB float32 [0,1]; model wrapper normalizes internally
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])

    train_dataset = datasets.ImageFolder(data_root / "train", transform=train_transform)
    val_dataset = datasets.ImageFolder(data_root / "val", transform=eval_transform)
    test_dataset = datasets.ImageFolder(data_root / "test", transform=eval_transform) if evaluate_test else None

    datasets_to_check = [("train", train_dataset), ("val", val_dataset)]
    if test_dataset is not None:
        datasets_to_check.append(("test", test_dataset))
    for split_name, dataset in datasets_to_check:
        if dataset.class_to_idx != EXPECTED_MAPPING:
            raise RuntimeError(
                f"{split_name} class mapping is {dataset.class_to_idx}; expected {EXPECTED_MAPPING}"
            )
        counts = np.bincount(dataset.targets, minlength=2)
        if len(dataset) == 0 or (counts == 0).any():
            raise RuntimeError(f"{split_name} is empty or missing a class: {counts.tolist()}")
        print(f"{split_name:5} images: nsfw={counts[0]:,}, sfw={counts[1]:,}")

    common = {"batch_size": batch_size, "num_workers": workers, "pin_memory": False}
    return (
        DataLoader(train_dataset, shuffle=True, **common),
        DataLoader(val_dataset, shuffle=False, **common),
        DataLoader(test_dataset, shuffle=False, **common) if test_dataset is not None else None,
        np.bincount(train_dataset.targets, minlength=2),
    )


def load_initial_backbone(args: argparse.Namespace) -> tuple[nn.Module, Path, dict[str, Any]]:
    if args.init_from == "imagenet":
        if args.imagenet_weights is None or args.imagenet_metadata is None:
            raise SystemExit("--init-from imagenet requires --imagenet-weights and --imagenet-metadata")
        if not args.imagenet_weights.is_file() or not args.imagenet_metadata.is_file():
            raise FileNotFoundError("ImageNet checkpoint or metadata is missing; run setup_and_download_v2.sh")
        imagenet_meta = json.loads(args.imagenet_metadata.read_text(encoding="utf-8"))
        if imagenet_meta.get("source_dataset") != "ImageNet-1K":
            raise RuntimeError("ImageNet metadata must declare source_dataset='ImageNet-1K'")
        source_classes = int(imagenet_meta.get("num_classes", 0))
        if source_classes != 1000:
            raise RuntimeError(f"Expected 1,000 ImageNet classes; metadata reports {source_classes}")
        backbone = timm.create_model(ARCH, pretrained=False, num_classes=source_classes)
        source_state = load_file(str(args.imagenet_weights), device="cpu")
        backbone.load_state_dict(source_state, strict=True)
        # A fresh two-class classifier is created; the ImageNet classifier weights are discarded.
        backbone.reset_classifier(num_classes=2)
        source_path = args.imagenet_weights.resolve()
        source_metadata = {
            "source_type": "ImageNet-1K",
            "source_checkpoint": str(source_path),
            "source_checkpoint_sha256": sha256_file(source_path),
            "original_class_count": source_classes,
            "action": "Loaded pretrained backbone and replaced final classifier with a new two-class head.",
        }
        return backbone, source_path, source_metadata

    if args.init_from == "spotte-v1":
        if args.init_checkpoint is None or not args.init_checkpoint.is_file():
            raise FileNotFoundError("--init-from spotte-v1 requires a valid --init-checkpoint")
        if args.init_metadata is None or not args.init_metadata.is_file():
            raise FileNotFoundError("--init-from spotte-v1 requires the matching --init-metadata")
        v1_meta = json.loads(args.init_metadata.read_text(encoding="utf-8"))
        if v1_meta.get("architecture") != ARCH:
            raise RuntimeError(f"v1 architecture mismatch: {v1_meta.get('architecture')!r}")
        if v1_meta.get("class_to_index") != EXPECTED_MAPPING:
            raise RuntimeError(f"v1 class mapping mismatch: {v1_meta.get('class_to_index')!r}")
        if v1_meta.get("input_size") != [3, 224, 224]:
            raise RuntimeError(f"v1 input-size contract mismatch: {v1_meta.get('input_size')!r}")
        if tuple(v1_meta.get("mean", MEAN)) != MEAN or tuple(v1_meta.get("std", STD)) != STD:
            raise RuntimeError("v1 normalization differs from the v2 training contract; refusing an unsafe warm start")
        backbone = timm.create_model(ARCH, pretrained=False, num_classes=2)
        source_state = load_file(str(args.init_checkpoint), device="cpu")
        # This is a warm start: retain the trained Spotte two-class head and all backbone weights.
        backbone.load_state_dict(source_state, strict=True)
        source_path = args.init_checkpoint.resolve()
        source_metadata = {
            "source_type": "Spotte-v1",
            "source_checkpoint": str(source_path),
            "source_checkpoint_sha256": sha256_file(source_path),
            "original_class_count": 2,
            "action": "Loaded existing Spotte two-class model; classifier was retained.",
        }
        return backbone, source_path, source_metadata

    raise ValueError(f"Unknown initialisation mode: {args.init_from}")


def run_epoch(model, loader, criterion, optimizer, device, training: bool):
    model.train(training)
    if training:
        head_ids = {id(parameter) for parameter in model.backbone.get_classifier().parameters()}
        backbone_frozen = all(
            (not parameter.requires_grad) or id(parameter) in head_ids
            for parameter in model.backbone.parameters()
        )
        if backbone_frozen:
            # Keep frozen BatchNorm running statistics fixed during head-only training.
            model.backbone.eval()
            model.backbone.get_classifier().train()

    total_loss = 0.0
    total = 0
    correct = 0
    all_targets: list[int] = []
    all_predictions: list[int] = []
    all_nsfw_probabilities: list[float] = []
    context = torch.enable_grad() if training else torch.inference_mode()

    with context:
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()

            probabilities = torch.softmax(logits.detach(), dim=1)
            predictions = probabilities.argmax(dim=1)
            batch_size = targets.size(0)
            total_loss += float(loss.detach().item()) * batch_size
            total += batch_size
            correct += int((predictions == targets).sum().item())
            all_targets.extend(targets.detach().cpu().tolist())
            all_predictions.extend(predictions.detach().cpu().tolist())
            all_nsfw_probabilities.extend(probabilities[:, 0].detach().cpu().tolist())

    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
        "targets": all_targets,
        "predictions": all_predictions,
        "nsfw_probabilities": all_nsfw_probabilities,
    }


def save_best(
    model: MobileNetV4WithEmbeddedNormalization,
    output_dir: Path,
    epoch: int,
    val_loss: float,
    init_from: str,
    init_checkpoint: Path,
    init_metadata: dict[str, Any],
    data_root: Path,
    seed: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu().contiguous() for key, value in model.backbone.state_dict().items()}
    checkpoint_path = output_dir / CHECKPOINT_FILENAME
    temporary_checkpoint = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    save_file(state, str(temporary_checkpoint))
    temporary_checkpoint.replace(checkpoint_path)

    metadata = {
        "format_version": 2,
        "architecture": ARCH,
        "class_names": CLASS_NAMES,
        "class_to_index": EXPECTED_MAPPING,
        "output_logits_order": CLASS_NAMES,
        "input_size": [3, 224, 224],
        "input_layout": "NCHW",
        "input_color": "RGB",
        "input_range": [0.0, 1.0],
        "resize": "stretch 224x224 bilinear",
        "normalization_embedded_in_exported_wrapper": True,
        "mean": list(MEAN),
        "std": list(STD),
        "initialization_mode": init_from,
        "initialization": init_metadata,
        "initial_checkpoint": str(init_checkpoint),
        "initial_checkpoint_sha256": sha256_file(init_checkpoint),
        "dataset_root": str(data_root.resolve()),
        "best_epoch": epoch,
        "best_validation_loss": val_loss,
        "seed": seed,
        "weights_file": CHECKPOINT_FILENAME,
        "calibration_split_reserved_for_post_training_quantization": True,
        "test_split_used_during_training": False,
    }
    atomic_json(output_dir / "metadata.json", metadata)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init-from", choices=["imagenet", "spotte-v1"], required=True)
    parser.add_argument("--imagenet-weights", type=Path)
    parser.add_argument("--imagenet-metadata", type=Path)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--init-metadata", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=15)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--finetune-head-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    parser.add_argument("--overwrite-output", action="store_true",
                        help="Allow replacing files in this experiment output directory")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Open the test split once after training; omit while comparing experiments")
    args = parser.parse_args()

    if args.batch_size < 1 or args.workers < 0 or args.head_epochs < 0 or args.finetune_epochs < 1:
        parser.error("Invalid batch size, worker count or epoch count")
    for split in ("train", "val"):
        if not (args.data / split).is_dir():
            parser.error(f"Missing required split directory: {args.data / split}")
    if args.evaluate_test and not (args.data / "test").is_dir():
        parser.error(f"--evaluate-test supplied but {args.data / 'test'} is missing")

    output_checkpoint = args.output / CHECKPOINT_FILENAME
    if output_checkpoint.exists() and not args.overwrite_output:
        parser.error(
            f"Checkpoint already exists: {output_checkpoint}. Choose a new --output or explicitly pass --overwrite-output."
        )
    if args.output.exists() and any(args.output.iterdir()) and not args.overwrite_output:
        parser.error(f"Output directory is not empty: {args.output}. Choose a new experiment directory.")
    if args.overwrite_output and args.output.exists():
        # Remove only known stale outputs from this experiment directory.
        # Unrelated files are preserved. V1 paths are never passed by the V2 runner.
        for stale_name in (
            CHECKPOINT_FILENAME, "metadata.json", "training_history.json", "test_report.json"
        ):
            stale_path = args.output / stale_name
            if stale_path.is_file():
                stale_path.unlink()
    args.output.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    backbone, init_checkpoint, init_metadata = load_initial_backbone(args)
    classifier = backbone.get_classifier()
    print(f"Architecture: {ARCH}")
    print(f"Classifier: Linear({classifier.in_features}, {classifier.out_features})")
    if classifier.out_features != 2:
        raise RuntimeError("Expected exactly two outputs: nsfw=0 and sfw=1")

    device = select_device(args.device)
    model = MobileNetV4WithEmbeddedNormalization(backbone).to(device)
    print(f"Device: {device}")
    print(f"Initialisation: {args.init_from} ({init_checkpoint})")
    print(f"Dataset: {args.data.resolve()}")
    print(f"Output: {args.output.resolve()}")

    train_loader, val_loader, test_loader, train_counts = make_loaders(
        args.data, args.batch_size, args.workers, args.evaluate_test
    )
    class_weights = train_counts.sum() / (2.0 * np.maximum(train_counts, 1))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )

    best_loss = float("inf")
    best_epoch = -1
    global_epoch = 0
    history: list[dict[str, Any]] = []

    # Phase 1: keep feature extractor fixed, train classifier head.
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    for parameter in model.backbone.get_classifier().parameters():
        parameter.requires_grad = True
    head_optimizer = torch.optim.AdamW(
        model.backbone.get_classifier().parameters(),
        lr=args.head_lr,
        weight_decay=args.weight_decay,
    )
    print("\nPHASE 1: classifier head only")
    for epoch in range(args.head_epochs):
        global_epoch += 1
        train_metrics = run_epoch(model, train_loader, criterion, head_optimizer, device, True)
        val_metrics = run_epoch(model, val_loader, criterion, None, device, False)
        history.append({"phase": "head", "epoch": global_epoch, "train": train_metrics, "validation": val_metrics})
        print(
            f"head {epoch + 1:02d}/{args.head_epochs:02d} "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f}"
        )
        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            best_epoch = global_epoch
            save_best(model, args.output, best_epoch, best_loss, args.init_from,
                      init_checkpoint, init_metadata, args.data, args.seed)

    # Phase 2: unfreeze everything; use smaller LR for the pretrained backbone.
    for parameter in model.backbone.parameters():
        parameter.requires_grad = True
    classifier_parameters = list(model.backbone.get_classifier().parameters())
    classifier_ids = {id(parameter) for parameter in classifier_parameters}
    backbone_parameters = [p for p in model.backbone.parameters() if id(p) not in classifier_ids]
    optimizer = torch.optim.AdamW([
        {"params": backbone_parameters, "lr": args.backbone_lr},
        {"params": classifier_parameters, "lr": args.finetune_head_lr},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    stale_epochs = 0
    print("\nPHASE 2: fine-tune full backbone")
    for epoch in range(args.finetune_epochs):
        global_epoch += 1
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_metrics = run_epoch(model, val_loader, criterion, None, device, False)
        scheduler.step(val_metrics["loss"])
        history.append({"phase": "full_finetune", "epoch": global_epoch, "train": train_metrics, "validation": val_metrics})
        print(
            f"fine {epoch + 1:02d}/{args.finetune_epochs:02d} "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f}"
        )
        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            best_epoch = global_epoch
            stale_epochs = 0
            save_best(model, args.output, best_epoch, best_loss, args.init_from,
                      init_checkpoint, init_metadata, args.data, args.seed)
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stopping after {args.patience} epochs without validation-loss improvement.")
                break

    if best_epoch < 0 or not output_checkpoint.is_file():
        raise RuntimeError("Training did not produce a valid best checkpoint")

    atomic_json(args.output / "training_history.json", {
        "initialization_mode": args.init_from,
        "dataset": str(args.data.resolve()),
        "train_counts_nsfw_sfw": train_counts.tolist(),
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "history": [
            {"phase": row["phase"], "epoch": row["epoch"],
             "train_loss": row["train"]["loss"], "train_accuracy": row["train"]["accuracy"],
             "validation_loss": row["validation"]["loss"], "validation_accuracy": row["validation"]["accuracy"]}
            for row in history
        ],
    })
    print(f"\nTraining complete. Best epoch={best_epoch}; validation loss={best_loss:.6f}")
    print(f"Checkpoint: {output_checkpoint}")
    print("The test split was not opened." if not args.evaluate_test else "Final test evaluation requested.")

    if args.evaluate_test:
        # Reload the best validation checkpoint, then evaluate once on test.
        best_state = load_file(str(output_checkpoint), device="cpu")
        model.backbone.load_state_dict(best_state, strict=True)
        model.eval()
        test_metrics = run_epoch(model, test_loader, criterion, None, device, False)
        report = classification_report(
            test_metrics["targets"], test_metrics["predictions"],
            labels=[0, 1], target_names=CLASS_NAMES, zero_division=0, output_dict=True,
        )
        confusion = confusion_matrix(test_metrics["targets"], test_metrics["predictions"], labels=[0, 1])
        atomic_json(args.output / "test_report.json", {
            "sample_count": len(test_metrics["targets"]),
            "accuracy": test_metrics["accuracy"],
            "classification_report": report,
            "confusion_matrix_rows_true_nsfw_sfw_cols_pred_nsfw_sfw": confusion.tolist(),
        })
        print(classification_report(
            test_metrics["targets"], test_metrics["predictions"],
            labels=[0, 1], target_names=CLASS_NAMES, zero_division=0,
        ))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
