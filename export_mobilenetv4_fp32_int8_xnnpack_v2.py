#!/usr/bin/env python3
"""Export the trained Spotte MobileNetV4 as FP32 and static-INT8 XNNPACK PTEs.

The exported entry point accepts the same mobile input contract as the training
wrapper: float32 RGB NCHW [0,1], 224x224 stretch-resized. ImageNet mean/std
normalization is embedded inside the exported graph. PT2E static quantization
uses representative images from the dedicated `calibration/` split; it does not
use train/val/test images for calibration.

XNNPACK PT2E uses INT8 weights and calibrated INT8 activations internally.
The public model input/output can remain float32 because quantize/dequantize
boundaries are part of the graph.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import traceback
from pathlib import Path
from importlib.metadata import version as package_version

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import ImageFile
from safetensors.torch import load_file
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from torchao.quantization.pt2e import move_exported_model_to_eval

ImageFile.LOAD_TRUNCATED_IMAGES = False

ARCH = "mobilenetv4_conv_small.e2400_r224_in1k"
EXPECTED_CLASSES = {"nsfw": 0, "sfw": 1}
DEFAULT_MODEL_DIR = Path("ai/training/artifacts/spotte-mobilenetv4-binary-v2-imagenet")
DEFAULT_DATA_DIR = Path("ai/datasets/vision/nsfw/spotte-binary-v2")
DEFAULT_OUTPUT_DIR = DEFAULT_MODEL_DIR / "executorch-xnnpack-v2"


class MobileNetV4WithEmbeddedNormalization(nn.Module):
    def __init__(self, backbone: nn.Module, mean, std):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        images = (images - self.mean) / self.std
        return self.backbone(images)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def size_mib(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def make_dataset(path: Path):
    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BILINEAR),
        transforms.ToTensor(),  # RGB float32 [0,1]; normalization is embedded in the graph
    ])
    dataset = datasets.ImageFolder(path, transform=transform)
    if dataset.class_to_idx != EXPECTED_CLASSES:
        raise RuntimeError(
            f"Expected folders/classes {EXPECTED_CLASSES}, found {dataset.class_to_idx} at {path}"
        )
    counts = np.bincount(dataset.targets, minlength=2)
    if len(dataset) == 0 or (counts == 0).any():
        raise RuntimeError(f"Dataset split is empty or missing a class: {path}, counts={counts.tolist()}")
    return dataset


def choose_balanced_indices(dataset, max_per_class: int, seed: int):
    by_class = {0: [], 1: []}
    for index, target in enumerate(dataset.targets):
        by_class[int(target)].append(index)
    rng = random.Random(seed)
    selected = []
    selected_counts = {}
    for class_index in (0, 1):
        values = by_class[class_index]
        if max_per_class > 0 and len(values) > max_per_class:
            values = rng.sample(values, max_per_class)
        selected.extend(values)
        selected_counts["nsfw" if class_index == 0 else "sfw"] = len(values)
    rng.shuffle(selected)
    available_counts = {"nsfw": len(by_class[0]), "sfw": len(by_class[1])}
    return selected, available_counts, selected_counts


def load_trained_model(checkpoint_dir: Path):
    weights_path = checkpoint_dir / "mobilenetv4_spotte_binary.safetensors"
    metadata_path = checkpoint_dir / "metadata.json"
    if not weights_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            f"Missing trained checkpoint. Expected {weights_path} and {metadata_path}. "
            "Run train_mobilenetv4_binary_v2.py first."
        )
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("architecture") != ARCH:
        raise RuntimeError(f"Unexpected architecture in metadata: {metadata.get('architecture')}")
    if metadata.get("class_to_index") != EXPECTED_CLASSES:
        raise RuntimeError(f"Unexpected class mapping: {metadata.get('class_to_index')}")
    if metadata.get("input_size") != [3, 224, 224]:
        raise RuntimeError(f"Unexpected input_size: {metadata.get('input_size')}")

    backbone = timm.create_model(ARCH, pretrained=False, num_classes=2)
    state = load_file(str(weights_path), device="cpu")
    backbone.load_state_dict(state, strict=True)
    backbone.eval()
    model = MobileNetV4WithEmbeddedNormalization(
        backbone,
        metadata.get("mean", [0.485, 0.456, 0.406]),
        metadata.get("std", [0.229, 0.224, 0.225]),
    )
    model.eval()
    return model, metadata, weights_path


def evaluate_torch_model(model, dataset, device="cpu"):
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    model = model.to(device)
    targets, predictions, nsfw_probs = [], [], []
    with torch.inference_mode():
        for image, target in loader:
            logits = model(image.to(device))
            probability = torch.softmax(logits, dim=1)
            prediction = int(probability.argmax(dim=1).item())
            targets.append(int(target.item()))
            predictions.append(prediction)
            nsfw_probs.append(float(probability[0, 0].item()))
    report = classification_report(
        targets, predictions,
        labels=[0, 1], target_names=["nsfw", "sfw"],
        zero_division=0, output_dict=True,
    )
    matrix = confusion_matrix(targets, predictions, labels=[0, 1]).tolist()
    return {
        "sample_count": len(targets),
        "accuracy": float(np.mean(np.asarray(targets) == np.asarray(predictions))),
        "classification_report": report,
        "confusion_matrix_rows_true_nsfw_sfw_cols_pred_nsfw_sfw": matrix,
        "targets": targets,
        "predictions": predictions,
        "nsfw_probabilities": nsfw_probs,
    }


def write_pte(program, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(program, "buffer"):
        path.write_bytes(program.buffer)
    elif hasattr(program, "write_to_file"):
        program.write_to_file(str(path))
    else:
        raise RuntimeError(f"Unknown ExecuTorch program writer type: {type(program)}")
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"PTE file was not written correctly: {path}")


def lower_to_xnnpack(exported_program, output_path: Path):
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import to_edge_transform_and_lower

    lower_kwargs = {"partitioner": [XnnpackPartitioner()]}
    # The transforms are recommended by the XNNPACK docs where available. Keep
    # the basic ExecuTorch 1.6 lowering path as a compatibility fallback.
    try:
        from executorch.backends.xnnpack.utils.configs import get_transform_passes
        lower_kwargs["transform_passes"] = get_transform_passes()
    except ImportError:
        print("XNNPACK get_transform_passes() not present; using the standard 1.6 partitioner flow.")

    edge_manager = to_edge_transform_and_lower(exported_program, **lower_kwargs)
    executorch_program = edge_manager.to_executorch()
    write_pte(executorch_program, output_path)


def load_pte_method(pte_path: Path):
    from executorch.runtime import Runtime

    runtime = Runtime.get()
    program = runtime.load_program(str(pte_path))
    return program.load_method("forward")


def runtime_forward(method, input_tensor: torch.Tensor):
    result = method.execute([input_tensor.contiguous().cpu()])
    if isinstance(result, (tuple, list)):
        if not result:
            raise RuntimeError("ExecuTorch returned an empty output list")
        output = result[0]
    else:
        output = result
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"Unexpected ExecuTorch output type: {type(output)}")
    return output


def verify_pte_against_pytorch(pte_path: Path, reference_model, dataset, limit: int):
    if limit > 0:
        selected_indices, _, _ = choose_balanced_indices(dataset, max(1, (limit + 1) // 2), seed=20261218)
        indices = selected_indices[:limit]
    else:
        indices = list(range(len(dataset)))
    count = len(indices)
    if count <= 0:
        raise RuntimeError("No images available for PTE runtime verification")
    reference_model = reference_model.cpu()
    pte_method = load_pte_method(pte_path)
    max_abs = 0.0
    total_abs = 0.0
    elements = 0
    cosine_values = []
    top1_matches = 0
    with torch.inference_mode():
        for index in indices:
            image, _ = dataset[index]
            batch = image.unsqueeze(0).contiguous().cpu()
            reference = reference_model(batch)
            actual = runtime_forward(pte_method, batch)
            if tuple(actual.shape) != (1, 2):
                raise RuntimeError(f"Unexpected PTE output shape: {tuple(actual.shape)}")
            delta = (actual - reference).abs()
            max_abs = max(max_abs, float(delta.max().item()))
            total_abs += float(delta.sum().item())
            elements += delta.numel()
            cosine = torch.nn.functional.cosine_similarity(
                reference.flatten().float(), actual.flatten().float(), dim=0
            )
            cosine_values.append(float(cosine.item()))
            top1_matches += int(actual.argmax(dim=1).item() == reference.argmax(dim=1).item())
    return {
        "images_checked": count,
        "mean_absolute_error": total_abs / max(elements, 1),
        "max_absolute_error": max_abs,
        "mean_cosine_similarity": float(np.mean(cosine_values)),
        "top1_agreement": top1_matches / count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--calibration-per-class", type=int, default=256,
                        help="Maximum images per class used for INT8 activation calibration; 0=all")
    parser.add_argument("--runtime-check-images", type=int, default=64,
                        help="Number of validation images checked through the actual PTE runtime; 0=all")
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Also evaluate PyTorch FP32 and INT8-QDQ on test/. Use only for the final selected candidate.")
    parser.add_argument("--overwrite-output", action="store_true",
                        help="Allow replacing artifacts in this v2 export directory.")
    args = parser.parse_args()

    if args.calibration_per_class < 0 or args.runtime_check_images < 0:
        raise SystemExit("Image limits must be >= 0 (0 means all)")
    if not (args.data / "calibration").is_dir():
        raise SystemExit(
            f"Missing dedicated calibration split: {args.data / 'calibration'}\n"
            "Rebuild the dataset using prepare_spotte_binary_dataset_v2.py. "
            "It now creates train/calibration/val/test splits. Do not calibrate on the final test set."
        )

    # Fail early with clear version diagnostics rather than exporting with an unknown stack.
    try:
        import executorch
        import torchao
        from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
            XNNPACKQuantizer,
            get_symmetric_quantization_config,
        )
        from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
    except Exception as exc:
        raise SystemExit(
            "ExecuTorch XNNPACK PT2E quantization imports failed. Use the pinned export stack "
            "installed by setup_and_download.sh (ExecuTorch 1.6.0 / PyTorch 2.15.0).\n"
            f"Original import error: {exc}"
        ) from exc

    torch_version = torch.__version__.split("+")[0]
    executorch_version = package_version("executorch")
    torchao_version = package_version("torchao")
    if not torch_version.startswith("2.15"):
        raise SystemExit(f"Expected PyTorch 2.15.x for the validated ExecuTorch 1.6 flow, found {torch.__version__}")
    if not str(executorch_version).startswith("1.6"):
        raise SystemExit(f"Expected ExecuTorch 1.6.x, found {executorch_version}")

    if args.output.exists() and any(args.output.iterdir()) and not args.overwrite_output:
        raise SystemExit(
            f"Export directory is not empty: {args.output}. Choose a new directory or pass --overwrite-output."
        )
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    model, training_metadata, weights_path = load_trained_model(args.checkpoint_dir)
    model.cpu().eval()
    calibration_dataset = make_dataset(args.data / "calibration")
    validation_dataset = make_dataset(args.data / "val")
    # Keep test/ sealed unless this is the one final evaluation for the selected candidate.
    test_dataset = make_dataset(args.data / "test") if args.evaluate_test else None
    calibration_indices, calibration_available_counts, calibration_selected_counts = choose_balanced_indices(
        calibration_dataset, args.calibration_per_class, args.seed
    )
    print(f"PyTorch: {torch.__version__}; ExecuTorch: {executorch_version}; TorchAO: {torchao_version}")
    print(
        f"Calibration images: {len(calibration_indices)} "
        f"(available: {calibration_available_counts}; selected: {calibration_selected_counts})"
    )
    print(f"Validation images for PTE runtime parity: {len(validation_dataset)}")
    if test_dataset is not None:
        print(f"Final test images (explicitly requested): {len(test_dataset)}")
    else:
        print("Final test split was not opened; pass --evaluate-test only after candidate selection.")
    if any(calibration_selected_counts[name] < 20 for name in ("nsfw", "sfw")):
        raise SystemExit(
            "Too few calibration images. Provide at least 20 images per class in the dedicated calibration split."
        )

    example_inputs = (torch.zeros(1, 3, 224, 224, dtype=torch.float32),)

    # 1. Export FP32 XNNPACK reference.
    print("\n[1/6] Exporting FP32 model to XNNPACK...")
    fp32_path = args.output / "spotte_mobilenetv4_binary_fp32_xnnpack.pte"
    fp32_exported = torch.export.export(model, example_inputs)
    lower_to_xnnpack(fp32_exported, fp32_path)
    print(f"FP32 PTE: {fp32_path} ({size_mib(fp32_path):.2f} MiB)")

    # 2. Prepare PT2E static quantization. Per-channel INT8 weights; calibrated
    # INT8 activations, with asymmetric activation ranges, using XNNPACK's config.
    print("\n[2/6] Preparing XNNPACK PT2E static INT8 quantization...")
    quantizer = XNNPACKQuantizer()
    quantizer.set_global(get_symmetric_quantization_config(is_per_channel=True))
    exported_for_quantization = torch.export.export(model, example_inputs).module()
    prepared_model = prepare_pt2e(exported_for_quantization, quantizer)
    move_exported_model_to_eval(prepared_model)

    # 3. Calibrate activation ranges with real, unaugmented, balanced images.
    print("\n[3/6] Calibrating activation ranges from the calibration split...")
    for position, dataset_index in enumerate(calibration_indices, start=1):
        image, _ = calibration_dataset[dataset_index]
        with torch.inference_mode():
            prepared_model(image.unsqueeze(0).contiguous())
        if position % 50 == 0 or position == len(calibration_indices):
            print(f"  calibrated {position}/{len(calibration_indices)}")

    # 4. Convert the calibrated graph to quantized Q/DQ form.
    print("\n[4/6] Converting prepared FP32 graph to INT8 Q/DQ graph...")
    int8_model = convert_pt2e(prepared_model)
    move_exported_model_to_eval(int8_model)
    graph_text = str(int8_model.graph)
    quant_ops = {
        "quantize_per_tensor": graph_text.count("quantize_per_tensor"),
        "dequantize_per_tensor": graph_text.count("dequantize_per_tensor"),
        "quantize_per_channel": graph_text.count("quantize_per_channel"),
        "dequantize_per_channel": graph_text.count("dequantize_per_channel"),
    }
    if sum(quant_ops.values()) == 0:
        raise RuntimeError("No quantize/dequantize ops found after PT2E conversion; refusing to label this INT8.")
    (args.output / "int8_converted_graph.txt").write_text(graph_text)
    print(f"Quantization graph operation counts: {quant_ops}")

    # 5. Test-set classification evaluation is strictly opt-in. Runtime parity below
    # uses val/ so iterative exports do not repeatedly consume the final test set.
    fp32_metrics = None
    int8_metrics = None
    agreement = None
    if test_dataset is not None:
        print("\n[5/6] Evaluating FP32 and converted INT8 graphs on the explicitly requested final test set...")
        fp32_metrics = evaluate_torch_model(model, test_dataset)
        int8_metrics = evaluate_torch_model(int8_model, test_dataset)
        for name, metrics in (("FP32", fp32_metrics), ("INT8-QDQ", int8_metrics)):
            print(f"{name} accuracy: {metrics['accuracy']:.4f}")
            print(f"{name} confusion matrix [true nsfw,sfw x pred nsfw,sfw]: {metrics['confusion_matrix_rows_true_nsfw_sfw_cols_pred_nsfw_sfw']}")
        agreement = float(np.mean(np.asarray(fp32_metrics["predictions"]) == np.asarray(int8_metrics["predictions"])))
        print(f"FP32 vs INT8-QDQ top-1 agreement: {agreement:.4f}")
    else:
        print("\n[5/6] Skipping final test metrics (test split remains sealed).")

    # 6. Export the INT8 graph and run actual ExecuTorch PTE runtime checks.
    print("\n[6/6] Lowering INT8 graph to XNNPACK and verifying actual PTE runtime...")
    int8_path = args.output / "spotte_mobilenetv4_binary_int8_xnnpack.pte"
    int8_exported = torch.export.export(int8_model, example_inputs)
    lower_to_xnnpack(int8_exported, int8_path)
    print(f"INT8 PTE: {int8_path} ({size_mib(int8_path):.2f} MiB)")

    # Use a bounded prefix of val/ for the runtime parity gate; test/ stays sealed by default.
    int8_runtime_parity = verify_pte_against_pytorch(
        int8_path, int8_model, validation_dataset, args.runtime_check_images
    )
    fp32_runtime_parity = verify_pte_against_pytorch(
        fp32_path, model, validation_dataset, args.runtime_check_images
    )
    print("FP32 PTE runtime parity:", fp32_runtime_parity)
    print("INT8 PTE runtime parity:", int8_runtime_parity)

    report = {
        "format_version": 1,
        "architecture": ARCH,
        "class_names": ["nsfw", "sfw"],
        "class_to_index": EXPECTED_CLASSES,
        "input_contract": {
            "shape": [1, 3, 224, 224],
            "dtype": "float32",
            "layout": "NCHW RGB",
            "range": [0.0, 1.0],
            "resize": "stretch 224x224 bilinear",
            "normalization_inside_graph": True,
            "mean": training_metadata.get("mean", [0.485, 0.456, 0.406]),
            "std": training_metadata.get("std", [0.229, 0.224, 0.225]),
        },
        "quantization": {
            "method": "PT2E post-training static quantization",
            "backend": "ExecuTorch XNNPACK",
            "weight_dtype": "int8 symmetric per-channel",
            "activation_dtype": "int8 calibrated static activation ranges",
            "calibration_split": str(args.data / "calibration"),
            "calibration_images_total": len(calibration_indices),
            "calibration_images_available_by_class": calibration_available_counts,
            "calibration_images_selected_by_class": calibration_selected_counts,
            "quantization_graph_ops": quant_ops,
            "external_input_dtype": "float32",
            "external_output_dtype": "float32 logits",
            "note": "INT8 is used internally; graph input and output remain float32 through quantize/dequantize boundaries.",
        },
        "versions": {
            "python": sys.version,
            "torch": torch.__version__,
            "executorch": executorch_version,
            "torchao": torchao_version,
            "timm": timm.__version__,
        },
        "source_checkpoint": str(weights_path),
        "source_checkpoint_sha256": sha256_file(weights_path),
        "validation_split_for_pte_runtime_parity": str(args.data / "val"),
        "validation_sample_count": len(validation_dataset),
        "test_evaluation_performed": bool(args.evaluate_test),
        "test_split": str(args.data / "test") if test_dataset is not None else None,
        "test_sample_count": len(test_dataset) if test_dataset is not None else 0,
        "fp32_pytorch_test": ({
            k: v for k, v in fp32_metrics.items()
            if k not in {"targets", "predictions", "nsfw_probabilities"}
        } if fp32_metrics is not None else None),
        "int8_qdq_pytorch_test": ({
            k: v for k, v in int8_metrics.items()
            if k not in {"targets", "predictions", "nsfw_probabilities"}
        } if int8_metrics is not None else None),
        "fp32_vs_int8_pytorch_top1_agreement": agreement,
        "fp32_pte": {
            "path": fp32_path.name,
            "size_bytes": fp32_path.stat().st_size,
            "size_mib": size_mib(fp32_path),
            "sha256": sha256_file(fp32_path),
            "runtime_parity": fp32_runtime_parity,
        },
        "int8_pte": {
            "path": int8_path.name,
            "size_bytes": int8_path.stat().st_size,
            "size_mib": size_mib(int8_path),
            "sha256": sha256_file(int8_path),
            "runtime_parity": int8_runtime_parity,
        },
        "int8_vs_fp32_pte_size_ratio": int8_path.stat().st_size / fp32_path.stat().st_size,
        "production_approval": "NOT_APPROVED_AUTOMATICALLY; review rights, policy challenge metrics, PTE parity, and physical-device iOS/Android behaviour.",
    }
    report_path = args.output / "quantization_export_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    print("\nEXPORT COMPLETE")
    print(f"FP32 PTE: {fp32_path} ({size_mib(fp32_path):.2f} MiB)")
    print(f"INT8 PTE: {int8_path} ({size_mib(int8_path):.2f} MiB)")
    print(f"INT8/FP32 file-size ratio: {report['int8_vs_fp32_pte_size_ratio']:.3f}")
    print(f"Report: {report_path}")
    print("Do not ship until the INT8 model passes the dedicated swimwear and prohibited-exposure test suite on real iOS and Android devices.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
