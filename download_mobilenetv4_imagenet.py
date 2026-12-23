#!/usr/bin/env python3
"""Download and persist the official timm MobileNetV4-Conv-Small ImageNet-1K weights.

This writes a native timm state_dict as safetensors, so later training can run offline.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import timm
import torch
from safetensors.torch import save_file

MODEL_ID = "hf-hub:timm/mobilenetv4_conv_small.e2400_r224_in1k"
ARCH = "mobilenetv4_conv_small.e2400_r224_in1k"
OUTPUT_DIR = Path("ai/models/pretrained/mobilenetv4_conv_small_imagenet1k")
WEIGHTS_PATH = OUTPUT_DIR / "model.safetensors"
METADATA_PATH = OUTPUT_DIR / "metadata.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading pretrained model from: {MODEL_ID}")
    print("The first run downloads the weights from Hugging Face.")
    model = timm.create_model(MODEL_ID, pretrained=True)
    model.eval()

    classifier = model.get_classifier()
    if not hasattr(classifier, "out_features"):
        raise RuntimeError(
            f"Expected a Linear classifier, received {type(classifier).__name__}. "
            "Inspect this timm model before proceeding."
        )

    state = {
        key: tensor.detach().cpu().contiguous()
        for key, tensor in model.state_dict().items()
    }
    save_file(state, str(WEIGHTS_PATH))

    metadata = {
        "source_model_id": MODEL_ID,
        "timm_architecture": ARCH,
        "source_dataset": "ImageNet-1K",
        "license_declared_by_model_repository": "Apache-2.0",
        "num_classes": int(classifier.out_features),
        "classifier_in_features": int(classifier.in_features),
        "input_size": [3, 224, 224],
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "input_contract_for_spotte_training": "RGB NCHW float32 [0,1], stretch-resize 224x224; normalization embedded in wrapper",
        "weights_file": WEIGHTS_PATH.name,
        "weights_sha256": sha256_file(WEIGHTS_PATH),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n")

    # Verify that the saved state_dict can be loaded into the same local architecture.
    local_model = timm.create_model(ARCH, pretrained=False, num_classes=metadata["num_classes"])
    local_model.load_state_dict(state, strict=True)
    local_model.eval()
    with torch.inference_mode():
        sample = torch.zeros(1, 3, 224, 224)
        output = local_model(sample)
    if tuple(output.shape) != (1, metadata["num_classes"]):
        raise RuntimeError(f"Unexpected verification output shape: {tuple(output.shape)}")

    print("\nSUCCESS: ImageNet pretrained MobileNetV4 downloaded and stored locally.")
    print(f"Weights:   {WEIGHTS_PATH}")
    print(f"Metadata:  {METADATA_PATH}")
    print(f"SHA-256:   {metadata['weights_sha256']}")
    print(f"Classifier: {metadata['classifier_in_features']} -> {metadata['num_classes']}")
    print(f"File size: {WEIGHTS_PATH.stat().st_size / (1024 * 1024):.2f} MiB")
    print(f"Verified output: {tuple(output.shape)}")
    print("The model can now be loaded offline by the training script.")


if __name__ == "__main__":
    main()
