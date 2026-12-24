#!/usr/bin/env python3

"""Shared PyTorch inference implementation for Spotte MobileNetV4."""

from pathlib import Path
import json

import torch
import torch.nn as nn
import timm

from PIL import Image, ImageFile
from safetensors.torch import load_file
from torchvision import transforms
from torchvision.transforms import InterpolationMode


ImageFile.LOAD_TRUNCATED_IMAGES = False

ARCH = "mobilenetv4_conv_small.e2400_r224_in1k"

CLASS_NAMES = ["nsfw", "sfw"]

EXPECTED_MAPPING = {
    "nsfw": 0,
    "sfw": 1,
}

CHECKPOINT_FILENAME = "mobilenetv4_spotte_binary.safetensors"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tif", ".tiff",
}


class MobileNetV4WithEmbeddedNormalization(nn.Module):

    def __init__(self, backbone, mean, std):
        super().__init__()

        self.backbone = backbone

        self.register_buffer(
            "mean",
            torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1),
        )

        self.register_buffer(
            "std",
            torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1),
        )

    def forward(self, images):
        images = (images - self.mean) / self.std
        return self.backbone(images)


def choose_device(requested="auto"):

    if requested == "auto":

        if torch.cuda.is_available():
            return torch.device("cuda")

        if (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return torch.device("mps")

        return torch.device("cpu")

    device = torch.device(requested)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    if (
        device.type == "mps"
        and not torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is unavailable.")

    return device


def get_default_checkpoint_dir():

    project_root = Path(__file__).resolve().parents[1]

    return project_root / "artifacts" / "model"


def load_model(checkpoint_dir, device="auto"):

    checkpoint_dir = Path(checkpoint_dir)

    weights_path = checkpoint_dir / CHECKPOINT_FILENAME
    metadata_path = checkpoint_dir / "metadata.json"

    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)

    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    if metadata.get("architecture") != ARCH:
        raise RuntimeError(
            f"Architecture mismatch: {metadata.get('architecture')}"
        )

    if metadata.get("class_to_index") != EXPECTED_MAPPING:
        raise RuntimeError(
            f"Class mapping mismatch: {metadata.get('class_to_index')}"
        )

    if metadata.get("input_size") != [3, 224, 224]:
        raise RuntimeError(
            f"Input-size mismatch: {metadata.get('input_size')}"
        )

    if metadata.get("input_layout") != "NCHW":
        raise RuntimeError("Expected NCHW input layout.")

    if metadata.get("input_color") != "RGB":
        raise RuntimeError("Expected RGB input.")

    if metadata.get("input_range") != [0.0, 1.0]:
        raise RuntimeError("Expected float32 input range [0,1].")

    mean = metadata["mean"]
    std = metadata["std"]

    if len(mean) != 3 or len(std) != 3:
        raise RuntimeError("Invalid normalization metadata.")

    backbone = timm.create_model(
        ARCH,
        pretrained=False,
        num_classes=2,
    )

    state = load_file(
        str(weights_path),
        device="cpu",
    )

    backbone.load_state_dict(state, strict=True)

    model = MobileNetV4WithEmbeddedNormalization(
        backbone,
        mean,
        std,
    )

    device = choose_device(str(device))

    model = model.to(device)
    model.eval()

    print("Loaded Spotte MobileNetV4 successfully.")
    print("Architecture:", ARCH)
    print("Classes:", CLASS_NAMES)
    print("Device:", device)
    print("Normalization: embedded in model wrapper")

    return model


def find_images(root):

    root = Path(root)

    if not root.is_dir():
        raise NotADirectoryError(root)

    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def predict(model, image_path, device="cpu", threshold=0.50):

    image_path = Path(image_path)

    image_transform = transforms.Compose([
        transforms.Resize(
            (224, 224),
            interpolation=InterpolationMode.BILINEAR,
        ),
        transforms.ToTensor(),
    ])

    with Image.open(image_path) as source:
        image = source.convert("RGB")
        tensor = image_transform(image).unsqueeze(0)

    device = choose_device(str(device))
    tensor = tensor.to(device)

    model.eval()

    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    nsfw_logit = float(logits[0, 0].item())
    sfw_logit = float(logits[0, 1].item())

    nsfw_score = float(probabilities[0].item())
    sfw_score = float(probabilities[1].item())

    decision = (
        "nsfw"
        if nsfw_score >= threshold
        else "sfw"
    )

    return {
        "threshold_decision": decision,
        "nsfw_score": nsfw_score,
        "sfw_score": sfw_score,
        "confidence": max(nsfw_score, sfw_score),
        "nsfw_logit": nsfw_logit,
        "sfw_logit": sfw_logit,
    }
