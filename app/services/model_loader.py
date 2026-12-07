import os
from pathlib import Path

import torch
from ultralytics import YOLO
from torchvision import transforms


BASE_DIR = Path(__file__).resolve().parents[2]
STORAGE_DIR = Path(os.getenv("WILDLIFE_STORAGE_DIR", str(BASE_DIR)))

DETECTOR_PATH = STORAGE_DIR / "models" / "wildlife_detector.pt"
SEGMENTER_PATH = STORAGE_DIR / "models" / "wildlife_segmenter.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DINO_REPOSITORY = "facebookresearch/dinov2"
DINO_MODEL_NAME = "dinov2_vitb14"


def build_dino_transform():
    return transforms.Compose([
        transforms.Resize(
            (518, 518),
            interpolation=transforms.InterpolationMode.BICUBIC
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        )
    ])


def load_models():
    if not DETECTOR_PATH.exists():
        raise FileNotFoundError(f"Detector not found: {DETECTOR_PATH}")

    if not SEGMENTER_PATH.exists():
        raise FileNotFoundError(f"Segmenter not found: {SEGMENTER_PATH}")

    print("Loading wildlife detector...")
    detector = YOLO(str(DETECTOR_PATH))

    print("Loading wildlife segmenter...")
    segmenter = YOLO(str(SEGMENTER_PATH))

    print("Loading DINOv2...")
    dino_model = torch.hub.load(
        DINO_REPOSITORY,
        DINO_MODEL_NAME
    )

    dino_model = dino_model.to(DEVICE)
    dino_model.eval()

    dino_transform = build_dino_transform()

    print("All models loaded successfully.")
    print("Inference device:", DEVICE)

    return {
        "detector": detector,
        "segmenter": segmenter,
        "dino": dino_model,
        "dino_transform": dino_transform,
        "device": DEVICE
    }
