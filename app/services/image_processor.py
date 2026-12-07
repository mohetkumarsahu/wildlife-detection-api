import os
import json
import uuid
from pathlib import Path

import cv2
import numpy as np

from app.services.embedding_service import extract_embedding


BASE_DIR = Path(__file__).resolve().parents[2]
STORAGE_DIR = Path(os.getenv("WILDLIFE_STORAGE_DIR", str(BASE_DIR)))

UPLOAD_DIR = STORAGE_DIR / "uploads"
OUTPUT_DIR = STORAGE_DIR / "outputs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DETECTOR_CONFIDENCE = 0.25
SEGMENTER_CONFIDENCE = 0.25
IMAGE_SIZE = 960
ELEPHANT_IOU_THRESHOLD = 0.30


def calculate_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def extract_mask_crop(image, box, mask):
    height, width = image.shape[:2]

    x1, y1, x2, y2 = map(int, box)

    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = image[y1:y2, x1:x2].copy()

    if mask is not None:
        resized_mask = cv2.resize(
            mask.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

        binary_mask = resized_mask[y1:y2, x1:x2] > 0.5

        if binary_mask.shape != crop.shape[:2]:
            return crop

        crop[~binary_mask] = 0

    return crop


def get_detections(result, class_names, source, image_shape):
    detections = []

    if result.boxes is None:
        return detections

    height, width = image_shape[:2]

    masks = None
    if result.masks is not None:
        masks = result.masks.data.cpu().numpy()

    for index, box in enumerate(result.boxes):
        class_id = int(box.cls.item())
        species = str(class_names[class_id]).lower()

        confidence = float(box.conf.item())

        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()

        x1 = max(0, min(float(x1), width - 1))
        y1 = max(0, min(float(y1), height - 1))
        x2 = max(0, min(float(x2), width))
        y2 = max(0, min(float(y2), height))

        mask = None
        if masks is not None and index < len(masks):
            mask = masks[index]

        detections.append({
            "species": species,
            "confidence": confidence,
            "box": [x1, y1, x2, y2],
            "mask": mask,
            "source": source
        })

    return detections


def process_wildlife_image(
    image_path,
    models,
    registry,
    detector_conf=DETECTOR_CONFIDENCE,
    segmenter_conf=SEGMENTER_CONFIDENCE,
    imgsz=IMAGE_SIZE
):
    image_path = Path(image_path)

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    height, width = image.shape[:2]

    detector_result = models["detector"].predict(
        source=image,
        imgsz=imgsz,
        conf=detector_conf,
        device=models["device"],
        verbose=False
    )[0]

    segmenter_result = models["segmenter"].predict(
        source=image,
        imgsz=imgsz,
        conf=segmenter_conf,
        device=models["device"],
        verbose=False
    )[0]

    detector_detections = get_detections(
        detector_result,
        models["detector"].names,
        "detector",
        image.shape
    )

    segmenter_detections = get_detections(
        segmenter_result,
        models["segmenter"].names,
        "segmenter",
        image.shape
    )

    # Keep detector detections for buffalo, rhino, zebra.
    candidates = [
        item for item in detector_detections
        if item["species"] in {"buffalo", "rhino", "zebra"}
    ]

    detector_elephants = [
        item for item in detector_detections
        if item["species"] == "elephant"
    ]

    segmenter_elephants = [
        item for item in segmenter_detections
        if item["species"] == "elephant"
    ]

    # Prefer segmentation results for elephants.
    for seg_elephant in segmenter_elephants:
        candidates.append(seg_elephant)

    # Keep detector elephants that have no overlapping segmentation result.
    for det_elephant in detector_elephants:
        overlaps = [
            calculate_iou(det_elephant["box"], seg["box"])
            for seg in segmenter_elephants
        ]

        if not overlaps or max(overlaps) < ELEPHANT_IOU_THRESHOLD:
            candidates.append(det_elephant)

    # Leopard and wolf are provided by the segmentation model.
    candidates.extend([
        item for item in segmenter_detections
        if item["species"] in {"leopard", "wolf"}
    ])

    annotated = image.copy()
    used_ids = set()
    instances = []
    errors = []

    for detection in candidates:
        species = detection["species"]
        box = detection["box"]

        crop = extract_mask_crop(
            image,
            box,
            detection["mask"]
        )

        if crop is None or crop.size == 0:
            errors.append({
                "species": species,
                "error": "Empty crop"
            })
            continue

        try:
            embedding = extract_embedding(
                crop,
                models["dino"],
                models["dino_transform"],
                models["device"]
            )

            animal_id, similarity, status = registry.identify_animal(
                species,
                embedding,
                used_ids
            )

        except Exception as exc:
            errors.append({
                "species": species,
                "error": str(exc)
            })
            continue

        x1, y1, x2, y2 = map(int, box)

        label = f"{species} | {animal_id} | {detection['confidence']:.2f}"

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

        instances.append({
            "animal_id": animal_id,
            "species": species,
            "confidence": round(detection["confidence"], 4),
            "similarity": (
                round(similarity, 4) if similarity >= 0 else None
            ),
            "identity_status": status,
            "source": detection["source"],
            "box": [round(float(v), 2) for v in box],
            "segmentation_used": detection["mask"] is not None
        })

    # Save updated registry after processing the image.
    registry.save()

    run_id = uuid.uuid4().hex[:12]

    output_image = OUTPUT_DIR / f"{run_id}_annotated.jpg"
    report_path = OUTPUT_DIR / f"{run_id}_report.json"

    if not cv2.imwrite(str(output_image), annotated):
        raise RuntimeError("Could not save annotated image.")

    species_counts = {}

    for item in instances:
        species_counts[item["species"]] = (
            species_counts.get(item["species"], 0) + 1
        )

    report = {
        "run_id": run_id,
        "source_image": image_path.name,
        "image_width": width,
        "image_height": height,
        "total_animals": len(instances),
        "species_counts": species_counts,
        "detections": instances,
        "processing_errors": errors,
        "annotated_image": str(output_image)
    }

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    return instances, report, str(output_image)
