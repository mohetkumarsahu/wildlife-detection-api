
import cv2
import json
import uuid
import numpy as np

from pathlib import Path
from datetime import datetime
from app.services.image_processor import process_wildlife_image


import os

BASE_DIR = Path(__file__).resolve().parents[2]
STORAGE_DIR = Path(os.getenv("WILDLIFE_STORAGE_DIR", str(BASE_DIR)))

UPLOAD_DIR = STORAGE_DIR / "uploads"
OUTPUT_DIR = STORAGE_DIR / "outputs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def process_wildlife_video(
    video_path,
    models,
    registry,
    sample_interval=10,
    detector_conf=0.25,
    segmenter_conf=0.25,
    imgsz=960
):
    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(video_path)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Could not open video file")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid video properties")

    duration = total_frames / fps
    output_id = uuid.uuid4().hex[:12]

    output_video = OUTPUT_DIR / f"{output_id}_annotated.mp4"
    output_json = OUTPUT_DIR / f"{output_id}_report.json"

    # Ensure dimensions are even for MP4 encoding.
    output_width = width - (width % 2)
    output_height = height - (height % 2)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_video),
        fourcc,
        fps,
        (output_width, output_height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not initialize video writer")

    sample_records = []
    latest_annotated_frame = None
    frame_index = 0
    next_sample_time = 0.0
    sample_count = 0

    temp_frame = UPLOAD_DIR / f"{output_id}_sample.jpg"

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            current_time = frame_index / fps

            if current_time >= next_sample_time:
                cv2.imwrite(str(temp_frame), frame)

                instances, report, annotated_path = process_wildlife_image(
                    image_path=temp_frame,
                    models=models,
                    registry=registry,
                    detector_conf=detector_conf,
                    segmenter_conf=segmenter_conf,
                    imgsz=imgsz
                )

                annotated = cv2.imread(str(annotated_path))

                if annotated is None:
                    raise RuntimeError(
                        f"Could not read annotated frame: {annotated_path}"
                    )

                latest_annotated_frame = cv2.resize(
                    annotated,
                    (output_width, output_height)
                )

                sample_records.append({
                    "timestamp_seconds": round(current_time, 2),
                    "animal_count": len(instances),
                    "report": report
                })

                sample_count += 1
                next_sample_time += sample_interval

            if latest_annotated_frame is not None:
                writer.write(latest_annotated_frame)
            else:
                writer.write(
                    cv2.resize(frame, (output_width, output_height))
                )

            frame_index += 1

    finally:
        cap.release()
        writer.release()

        if temp_frame.exists():
            temp_frame.unlink()

    summary = {
        "video_name": video_path.name,
        "processed_at": datetime.utcnow().isoformat(),
        "duration_seconds": round(duration, 2),
        "fps": fps,
        "sample_interval_seconds": sample_interval,
        "total_video_frames": total_frames,
        "processed_samples": sample_count,
        "sampling_note": (
            "Counts are observations in sampled frames, not unique "
            "animals across the entire video."
        ),
        "samples": sample_records,
        "output_video": str(output_video)
    }

    with open(output_json, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, default=str)

    return summary, output_video
