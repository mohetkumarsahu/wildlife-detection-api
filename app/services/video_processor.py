
import cv2
import json
import uuid
import os

from pathlib import Path
from datetime import datetime, timezone

from app.services.image_processor import process_wildlife_image


# ============================================================
# STORAGE CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

STORAGE_DIR = Path(
    os.getenv("WILDLIFE_STORAGE_DIR", str(BASE_DIR))
)

UPLOAD_DIR = STORAGE_DIR / "uploads"
OUTPUT_DIR = STORAGE_DIR / "outputs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# VIDEO PROCESSING
# ============================================================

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

    if sample_interval <= 0:
        raise ValueError("sample_interval must be greater than zero")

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

    # ========================================================
    # OUTPUT FILES
    # ========================================================

    output_video = OUTPUT_DIR / f"{output_id}_annotated.mp4"

    output_json = OUTPUT_DIR / f"{output_id}_report.json"

    temp_frame = UPLOAD_DIR / f"{output_id}_sample.jpg"

    # ========================================================
    # VIDEO WRITER
    # ========================================================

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

    # ========================================================
    # PROCESSING VARIABLES
    # ========================================================

    sample_records = []

    latest_annotated_frame = None

    frame_index = 0
    next_sample_time = 0.0
    sample_count = 0

    try:

        # ====================================================
        # FRAME-BY-FRAME VIDEO PROCESSING
        # ====================================================

        while True:

            success, frame = cap.read()

            if not success:
                break

            current_time = frame_index / fps

            # -----------------------------------------------
            # PROCESS ONE FRAME EVERY SAMPLE INTERVAL
            # -----------------------------------------------

            if current_time >= next_sample_time:

                cv2.imwrite(str(temp_frame), frame)

                # -------------------------------------------
                # RUN WILDLIFE DETECTION AND SEGMENTATION
                # -------------------------------------------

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

                # -------------------------------------------
                # SAVE INDIVIDUAL ANNOTATED SNAPSHOT
                # -------------------------------------------

                snapshot_number = sample_count + 1

                snapshot_filename = (
                    f"{output_id}_snapshot_{snapshot_number:04d}.jpg"
                )

                snapshot_path = OUTPUT_DIR / snapshot_filename

                snapshot_saved = cv2.imwrite(
                    str(snapshot_path),
                    annotated
                )

                if not snapshot_saved:
                    raise RuntimeError(
                        f"Could not save snapshot: {snapshot_path}"
                    )

                # -------------------------------------------
                # PREPARE FRAME FOR ANNOTATED VIDEO
                # -------------------------------------------

                latest_annotated_frame = cv2.resize(
                    annotated,
                    (output_width, output_height)
                )

                # -------------------------------------------
                # SAVE SNAPSHOT INFORMATION
                # -------------------------------------------

                snapshot_url = f"/outputs/{snapshot_filename}"

                sample_records.append({

                    "snapshot_number": snapshot_number,

                    "timestamp_seconds": round(current_time, 2),

                    "timestamp": str(
                        datetime.utcfromtimestamp(current_time).strftime(
                            "%H:%M:%S"
                        )
                    ),

                    "animal_count": len(instances),

                    "annotated_image_url": snapshot_url,

                    "annotated_image_path": str(snapshot_path),

                    "report": report

                })

                sample_count += 1

                next_sample_time += sample_interval

            # -----------------------------------------------
            # WRITE ANNOTATED VIDEO FRAME
            # -----------------------------------------------

            if latest_annotated_frame is not None:

                writer.write(latest_annotated_frame)

            else:

                writer.write(
                    cv2.resize(
                        frame,
                        (output_width, output_height)
                    )
                )

            frame_index += 1

    finally:

        cap.release()

        writer.release()

        if temp_frame.exists():
            temp_frame.unlink()

    # ========================================================
    # FINAL VIDEO SUMMARY
    # ========================================================

    total_observations = sum(
        sample["animal_count"]
        for sample in sample_records
    )

    summary = {

        "status": "success",

        "video_id": output_id,

        "video_name": video_path.name,

        "processed_at": datetime.now(timezone.utc).isoformat(),

        "duration_seconds": round(duration, 2),

        "fps": fps,

        "sample_interval_seconds": sample_interval,

        "total_video_frames": total_frames,

        "processed_samples": sample_count,

        "total_animal_observations": total_observations,

        "snapshot_directory": str(OUTPUT_DIR),

        "snapshots": [
            {
                "snapshot_number": sample["snapshot_number"],
                "timestamp_seconds": sample["timestamp_seconds"],
                "timestamp": sample["timestamp"],
                "annotated_image_url": sample["annotated_image_url"],
                "animal_count": sample["animal_count"],
                "report": sample["report"]
            }
            for sample in sample_records
        ],

        "samples": sample_records,

        "output_video": f"/outputs/{output_video.name}",

        "output_video_path": str(output_video),

        "output_report": f"/outputs/{output_json.name}",

        "sampling_note": (
            "Each snapshot is independently analysed. "
            "Counts represent observations in sampled frames, "
            "not unique animals across the entire video."
        )

    }

    # ========================================================
    # SAVE JSON REPORT
    # ========================================================

    with open(output_json, "w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            indent=2,
            default=str
        )

    return summary, output_video
