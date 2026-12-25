# Purpose: Evaluate pretrained YOLO football detection
# and measure detection performance against manually
# identified football positions.

import argparse
import csv
import hashlib
import json

from datetime import datetime
from math import hypot
from pathlib import Path
from time import perf_counter

import cv2
from ultralytics import YOLO


# Manually identified football centers in Play 03.
# Coordinates are in original 1920x1080 pixels.

SOURCE_HASH = (
    "d6d6a38cbce20a5dce8bdfd7b64765"
    "ec765ac94db1ea5fa3ebc7ad69930d4106"
)

VISIBLE_BALL = {
    205: (992, 396),
    208: (930, 416),
    210: (886, 444),
    212: (840, 472)
}

MATCH_RADIUS = 20


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="yolo11s.pt"
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.05
    )

    args = parser.parse_args()

    source = Path("data/raw/play_03.mp4")

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        Path("benchmarks/ball_detection") /
        timestamp
    )

    images_dir = output_dir / "frames"

    images_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    start_time = perf_counter()

    # Verify that manual annotations correspond
    # to the exact original video.

    source_hash = hashlib.sha256(
        source.read_bytes()
    ).hexdigest()

    reference = (
        VISIBLE_BALL
        if source_hash == SOURCE_HASH
        else {}
    )

    if not reference:

        print(
            "Source differs: skipping manual "
            "ball-center evaluation."
        )

    model = YOLO(args.model)

    # Identify the sports-ball class.

    ball_class = next(
        idx
        for idx, name in model.names.items()
        if name.lower() == "sports ball"
    )

    cap = cv2.VideoCapture(str(source))

    rows = []

    frame_number = 0
    inference_time = 0.0

    print("\n--- Football Detection Test ---")

    print(f"Model: {args.model}")
    print(f"Image size: {args.imgsz}")
    print(f"Confidence: {args.conf}")
    print(f"Ball class: {ball_class}")
    print("Device: CPU\n")

    try:

        if not cap.isOpened():

            raise RuntimeError(
                f"Cannot open {source}"
            )

        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            raise RuntimeError("Invalid source FPS")

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame_number += 1

            # Process every tenth frame and
            # all manually annotated frames.

            if (
                (frame_number - 1) % 10 != 0
                and frame_number not in VISIBLE_BALL
            ):
                continue

            # Measure YOLO inference time.

            start = perf_counter()

            result = model.predict(
                source=frame,
                classes=[ball_class],
                conf=args.conf,
                imgsz=args.imgsz,
                device="cpu",
                verbose=False
            )[0]

            inference_ms = (
                perf_counter() - start
            ) * 1000

            inference_time += inference_ms / 1000

            candidates = []

            # Collect and visualize predictions.

            for box in result.boxes:

                x1, y1, x2, y2 = (
                    box.xyxy[0].tolist()
                )

                confidence = float(
                    box.conf[0].item()
                )

                candidates.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": confidence
                })

                cv2.rectangle(
                    frame,
                    (round(x1), round(y1)),
                    (round(x2), round(y2)),
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Ball? {confidence:.2f}",
                    (
                        round(x1),
                        max(20, round(y1) - 8)
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )

            # Compare against manually identified
            # football positions when available.

            ground_truth = reference.get(
                frame_number
            )

            distance = None
            hit = None

            if ground_truth is not None:

                distances = []

                for candidate in candidates:

                    x1, y1, x2, y2 = (
                        candidate["bbox"]
                    )

                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2

                    error = hypot(
                        center_x - ground_truth[0],
                        center_y - ground_truth[1]
                    )

                    distances.append(error)

                distance = min(
                    distances,
                    default=None
                )

                hit = (
                    distance is not None
                    and distance <= MATCH_RADIUS
                )

                # Green circle represents the
                # manually identified football.

                cv2.circle(
                    frame,
                    ground_truth,
                    MATCH_RADIUS,
                    (0, 255, 0),
                    2
                )

            cv2.putText(
                frame,
                f"Frame {frame_number} | "
                f"Candidates: {len(candidates)}",
                (110, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (255, 255, 255),
                2
            )

            # Save annotated evaluation image.

            image_path = (
                images_dir /
                f"frame_{frame_number:04d}.jpg"
            )

            if not cv2.imwrite(
                str(image_path),
                frame
            ):

                raise RuntimeError(
                    "Cannot save annotated frame"
                )

            # Record experimental results.

            rows.append({

                "frame": frame_number,

                "time_s": (
                    (frame_number - 1) / fps
                ),

                "candidates": len(candidates),

                "max_confidence": max(
                    (
                        d["confidence"]
                        for d in candidates
                    ),
                    default=0
                ),

                "inference_ms": round(
                    inference_ms, 2
                ),

                "manual_center": (
                    json.dumps(ground_truth)
                    if ground_truth
                    else ""
                ),

                "nearest_center_error_px": (
                    round(distance, 2)
                    if distance is not None
                    else ""
                ),

                "manual_hit": (
                    hit
                    if hit is not None
                    else ""
                ),

                "detections": json.dumps(
                    candidates
                )

            })

            print(
                f"Frame {frame_number:3d} | "
                f"Candidates: {len(candidates)} | "
                f"{inference_ms:.1f} ms"
            )

    finally:

        cap.release()

    if not rows:

        raise RuntimeError(
            "No sampled frames processed"
        )

    # Export per-frame benchmark results.

    csv_path = output_dir / "results.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    # Calculate performance metrics.

    detected_frames = sum(
        row["candidates"] > 0
        for row in rows
    )

    labeled_frames = [
        row
        for row in rows
        if row["manual_hit"] != ""
    ]

    hits = sum(
        row["manual_hit"] is True
        for row in labeled_frames
    )

    coverage = (
        detected_frames / len(rows)
    ) * 100

    hit_rate = (
        hits / len(labeled_frames) * 100
        if labeled_frames
        else None
    )

    elapsed_time = (
        perf_counter() - start_time
    )

    # Generate benchmark summary.

    report = {

        "model": args.model,

        "imgsz": args.imgsz,

        "confidence": args.conf,

        "device": "cpu",

        "source_frames": frame_number,

        "source_duration_s": round(
            frame_number / fps, 2
        ),

        "sampled_frames": len(rows),

        "frames_with_candidates": (
            detected_frames
        ),

        "candidate_coverage_percent": round(
            coverage, 2
        ),

        "visible_ball_test_frames": len(
            labeled_frames
        ),

        "visible_ball_hits": hits,

        "visible_ball_hit_rate_percent": (
            round(hit_rate, 2)
            if hit_rate is not None
            else None
        ),

        "match_radius_px": MATCH_RADIUS,

        "mean_prediction_ms": round(
            inference_time / len(rows) * 1000,
            2
        ),

        "runtime_s": round(
            elapsed_time, 2
        )

    }

    summary_path = (
        output_dir / "summary.json"
    )

    summary_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n--- Ball Detection Baseline ---")

    print(
        json.dumps(
            report,
            indent=2
        )
    )

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()