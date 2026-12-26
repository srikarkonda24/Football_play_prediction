# Purpose: Evaluate football-specific spatial constraints
# for small-object detection during the snap.
#
# Compare:
# 1. Full-frame YOLO detection
# 2. Restricted backfield YOLO detection

import csv
import hashlib

from datetime import datetime
from math import hypot
from pathlib import Path
from time import perf_counter

import cv2
from ultralytics import YOLO


SOURCE = Path("data/raw/play_03.mp4")

SOURCE_HASH = (
    "d6d6a38cbce20a5dce8bdfd7b64765"
    "ec765ac94db1ea5fa3ebc7ad69930d4106"
)


# Region of interest (ROI).
# Based on the opening offensive formation.
#
# Contains the quarterback, running back,
# and expected center-to-quarterback snap corridor.
#
# Format: x1, y1, x2, y2

ROI = (340, 450, 1000, 780)


# Approximate manually identified football centers
# in the original 1920x1080 video.
#
# These coordinates are used only for evaluation,
# not as inputs to YOLO.

BALL_CENTERS = {
    70: (800, 610),
    72: (717, 601),
    74: (665, 588),
    76: (627, 581),
    78: (618, 580)
}


# Maximum acceptable center error in pixels.

MATCH_RADIUS = 20


def detect(
    model,
    ball_class,
    frame,
    region=None
):

    offset_x = 0
    offset_y = 0

    # Restrict detection to the expected
    # football search region if provided.

    if region is not None:

        offset_x, offset_y, x2, y2 = region

        frame = frame[
            offset_y:y2,
            offset_x:x2
        ]

    start = perf_counter()

    result = model.predict(
        source=frame,
        classes=[ball_class],
        conf=0.05,
        imgsz=1280,
        device="cpu",
        verbose=False
    )[0]

    candidates = []

    for box in result.boxes:

        x1, y1, x2, y2 = (
            box.xyxy[0].tolist()
        )

        confidence = float(
            box.conf[0].item()
        )

        # Convert crop-relative coordinates
        # back into original image coordinates.

        candidates.append((
            x1 + offset_x,
            y1 + offset_y,
            x2 + offset_x,
            y2 + offset_y,
            confidence
        ))

    elapsed_ms = (
        perf_counter() - start
    ) * 1000

    return candidates, elapsed_ms


def main():

    # Verify that the manually identified positions
    # correspond to the correct original clip.

    source_hash = hashlib.sha256(
        SOURCE.read_bytes()
    ).hexdigest()

    if source_hash != SOURCE_HASH:

        raise ValueError(
            "This experiment requires the "
            "original Play 03 clip."
        )

    # Load existing pretrained YOLO model.

    model = YOLO("yolo11s.pt")

    ball_class = next(
        index
        for index, name in model.names.items()
        if name.lower() == "sports ball"
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        Path("benchmarks/snap_detection") /
        timestamp
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    cap = cv2.VideoCapture(
        str(SOURCE)
    )

    rows = []

    print("\n--- Snap Detection Experiment ---")

    print("Model: YOLO11s")
    print("Confidence threshold: 0.05")
    print("Inference resolution: 1280")
    print("Device: CPU")

    print(f"Search region: {ROI}")

    print(
        f"Evaluation frames: "
        f"{len(BALL_CENTERS)}"
    )

    try:

        if not cap.isOpened():

            raise RuntimeError(
                "Cannot open Play 03"
            )

        # Warm up the model for both image sizes.
        # Warm-up is excluded from benchmark results.

        success, first_frame = cap.read()

        if not success:

            raise RuntimeError(
                "Cannot read opening frame"
            )

        print("\nWarming up model...")

        detect(
            model,
            ball_class,
            first_frame
        )

        detect(
            model,
            ball_class,
            first_frame,
            ROI
        )

        print("\nRunning comparison...\n")

        # Process frames sequentially to preserve
        # correct frame numbering.

        for frame_number in range(
            2,
            max(BALL_CENTERS) + 1
        ):

            success, frame = cap.read()

            if not success:

                raise RuntimeError(
                    "Unexpected end of clip"
                )

            if frame_number not in BALL_CENTERS:

                continue

            ground_x, ground_y = (
                BALL_CENTERS[frame_number]
            )

            # Compare both approaches on
            # exactly the same video frames.

            experiments = [

                ("full", None),

                ("backfield", ROI)

            ]

            for mode, region in experiments:

                candidates, elapsed_ms = detect(
                    model,
                    ball_class,
                    frame,
                    region
                )

                errors = []

                # Calculate distance between
                # predicted and actual ball centers.

                for candidate in candidates:

                    x1, y1, x2, y2, confidence = (
                        candidate
                    )

                    center_x = (x1 + x2) / 2

                    center_y = (y1 + y2) / 2

                    error = hypot(
                        center_x - ground_x,
                        center_y - ground_y
                    )

                    errors.append(error)

                nearest_error = min(
                    errors,
                    default=None
                )

                hit = (
                    nearest_error is not None
                    and nearest_error <= MATCH_RADIUS
                )

                # Record experimental data.

                rows.append({

                    "mode": mode,

                    "frame": frame_number,

                    "candidates": len(candidates),

                    "nearest_error_px": (
                        round(nearest_error, 2)
                        if nearest_error is not None
                        else ""
                    ),

                    "hit": int(hit),

                    "prediction_ms": round(
                        elapsed_ms,
                        2
                    )

                })

                # Visualize the experiment.

                annotated = frame.copy()

                # Blue rectangle represents the
                # restricted search region.

                if region is not None:

                    x1, y1, x2, y2 = region

                    cv2.rectangle(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        (255, 180, 0),
                        2
                    )

                # Yellow boxes represent
                # YOLO football candidates.

                for candidate in candidates:

                    x1, y1, x2, y2, confidence = (
                        candidate
                    )

                    cv2.rectangle(
                        annotated,
                        (
                            round(x1),
                            round(y1)
                        ),
                        (
                            round(x2),
                            round(y2)
                        ),
                        (0, 255, 255),
                        2
                    )

                    cv2.putText(
                        annotated,
                        f"Ball? {confidence:.2f}",
                        (
                            round(x1),
                            max(20, round(y1) - 8)
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2
                    )

                # Green circle represents the
                # manually identified football.

                cv2.circle(
                    annotated,
                    (ground_x, ground_y),
                    MATCH_RADIUS,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    annotated,
                    f"{mode} | Frame {frame_number} "
                    f"| Hit: {hit}",
                    (110, 95),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (255, 255, 255),
                    2
                )

                image_path = (
                    output_dir /
                    f"{mode}_{frame_number}.jpg"
                )

                if not cv2.imwrite(
                    str(image_path),
                    annotated
                ):

                    raise RuntimeError(
                        "Cannot write evaluation image"
                    )

                print(
                    f"{mode:10s} | "
                    f"Frame {frame_number} | "
                    f"Candidates {len(candidates)} | "
                    f"Hit {hit} | "
                    f"{elapsed_ms:.1f} ms"
                )

    finally:

        cap.release()

    if not rows:

        raise RuntimeError(
            "No evaluation frames processed"
        )

    # Export benchmark results.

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

    # Compare final results.

    print("\n========== SNAP DETECTION RESULTS ==========")

    for mode in ("full", "backfield"):

        subset = [

            row
            for row in rows
            if row["mode"] == mode

        ]

        hits = sum(
            row["hit"]
            for row in subset
        )

        hit_rate = (
            hits / len(subset)
        ) * 100

        mean_ms = sum(
            row["prediction_ms"]
            for row in subset
        ) / len(subset)

        total_candidates = sum(
            row["candidates"]
            for row in subset
        )

        print(f"\nApproach: {mode}")

        print(
            f"Frames evaluated: {len(subset)}"
        )

        print(
            f"Successful detections: "
            f"{hits}/{len(subset)}"
        )

        print(
            f"Hit rate: {hit_rate:.2f}%"
        )

        print(
            f"Total candidates: {total_candidates}"
        )

        print(
            f"Mean prediction time: "
            f"{mean_ms:.2f} ms"
        )

    print(
        f"\nResults saved to: {output_dir}"
    )


if __name__ == "__main__":

    main()