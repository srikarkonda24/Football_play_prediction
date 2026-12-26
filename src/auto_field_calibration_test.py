
# Purpose: Automatically detect candidate
# football field markings without manual landmarks.

import argparse
import json

from pathlib import Path

import cv2
import numpy as np


def detect_markings(frame):

    # Normalize analysis resolution.

    h, w = frame.shape[:2]

    image = cv2.resize(

        frame,

        (960, round(h * 960 / w)),

        interpolation=cv2.INTER_AREA

    )

    hsv = cv2.cvtColor(

        image,

        cv2.COLOR_BGR2HSV

    )

    # Detect green turf.

    turf = cv2.inRange(

        hsv,

        (24, 35, 35),

        (95, 255, 255)

    )

    # Detect white field markings.

    white = cv2.inRange(

        hsv,

        (0, 0, 135),

        (179, 90, 255)

    )

    # Restrict white pixels to areas near turf.

    near_turf = cv2.dilate(

        turf,

        np.ones((13, 13), np.uint8)

    )

    paint = cv2.bitwise_and(

        white,

        near_turf

    )

    # ==================================
    # DETECT LINE SEGMENTS
    # ==================================

    edges = cv2.Canny(

        paint,

        50,

        150

    )

    lines = cv2.HoughLinesP(

        edges,

        1,

        np.pi / 180,

        45,

        minLineLength=45,

        maxLineGap=18

    )

    segments = (

        []

        if lines is None

        else lines.reshape(-1, 4).tolist()

    )

    # ==================================
    # DETECT POTENTIAL HASH MARKS
    # ==================================

    n, _, stats, centroids = (

        cv2.connectedComponentsWithStats(

            paint,

            connectivity=8

        )

    )

    candidates = []

    for i in range(1, n):

        x, y, bw, bh, area = map(

            int,

            stats[i]

        )

        if (

            8 <= area <= 300

            and 2 <= bw <= 35

            and 2 <= bh <= 35

        ):

            if area / (bw * bh) >= 0.18:

                candidates.append({

                    "bbox": [
                        x,
                        y,
                        bw,
                        bh
                    ],

                    "center":
                        centroids[i].tolist()

                })

    return (

        image,

        paint,

        segments,

        candidates

    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "video",

        type=Path

    )

    parser.add_argument(

        "--samples",

        type=int,

        default=5

    )

    args = parser.parse_args()

    if args.samples < 1:

        raise ValueError(
            "--samples must be positive"
        )

    cap = cv2.VideoCapture(

        str(args.video)

    )

    folder = (

        Path("benchmarks/auto_field_markings")

        / args.video.stem

    )

    folder.mkdir(

        parents=True,

        exist_ok=True

    )

    rows = []

    try:

        if not cap.isOpened():

            raise RuntimeError(
                "Cannot open video"
            )

        count = int(

            cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )

        )

        if count <= 0:

            raise RuntimeError(
                "Cannot determine frame count"
            )

        # Automatically sample frames throughout
        # the video rather than selecting landmarks.

        indices = sorted(

            set(

                np.linspace(

                    0,

                    count - 1,

                    min(count, args.samples)

                ).round().astype(int)

            )

        )

        for index in indices:

            cap.set(

                cv2.CAP_PROP_POS_FRAMES,

                int(index)

            )

            ok, frame = cap.read()

            if not ok:

                raise RuntimeError(

                    f"Cannot read frame {index + 1}"

                )

            (
                image,
                paint,
                lines,
                hashes
            ) = detect_markings(frame)

            overlay = image.copy()

            # Draw potential yard lines in cyan.

            for x1, y1, x2, y2 in lines:

                cv2.line(

                    overlay,

                    (x1, y1),

                    (x2, y2),

                    (255, 210, 0),

                    2

                )

            # Draw potential hash marks in orange.

            for item in hashes:

                x, y, w, h = item["bbox"]

                cv2.rectangle(

                    overlay,

                    (x, y),

                    (x + w, y + h),

                    (0, 165, 255),

                    2

                )

            # Save diagnostic images.

            for name, pic in (

                ("original", image),

                ("mask", paint),

                ("candidates", overlay)

            ):

                path = (

                    folder

                    / f"frame_{index + 1:04d}_{name}.png"

                )

                if not cv2.imwrite(

                    str(path),

                    pic

                ):

                    raise RuntimeError(
                        f"Cannot write {path}"
                    )

            # Record detected candidate coordinates.

            rows.append({

                "frame": int(index + 1),

                "analysis_width":
                    image.shape[1],

                "analysis_height":
                    image.shape[0],

                "line_segment_candidates":
                    lines,

                "small_marking_candidates":
                    hashes

            })

            print(

                f"Frame {index + 1}: "

                f"{len(lines)} line segments, "

                f"{len(hashes)} small components"

            )

    finally:

        cap.release()

    (
        folder / "candidates.json"
    ).write_text(

        json.dumps(
            rows,
            indent=2
        ),

        encoding="utf-8"

    )

    print(
        f"Output: {folder}"
    )

    print(

        "Candidate detections only; "
        "no homography or yard coordinates estimated."

    )


if __name__ == "__main__":

    main()
