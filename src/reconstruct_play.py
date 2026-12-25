# Purpose: Reconstruct player movements in real-world
# field coordinates and visualize the original footage
# alongside a compact top-down field representation.

from collections import defaultdict, deque
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from recovering_field_mapper import RecoveringFieldMapper


# Visualization configuration.

WIDTH, HEIGHT = 960, 540

GRAPH_HEIGHT = 930

SCALE = 15

LEFT, TOP = 68, 74


def plot_point(x, y):

    return (
        round(LEFT + (45 - x) * SCALE),
        round(TOP + y * SCALE)
    )


def draw_field(
    positions,
    trails,
    frame_number,
    fps,
    raw_count,
    calibrated
):

    canvas = np.full(
        (GRAPH_HEIGHT, WIDTH, 3),
        250,
        dtype=np.uint8
    )

    font = cv2.FONT_HERSHEY_SIMPLEX

    ink = (35, 40, 48)

    def label(
        text,
        position,
        size=.55,
        color=ink,
        thick=1
    ):

        cv2.putText(
            canvas,
            text,
            position,
            font,
            size,
            color,
            thick,
            cv2.LINE_AA
        )

    # Compact header.

    label(
        "Play 03 | Field reconstruction",
        (22, 27),
        .74,
        thick=2
    )

    label(
        f"Frame {frame_number}   "
        f"{(frame_number - 1) / fps:.2f}s   "
        f"Tracks {raw_count}   "
        f"Mapped {len(positions)}",
        (22, 50),
        .55
    )

    # Field boundaries.
    # Both axes use the same pixels per yard.

    tl = plot_point(45, 0)

    br = plot_point(-10, 160 / 3)

    cv2.rectangle(
        canvas,
        tl,
        br,
        (255, 255, 255),
        -1
    )

    # Vertical five-yard grid lines.

    for x in range(-10, 46, 5):

        a = plot_point(x, 0)

        b = plot_point(x, 160 / 3)

        cv2.line(
            canvas,
            a,
            b,
            (215, 220, 225),
            1
        )

        label(
            str(x),
            (a[0] - 10, b[1] + 23)
        )

    # Horizontal five-yard grid lines.

    for y in range(0, 51, 5):

        a = plot_point(45, y)

        b = plot_point(-10, y)

        cv2.line(
            canvas,
            a,
            b,
            (220, 225, 230),
            1
        )

        label(
            str(y),
            (a[0] - 33, a[1] + 5)
        )

    # Draw field outline.

    cv2.rectangle(
        canvas,
        tl,
        br,
        (120, 120, 120),
        2
    )

    # College football hash marks.

    for y in (20, 100 / 3):

        for x in range(0, 46):

            a = plot_point(x, y - .3)

            b = plot_point(x, y + .3)

            cv2.line(
                canvas,
                a,
                b,
                (150, 160, 170),
                1
            )

    # Goal line.

    cv2.line(
        canvas,
        plot_point(0, 0),
        plot_point(0, 160 / 3),
        (70, 100, 180),
        2
    )

    label(
        "Goal line",
        (
            plot_point(0, 0)[0] - 36,
            TOP - 9
        ),
        .5
    )

    label(
        "x: yards from goal line",
        (540, 50),
        .48
    )

    label(
        "y (yd)",
        (8, 65),
        .43
    )

    # Compact footer instead of a large sidebar.

    label(
        "Estimated x/y (yards) | "
        "Gray: team unverified | "
        "Manual initial calibration",
        (22, 921),
        .48
    )

    # Handle unavailable field calibration.

    if not calibrated:

        label(
            "Calibration lost - remapping required",
            (205, 465),
            .75,
            (50, 50, 190),
            2
        )

        return canvas

    # Draw player trajectories and positions.

    for track_id, (x, y) in positions.items():

        if not (-10 <= x <= 45):
            continue

        points = [
            plot_point(*point)
            for point in trails[track_id]
            if -10 <= point[0] <= 45
        ]

        # Draw recent movement trajectory.

        if len(points) > 1:

            cv2.polylines(
                canvas,
                [np.int32(points)],
                False,
                (150, 155, 160),
                2,
                cv2.LINE_AA
            )

        p = plot_point(x, y)

        # Draw current player position.

        cv2.circle(
            canvas,
            p,
            5,
            (65, 75, 85),
            -1,
            cv2.LINE_AA
        )

        # Coordinate label.

        coordinates = f"{x:.1f}, {y:.1f}"

        text_width = cv2.getTextSize(
            coordinates,
            font,
            .35,
            1
        )[0][0]

        text_x = p[0] + 8

        # Prevent labels from extending past
        # the right edge of the visualization.

        if text_x + text_width > WIDTH - 8:

            text_x = (
                p[0] - text_width - 8
            )

        # Player track ID.

        label(
            f"{track_id}",
            (text_x, p[1] - 5),
            .44,
            thick=1
        )

        # Estimated field coordinates.

        label(
            coordinates,
            (text_x, p[1] + 9),
            .35
        )

    return canvas


def main():

    from cached_player_tracker import CachedPlayerTracker

    raw = Path(
        "data/raw/play_03.mp4"
    )

    out = Path(
        "data/processed/play_03_reconstruction_v3.mp4"
    )

    out.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    start = perf_counter()

    cap = cv2.VideoCapture(str(raw))

    writer = None

    frame_number = 0

    print("\n--- Field Reconstruction V3 ---")

    print(f"Input: {raw}")
    print(f"Output: {out}")

    try:

        if not cap.isOpened():

            raise RuntimeError(
                f"Cannot open {raw}"
            )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        if fps <= 0:

            raise RuntimeError(
                "Invalid source FPS"
            )

        # Reuse existing cached player tracks.

        tracker = CachedPlayerTracker(
            raw,
            int(
                cap.get(
                    cv2.CAP_PROP_FRAME_COUNT
                )
            )
        )

        mapper = RecoveringFieldMapper()

        trails = defaultdict(
            lambda: deque(maxlen=45)
        )

        last_seen = {}

        # Compact output resolution.

        writer = cv2.VideoWriter(
            str(out),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (
                WIDTH,
                HEIGHT + GRAPH_HEIGHT
            )
        )

        if not writer.isOpened():

            raise RuntimeError(
                f"Cannot write {out}"
            )

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame_number += 1

            if frame.shape[:2] != (1080, 1920):

                raise ValueError(
                    "Calibration requires the "
                    "original 1920x1080 clip"
                )

            # Retrieve cached tracking results.

            detections = tracker.track(frame)

            boxes = {
                player["track_id"]: player["bbox"]
                for player in detections
            }

            # Estimate and recover field calibration.

            H = mapper.update(
                frame,
                boxes
            )

            positions = {}

            # Project player positions onto the field.

            for track_id, box in boxes.items():

                x1, y1, x2, y2 = map(
                    int,
                    box
                )

                foot = (
                    (x1 + x2) / 2,
                    y2
                )

                point = mapper.project(
                    H,
                    foot
                )

                if (
                    point is not None
                    and -10 <= point[0] <= 45
                ):

                    positions[track_id] = point

                    # Prevent connecting trajectories
                    # across missing detections.

                    if (
                        last_seen.get(track_id)
                        != frame_number - 1
                    ):

                        trails[track_id].clear()

                    trails[track_id].append(point)

                    last_seen[track_id] = (
                        frame_number
                    )

                # Yellow indicates successful mapping.
                # Gray indicates an unmapped detection.

                color = (
                    (0, 215, 255)
                    if track_id in positions
                    else (180, 180, 180)
                )

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    str(track_id),
                    (x1, max(20, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    .7,
                    color,
                    2
                )

                cv2.circle(
                    frame,
                    (
                        round(foot[0]),
                        foot[1]
                    ),
                    4,
                    color,
                    -1
                )

            # Generate compact field visualization.

            graph = draw_field(
                positions,
                trails,
                frame_number,
                fps,
                len(boxes),
                H is not None
            )

            # Resize original footage.

            top = cv2.resize(
                frame,
                (WIDTH, HEIGHT)
            )

            # Combine footage and reconstruction.

            combined = np.vstack(
                (top, graph)
            )

            writer.write(combined)

            if frame_number % 30 == 0:

                print(
                    f"Frame {frame_number} | "
                    f"Mapped {len(positions)} | "
                    f"Unmapped frames {mapper.failures} | "
                    f"Fallbacks {mapper.fallbacks}"
                )

    finally:

        cap.release()

        if writer is not None:

            writer.release()

    if not frame_number:

        raise RuntimeError(
            "No frames processed"
        )

    tracker.finish()

    elapsed = perf_counter() - start

    duration = frame_number / fps

    calibrated_frames = (
        frame_number - mapper.failures
    )

    calibration_rate = (
        calibrated_frames / frame_number * 100
    )

    # Performance report.

    print("\n--- Reconstruction Performance ---")

    print("Resolution: 1920x1080")

    print(
        f"Source FPS: {fps:.2f}"
    )

    print(
        f"Original video duration: {duration:.2f}s"
    )

    print(
        f"Frames: {frame_number}"
    )

    print(
        f"Runtime: {elapsed:.2f}s"
    )

    print(
        f"Processing FPS: "
        f"{frame_number / elapsed:.2f}"
    )

    print(
        f"Average frame time: "
        f"{elapsed / frame_number * 1000:.2f} ms"
    )

    print(
        f"Processing seconds per video second: "
        f"{elapsed / duration:.2f}"
    )

    # Calibration report.

    print("\n--- Calibration Report ---")

    print(
        f"Calibrated frames: {calibrated_frames}"
    )

    print(
        f"Unmapped frames: {mapper.failures}"
    )

    print(
        f"Calibration availability: "
        f"{calibration_rate:.2f}%"
    )

    print(
        f"Keyframe fallbacks: {mapper.fallbacks}"
    )

    print(
        f"Successful recoveries: {mapper.recoveries}"
    )

    print(f"Output: {out}")


if __name__ == "__main__":

    main()