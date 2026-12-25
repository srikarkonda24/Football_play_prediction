# Purpose: Reconstruct missing football possession
# using past and future possession observations
# and cached player trajectories.

import csv
import hashlib

from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2

from cached_player_tracker import CachedPlayerTracker


SOURCE = Path("data/raw/play_03.mp4")

SOURCE_HASH = (
    "d6d6a38cbce20a5dce8bdfd7b64765"
    "ec765ac94db1ea5fa3ebc7ad69930d4106"
)


# Manually inspected possession observations.
# Format: frame number -> player track ID.
# Track IDs are not jersey numbers.

ANCHORS = {
    78: 11,
    92: 11,
    195: 6,
    202: 6
}


# Separate manually inspected evaluation frames.
# These are not provided to the inference algorithm.

CHECKS = {
    88: 11,
    198: 6
}


# Maximum duration of a possession gap
# that we are willing to reconstruct.

MAX_GAP_SECONDS = 0.5


def infer_possession(
    tracks,
    fps,
    anchors
):

    states = {}

    # Initialize known possession observations.

    for frame, identity in anchors.items():

        if identity not in tracks[frame - 1]:

            raise RuntimeError(
                f"Anchor ID {identity} missing "
                f"at frame {frame}"
            )

        states[frame] = (
            identity,
            "manual anchor"
        )

    ordered = sorted(
        anchors.items()
    )

    # Examine each pair of consecutive
    # known possession observations.

    for (
        (first, player_a),
        (last, player_b)
    ) in zip(ordered, ordered[1:]):

        # Do not assume uninterrupted possession
        # when the observed ball carrier changes.

        if player_a != player_b:
            continue

        # Do not reconstruct excessively long gaps.

        gap_seconds = (
            (last - first) / fps
        )

        if gap_seconds > MAX_GAP_SECONDS:
            continue

        # Ensure the player was continuously
        # tracked throughout the interval.

        continuous_tracking = all(

            player_a in tracks[n - 1]

            for n in range(
                first,
                last + 1
            )

        )

        if not continuous_tracking:
            continue

        # Infer that possession most likely
        # remained with the same player.

        for n in range(
            first + 1,
            last
        ):

            states[n] = (
                player_a,
                "inferred"
            )

    return states


def main():

    start = perf_counter()

    # Verify original source video.

    source_hash = hashlib.sha256(
        SOURCE.read_bytes()
    ).hexdigest()

    if source_hash != SOURCE_HASH:

        raise ValueError(
            "This test requires the "
            "original Play 03 clip"
        )

    cap = cv2.VideoCapture(
        str(SOURCE)
    )

    writer = None

    output = Path(
        "data/processed/play_03_possession_test.mp4"
    )

    csv_path = Path(
        "benchmarks/play_03_possession_gap.csv"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n--- Possession Estimation V1 ---")

    try:

        if not cap.isOpened():

            raise RuntimeError(
                "Cannot open source video"
            )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        frame_count = int(

            cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )

        )

        if (
            fps <= 0
            or frame_count < max(ANCHORS)
        ):

            raise RuntimeError(
                "Invalid clip metadata"
            )

        # Load existing player tracking cache.

        tracker = CachedPlayerTracker(
            SOURCE,
            frame_count
        )

        if not tracker.cache_hit:

            raise RuntimeError(
                "No matching track cache. "
                "Run reconstruct_play.py completely first."
            )

        # ==================================
        # PASS 1: Retrieve player observations
        # ==================================

        tracks = [

            {
                int(player["track_id"]):
                player["bbox"]

                for player in detections
            }

            for detections in tracker.frames

        ]

        print(
            f"Loaded {len(tracks)} cached frames"
        )

        # ==================================
        # PASS 2: Infer missing possession
        # ==================================

        states = infer_possession(
            tracks,
            fps,
            ANCHORS
        )

        print(
            "Possession inference complete."
        )

        writer = cv2.VideoWriter(
            str(output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (960, 540)
        )

        if not writer.isOpened():

            raise RuntimeError(
                "Cannot write output video"
            )

        rows = []

        # ==================================
        # PASS 3: Visualize inferred possession
        # ==================================

        for frame_number in range(
            1,
            frame_count + 1
        ):

            success, frame = cap.read()

            if not success:

                raise RuntimeError(
                    f"Unexpected end of video "
                    f"at frame {frame_number}"
                )

            identity, state = states.get(

                frame_number,

                (None, "unknown")

            )

            proxy_x = ""
            proxy_y = ""

            if identity is not None:

                x1, y1, x2, y2 = map(

                    int,

                    tracks[
                        frame_number - 1
                    ][identity]

                )

                # Approximate player torso position.
                # This is NOT an exact ball location.

                proxy_x = round(
                    (x1 + x2) / 2
                )

                proxy_y = round(
                    y1 + 0.4 * (y2 - y1)
                )

                # Green: manually identified possession.
                # Yellow: inferred possession.

                color = (

                    (0, 220, 0)

                    if state == "manual anchor"

                    else (0, 220, 255)

                )

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    3
                )

                cv2.circle(
                    frame,
                    (proxy_x, proxy_y),
                    12,
                    color,
                    2
                )

            # Display possession status.

            if identity is not None:

                caption = (

                    f"Frame {frame_number} | "

                    f"ID {identity} | "

                    f"{state} (player proxy)"

                )

            else:

                caption = (

                    f"Frame {frame_number} | "

                    "Possession unknown"

                )

            cv2.rectangle(
                frame,
                (95, 75),
                (1250, 135),
                (30, 30, 30),
                -1
            )

            cv2.putText(
                frame,
                caption,
                (110, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            resized = cv2.resize(
                frame,
                (960, 540)
            )

            writer.write(resized)

            # Record possession estimation results.

            rows.append({

                "frame": frame_number,

                "time_s": (
                    (frame_number - 1) / fps
                ),

                "track_id": (

                    identity

                    if identity is not None

                    else ""

                ),

                "state": state,

                "proxy_x_px": proxy_x,

                "proxy_y_px": proxy_y

            })

    finally:

        cap.release()

        if writer is not None:

            writer.release()

    # Export per-frame possession results.

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        csv_writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        csv_writer.writeheader()

        csv_writer.writerows(rows)

    # Calculate benchmark metrics.

    counts = Counter(

        row["state"]

        for row in rows

    )

    # Evaluate separately inspected frames.

    hits = sum(

        states.get(
            frame,
            (None, "")
        )[0] == identity

        for frame, identity in CHECKS.items()

    )

    runtime = perf_counter() - start

    print("\n--- Possession Gap Reconstruction ---")

    print(
        f"Original duration: "
        f"{frame_count / fps:.2f}s"
    )

    print(
        f"Frames: {frame_count}"
    )

    print(
        f"Manual anchors: "
        f"{counts['manual anchor']}"
    )

    print(
        f"Inferred frames: "
        f"{counts['inferred']}"
    )

    print(
        f"Unknown frames: "
        f"{counts['unknown']}"
    )

    print(
        f"Held-out manual sanity checks: "
        f"{hits}/{len(CHECKS)}"
    )

    print(
        f"Runtime: {runtime:.2f}s"
    )

    print(
        f"Video: {output}"
    )

    print(
        f"CSV: {csv_path}"
    )


if __name__ == "__main__":

    main()