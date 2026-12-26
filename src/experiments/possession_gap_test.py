
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))


# Purpose: Reconstruct missing football possession
# using past and future possession observations,
# persistent possession hypotheses,
# and cached player trajectories.

import csv
import hashlib

from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2

from src.tracking.cached_player_tracker import CachedPlayerTracker


SOURCE = Path("data/raw/play_03.mp4")

SOURCE_HASH = (
    "d6d6a38cbce20a5dce8bdfd7b64765"
    "ec765ac94db1ea5fa3ebc7ad69930d4106"
)


# ==================================
# CONFIGURATION
# ==================================

# Manually inspected possession observations.
# Frame number -> player track ID.
# Track IDs are not jersey numbers.

ANCHORS = {
    78: 11,
    92: 11,
    195: 6,
    202: 6
}


# Separate evaluation observations.
# These are NOT provided to the inference algorithm.

CHECKS = {
    88: 11,
    198: 6
}


# Maximum duration of interpolation
# between two matching observations.

MAX_GAP_SECONDS = 0.5


# Maximum duration that possession can persist
# after the final confirmed observation.

MAX_PERSISTENCE_SECONDS = 2.0


# Visualization colors (OpenCV BGR).

COLORS = {
    "manual anchor": (0, 220, 0),
    "inferred": (0, 220, 255),
    "persistent hypothesis": (0, 140, 255)
}


# ==================================
# POSSESSION INFERENCE ENGINE
# ==================================

def infer_possession(
    tracks,
    fps,
    anchors
):

    states = {}

    if not anchors:
        return states

    if fps <= 0:
        raise ValueError("Invalid FPS")

    # ----------------------------------
    # STEP 1: Initialize known possession
    # ----------------------------------

    for frame, identity in anchors.items():

        if not 1 <= frame <= len(tracks):

            raise RuntimeError(
                f"Anchor frame {frame} is out of range"
            )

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

    # ----------------------------------
    # STEP 2: Reconstruct possession gaps
    # ----------------------------------

    for (
        (first, player_a),
        (last, player_b)
    ) in zip(ordered, ordered[1:]):

        # A possession transition occurred
        # somewhere between these observations.
        # Do not invent the transition frame.

        if player_a != player_b:
            continue

        gap_seconds = (
            (last - first) / fps
        )

        if gap_seconds > MAX_GAP_SECONDS:
            continue

        # Verify continuous player tracking.

        continuous_tracking = all(

            player_a in tracks[n - 1]

            for n in range(
                first,
                last + 1
            )

        )

        if not continuous_tracking:
            continue

        # Reconstruct missing possession
        # between matching observations.

        for n in range(
            first + 1,
            last
        ):

            states[n] = (
                player_a,
                "inferred"
            )

    # ----------------------------------
    # STEP 3: Forward possession persistence
    # ----------------------------------

    last_frame, carrier_id = ordered[-1]

    max_persistence_frames = int(
        fps * MAX_PERSISTENCE_SECONDS
    )

    end_frame = min(

        len(tracks),

        last_frame + max_persistence_frames

    )

    print(
        f"\nStarting possession persistence:"
    )

    print(
        f"Last confirmed frame: {last_frame}"
    )

    print(
        f"Last confirmed carrier: ID {carrier_id}"
    )

    print(
        f"Maximum persistence frame: {end_frame}"
    )

    persistent_frames = 0

    for n in range(
        last_frame + 1,
        end_frame + 1
    ):

        # The football does not need to be visible.
        # We only require the existing carrier
        # to remain continuously tracked.

        if carrier_id not in tracks[n - 1]:

            print(
                f"Carrier tracking lost at frame {n}"
            )

            break

        states[n] = (
            carrier_id,
            "persistent hypothesis"
        )

        persistent_frames += 1

    print(
        f"Persistent frames generated: "
        f"{persistent_frames}"
    )

    return states


# ==================================
# MAIN PIPELINE
# ==================================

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

    # Separate V2 outputs preserve
    # the original V1 benchmark.

    output = Path(
        "data/processed/play_03_possession_v2.mp4"
    )

    csv_path = Path(
        "benchmarks/play_03_possession_v2.csv"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        "\n--- Possession Estimation V2 ---"
    )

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

        if len(tracks) != frame_count:

            raise RuntimeError(
                "Tracking cache frame count mismatch"
            )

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
            "\nPossession inference complete."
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
        # PASS 3: Visualize possession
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

                color = COLORS[state]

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

                cv2.putText(
                    frame,
                    f"ID {identity}",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                    cv2.LINE_AA
                )

            # Resize before drawing the status panel.

            resized = cv2.resize(
                frame,
                (960, 540)
            )

            # ==================================
            # POSSESSION STATUS PANEL
            # ==================================

            cv2.rectangle(
                resized,
                (15, 15),
                (945, 110),
                (30, 30, 30),
                -1
            )

            timestamp = (
                (frame_number - 1) / fps
            )

            cv2.putText(
                resized,
                f"Frame {frame_number} | "
                f"Time {timestamp:.2f}s",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            if identity is not None:

                caption = (
                    f"Ball carrier: ID {identity}"
                )

                status_color = COLORS[state]

            else:

                caption = (
                    "Ball carrier: Unknown"
                )

                status_color = (
                    200, 200, 200
                )

            cv2.putText(
                resized,
                caption,
                (30, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                status_color,
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                resized,
                f"State: {state}",
                (30, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                status_color,
                2,
                cv2.LINE_AA
            )

            writer.write(resized)

            # ==================================
            # RECORD FRAME RESULTS
            # ==================================

            rows.append({

                "frame": frame_number,

                "time_s": timestamp,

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

    # ==================================
    # EXPORT CSV
    # ==================================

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

    # ==================================
    # BENCHMARK METRICS
    # ==================================

    counts = Counter(

        row["state"]

        for row in rows

    )

    known_frames = (

        counts["manual anchor"]

        + counts["inferred"]

        + counts["persistent hypothesis"]

    )

    possession_coverage = (
        known_frames / frame_count
    ) * 100

    # Evaluate held-out observations.

    hits = sum(

        states.get(
            frame,
            (None, "")
        )[0] == identity

        for frame, identity in CHECKS.items()

    )

    # Evaluate persistence separately when
    # held-out observations are available.

    persistence_checks = {

        frame: identity

        for frame, identity in CHECKS.items()

        if frame > max(ANCHORS)

    }

    persistence_hits = sum(

        states.get(
            frame,
            (None, "")
        )[0] == identity

        for frame, identity
        in persistence_checks.items()

    )

    runtime = perf_counter() - start

    print(
        "\n--- Possession Estimation V2 Results ---"
    )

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
        f"Interpolated frames: "
        f"{counts['inferred']}"
    )

    print(
        f"Persistent frames: "
        f"{counts['persistent hypothesis']}"
    )

    print(
        f"Unknown frames: "
        f"{counts['unknown']}"
    )

    print(
        f"Possession coverage: "
        f"{possession_coverage:.2f}%"
    )

    print(
        f"Held-out manual sanity checks: "
        f"{hits}/{len(CHECKS)}"
    )

    if persistence_checks:

        print(
            f"Persistence sanity checks: "
            f"{persistence_hits}/"
            f"{len(persistence_checks)}"
        )

    else:

        print(
            "Persistence accuracy: Not evaluated "
            "(no held-out checks after final anchor)"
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
