
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))


# Purpose: End-to-end football play reconstruction.
#
# Includes:
# - Cached player tracking
# - Camera motion compensation
# - Field coordinate mapping
# - Team classification
# - Temporal possession inference
# - Full player trajectory visualization
# - Automated performance benchmarking

import csv
import hashlib
import json

from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.tracking.cached_player_tracker import CachedPlayerTracker
from src.calibration.recovering_field_mapper import RecoveringFieldMapper
from src.classification.team_classifier import TeamClassifier
from src.possession.possession_estimator import infer_possession


# ==================================
# CONFIGURATION
# ==================================

SOURCE = Path("data/raw/play_03.mp4")

SOURCE_HASH = (
    "d6d6a38cbce20a5dce8bdfd7b64765"
    "ec765ac94db1ea5fa3ebc7ad69930d4106"
)

OUTPUT = Path(
    "data/processed/play_03_reconstruction_mvp.mp4"
)

# Existing manual possession anchors.

ANCHORS = {
    78: 11,
    92: 11,
    195: 6,
    202: 6
}

CHECKS = {
    88: 11,
    198: 6
}

# Video dimensions.

WIDTH = 960
HEIGHT = 540
GRAPH_HEIGHT = 846

# Equal scale on both field axes.

SCALE = 13
LEFT = 122
TOP = 76

FIELD_WIDTH = 160 / 3

# OpenCV BGR colors.
# Team clusters are not yet verified
# offensive or defensive identities.

COLORS = {
    0: (55, 65, 210),
    1: (205, 100, 25),
    -1: (120, 120, 120)
}

ORANGE = (0, 140, 240)


# ==================================
# FIELD COORDINATE UTILITIES
# ==================================

def plot(x, y):

    return (

        round(
            LEFT + (45 - x) * SCALE
        ),

        round(
            TOP + y * SCALE
        )

    )


def valid_point(point):

    return (

        point is not None

        and np.isfinite(point).all()

        and -10 <= point[0] <= 45

        and 0 <= point[1] <= FIELD_WIDTH

    )


def write_csv(path, rows):

    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()

        writer.writerows(rows)


# ==================================
# FIELD VISUALIZATION
# ==================================

def draw_field(

    history,

    positions,

    teams,

    carrier,

    state,

    n,

    fps,

    count,

    calibrated

):

    canvas = np.full(

        (GRAPH_HEIGHT, WIDTH, 3),

        250,

        dtype=np.uint8

    )

    def label(

        text,

        position,

        size=0.5,

        color=(35, 40, 48),

        thick=1

    ):

        cv2.putText(

            canvas,

            text,

            position,

            cv2.FONT_HERSHEY_SIMPLEX,

            size,

            color,

            thick,

            cv2.LINE_AA

        )

    # ==================================
    # ANALYTICAL HEADER
    # ==================================

    label(

        "PLAY 03 | MEASURED TRAJECTORIES",

        (22, 27),

        0.75,

        thick=2

    )

    mapping = (

        "Calibration available"

        if calibrated

        else "Calibration lost: past points only"

    )

    label(

        f"Frame {n} | "
        f"{(n - 1) / fps:.2f}s | "
        f"Detected tracks {count} | "
        f"Mapped {len(positions)}",

        (22, 50)

    )

    label(

        mapping,

        (600, 27),

        0.48,

        (60, 110, 60)

        if calibrated

        else (40, 40, 190)

    )

    label(
        "y (yd)",
        (65, 68),
        0.44
    )

    # ==================================
    # FIELD GRID
    # ==================================

    tl = plot(45, 0)

    br = plot(-10, FIELD_WIDTH)

    cv2.rectangle(

        canvas,

        tl,

        br,

        (255, 255, 255),

        -1

    )

    # Vertical grid lines every five yards.

    for x in range(-10, 46, 5):

        a = plot(x, 0)

        b = plot(x, FIELD_WIDTH)

        cv2.line(

            canvas,

            a,

            b,

            (220, 223, 226),

            1

        )

        label(

            str(x),

            (b[0] - 8, b[1] + 19),

            0.44

        )

    # Horizontal grid lines every five yards.

    for y in range(0, 51, 5):

        a = plot(45, y)

        b = plot(-10, y)

        cv2.line(

            canvas,

            a,

            b,

            (220, 223, 226),

            1

        )

        label(

            str(y),

            (a[0] - 30, a[1] + 4),

            0.44

        )

    # Field outline.

    cv2.rectangle(

        canvas,

        tl,

        br,

        (110, 110, 110),

        2

    )

    # Goal line.

    cv2.line(

        canvas,

        plot(0, 0),

        plot(0, FIELD_WIDTH),

        (70, 100, 180),

        2

    )

    label(

        "Goal line",

        (plot(0, 0)[0] - 35, TOP - 8),

        0.44

    )

    # ==================================
    # DRAW COMPLETE TRAJECTORY HISTORIES
    # ==================================

    # Preserve real observations.
    # Do not smooth or fabricate trajectories.
    # Only connect consecutive observations.

    for identity, observations in history.items():

        color = COLORS.get(

            teams.get(identity, -1),

            COLORS[-1]

        )

        # Fade trajectories for players who
        # are not currently mapped.

        if identity not in positions:

            color = tuple(

                round(0.45 * c + 0.55 * 245)

                for c in color

            )

        previous = None

        for frame_number, x, y in observations:

            p = plot(x, y)

            # Never connect across a missing frame.

            if (

                previous is not None

                and frame_number == previous[0] + 1

            ):

                cv2.line(

                    canvas,

                    previous[1],

                    p,

                    color,

                    1,

                    cv2.LINE_AA

                )

            # Draw the actual measured point.

            cv2.circle(

                canvas,

                p,

                1,

                color,

                -1

            )

            previous = (

                frame_number,

                p

            )

    # ==================================
    # DRAW CURRENT PLAYER POSITIONS
    # ==================================

    for identity, point in positions.items():

        p = plot(*point)

        color = COLORS.get(

            teams.get(identity, -1),

            COLORS[-1]

        )

        cv2.circle(

            canvas,

            p,

            5,

            color,

            -1,

            cv2.LINE_AA

        )

        # Highlight estimated ball carrier.

        if identity == carrier:

            cv2.circle(

                canvas,

                p,

                10,

                ORANGE,

                2,

                cv2.LINE_AA

            )

        # Persistent player track ID.

        label(

            str(identity),

            (p[0] + 6, p[1] - 6),

            0.39,

            (30, 30, 30)

        )

    # ==================================
    # STATUS AND LEGEND
    # ==================================

    if carrier is None:

        carrier_text = "unknown"

    else:

        carrier_text = (
            f"ID {carrier} ({state})"
        )

    if (

        carrier is not None

        and carrier not in positions

    ):

        carrier_text += (
            " - no mapped location"
        )

    label(

        "Carrier (offline): " + carrier_text,

        (22, 805),

        0.48,

        ORANGE

    )

    label(

        "Red/blue: unverified uniform clusters | "
        "Gray: unknown | Pale: not currently mapped",

        (22, 823),

        0.43

    )

    label(

        "Estimated x/y (yards); "
        "manual initial calibration; "
        "gaps left disconnected",

        (22, 840),

        0.43

    )

    return canvas


# ==================================
# MAIN RECONSTRUCTION PIPELINE
# ==================================

def main():

    start = perf_counter()

    print(
        "\n--- Football Reconstruction MVP ---"
    )

    # Verify original video calibration.

    source_hash = hashlib.sha256(
        SOURCE.read_bytes()
    ).hexdigest()

    if source_hash != SOURCE_HASH:

        raise RuntimeError(

            "This calibration and anchor set "
            "require the original Play 03"

        )

    # Create a new benchmark folder per run.

    run = (

        Path("benchmarks/reconstruction_mvp")

        / datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

    )

    run.mkdir(
        parents=True
    )

    OUTPUT.parent.mkdir(

        parents=True,

        exist_ok=True

    )

    cap = cv2.VideoCapture(
        str(SOURCE)
    )

    writer = None

    history = defaultdict(list)

    teams = {}

    point_rows = []

    frame_rows = []

    stage = Counter()

    unique_ids = set()

    gaps = 0

    n = 0

    try:

        if not cap.isOpened():

            raise RuntimeError(
                "Cannot open source"
            )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        count = int(

            cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )

        )

        if (

            not np.isfinite(fps)

            or fps <= 0

            or count <= 0

        ):

            raise RuntimeError(
                "Invalid video metadata"
            )

        # ==================================
        # LOAD EXISTING PLAYER TRACKING CACHE
        # ==================================

        tracker = CachedPlayerTracker(

            SOURCE,

            count

        )

        if not tracker.cache_hit:

            raise RuntimeError(

                "Matching player tracking cache required. "
                "Regenerate it using the previous "
                "field reconstruction pipeline."

            )

        cached = [

            {

                int(p["track_id"]): p["bbox"]

                for p in detections

            }

            for detections in tracker.frames

        ]

        # ==================================
        # INFER FOOTBALL POSSESSION
        # ==================================

        states, transfers = infer_possession(

            cached,

            fps,

            ANCHORS

        )

        mapper = RecoveringFieldMapper()

        classifier = TeamClassifier()

        writer = cv2.VideoWriter(

            str(OUTPUT),

            cv2.VideoWriter_fourcc(*"mp4v"),

            fps,

            (

                WIDTH,

                HEIGHT + GRAPH_HEIGHT

            )

        )

        if not writer.isOpened():

            raise RuntimeError(
                "Cannot open output video"
            )

        # ==================================
        # PROCESS EVERY VIDEO FRAME
        # ==================================

        for n in range(1, count + 1):

            frame_start = perf_counter()

            # ------------------------------
            # Read footage and cached tracks
            # ------------------------------

            t = perf_counter()

            ok, frame = cap.read()

            if (

                not ok

                or frame.shape[:2] != (1080, 1920)

            ):

                raise RuntimeError(
                    f"Invalid source frame {n}"
                )

            detections = tracker.track(
                frame
            )

            boxes = {

                int(p["track_id"]): p["bbox"]

                for p in detections

            }

            unique_ids.update(
                boxes
            )

            stage["read_and_cache"] += (
                perf_counter() - t
            )

            # ------------------------------
            # Estimate field coordinates
            # ------------------------------

            t = perf_counter()

            H = mapper.update(

                frame,

                boxes

            )

            positions = {}

            feet = {}

            for identity, bbox in boxes.items():

                x1, y1, x2, y2 = bbox

                foot = (

                    (x1 + x2) / 2,

                    y2

                )

                feet[identity] = foot

                point = (

                    mapper.project(H, foot)

                    if H is not None

                    else None

                )

                if valid_point(point):

                    x, y = map(
                        float,
                        point
                    )

                    positions[identity] = (
                        x,
                        y
                    )

                    # Count interruptions without
                    # deleting earlier observations.

                    if (

                        history[identity]

                        and history[identity][-1][0] != n - 1

                    ):

                        gaps += 1

                    history[identity].append(

                        (n, x, y)

                    )

            stage["field_mapping"] += (
                perf_counter() - t
            )

            # ------------------------------
            # Classify uniform colors
            # ------------------------------

            t = perf_counter()

            visible = {

                identity: (
                    boxes[identity],
                    ()
                )

                for identity in positions

            }

            current_teams = classifier.classify(

                frame,

                visible

            )

            teams.update(
                current_teams
            )

            stage["team_classification"] += (
                perf_counter() - t
            )

            # ------------------------------
            # Retrieve possession state
            # ------------------------------

            carrier, state = states.get(

                n,

                (None, "unknown")

            )

            # ------------------------------
            # Export individual observations
            # ------------------------------

            for identity, foot in feet.items():

                x, y = positions.get(

                    identity,

                    ("", "")

                )

                point_rows.append({

                    "frame": n,

                    "time_s": (n - 1) / fps,

                    "track_id": identity,

                    "foot_x_px": foot[0],

                    "foot_y_px": foot[1],

                    "x_est_yd": x,

                    "y_est_yd": y,

                    "mapped": identity in positions,

                    "uniform_cluster":

                        current_teams.get(identity, -1),

                    "is_carrier_hypothesis":

                        identity == carrier,

                    "possession_state": state

                })

            # ------------------------------
            # Render synchronized visualization
            # ------------------------------

            t = perf_counter()

            graph = draw_field(

                history,

                positions,

                teams,

                carrier,

                state,

                n,

                fps,

                len(boxes),

                H is not None

            )

            # Original footage remains unmodified
            # except for display resizing.

            
            # Resize original footage.

            top = cv2.resize(
                frame,
                (WIDTH, HEIGHT)
            )

            scale_x = WIDTH / frame.shape[1]
            scale_y = HEIGHT / frame.shape[0]

            # Draw the actual tracked bounding boxes.

            for identity, bbox in boxes.items():

                x1, y1, x2, y2 = bbox

                x1 = round(x1 * scale_x)
                y1 = round(y1 * scale_y)
                x2 = round(x2 * scale_x)
                y2 = round(y2 * scale_y)

                color = COLORS.get(

                    current_teams.get(identity, -1),

                    COLORS[-1]

                )

                # Gray indicates unavailable field mapping.

                if identity not in positions:

                    color = (150, 150, 150)

                # Highlight the estimated ball carrier.

                if identity == carrier:

                    color = ORANGE

                cv2.rectangle(

                    top,

                    (x1, y1),

                    (x2, y2),

                    color,

                    2

                )

                cv2.putText(

                    top,

                    str(identity),

                    (x1, max(15, y1 - 5)),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.5,

                    color,

                    2,

                    cv2.LINE_AA

                )

                # Draw the estimated ground contact point
                # used for field coordinate mapping.

                foot_x = round((x1 + x2) / 2)
                foot_y = y2

                cv2.circle(

                    top,

                    (foot_x, foot_y),

                    3,

                    color,

                    -1

                )


            combined = np.vstack(

                (top, graph)

            )

            writer.write(
                combined
            )

            stage["render_and_write"] += (
                perf_counter() - t
            )

            # ------------------------------
            # Record frame-level measurements
            # ------------------------------

            frame_rows.append({

                "frame": n,

                "time_s": (n - 1) / fps,

                "detected_tracks": len(boxes),

                "mapped_tracks": len(positions),

                "calibration_available":

                    H is not None,

                "mapping_inliers":

                    mapper.inliers,

                "assigned_uniform_clusters":

                    sum(

                        v in (0, 1)

                        for v in current_teams.values()

                    ),

                "carrier_id":

                    carrier

                    if carrier is not None

                    else "",

                "carrier_mapped":

                    carrier in positions,

                "possession_state": state,

                "processing_ms":

                    round(

                        (perf_counter() - frame_start)
                        * 1000,

                        3

                    )

            })

            if n % 30 == 0:

                print(

                    f"Frame {n}/{count} | "

                    f"Mapped {len(positions)}/{len(boxes)}"

                )

        tracker.finish()

    finally:

        cap.release()

        if writer is not None:

            writer.release()

    # ==================================
    # CALCULATE BENCHMARK METRICS
    # ==================================

    elapsed = perf_counter() - start

    calibrated = sum(

        row["calibration_available"]

        for row in frame_rows

    )

    observed = sum(

        row["detected_tracks"]

        for row in frame_rows

    )

    mapped = sum(

        row["mapped_tracks"]

        for row in frame_rows

    )

    assigned = sum(

        row["assigned_uniform_clusters"]

        for row in frame_rows

    )

    carrier_mapped = sum(

        row["carrier_mapped"]

        for row in frame_rows

    )

    hits = sum(

        states.get(f, (None, ""))[0] == identity

        for f, identity in CHECKS.items()

    )

    # ==================================
    # BUILD BENCHMARK SUMMARY
    # ==================================

    summary = {

        "experiment": "reconstruction_mvp_v1",

        "source_sha256": source_hash,

        "cache_signature": tracker.signature,

        "source_frames": n,

        "source_fps": fps,

        "source_duration_s": n / fps,

        "runtime_s": round(elapsed, 3),

        "processing_fps":

            round(n / elapsed, 3),

        "mean_frame_ms":

            round(

                sum(
                    r["processing_ms"]
                    for r in frame_rows
                ) / n,

                3

            ),

        "cache_hit": tracker.cache_hit,

        "unique_track_ids": len(unique_ids),

        "track_observations": observed,

        "mapped_observations": mapped,

        "mapping_coverage_percent":

            round(100 * mapped / observed, 2)

            if observed

            else None,

        "calibrated_frames": calibrated,

        "calibration_availability_percent":

            round(100 * calibrated / n, 2),

        "keyframe_fallbacks":

            mapper.fallbacks,

        "calibration_recoveries":

            mapper.recoveries,

        "trajectory_gap_restarts": gaps,

        "uniform_cluster_observations":

            assigned,

        "uniform_cluster_coverage_percent":

            round(100 * assigned / mapped, 2)

            if mapped

            else None,

        "carrier_hypothesis_frames":

            len(states),

        "carrier_hypothesis_coverage_percent":

            round(100 * len(states) / n, 2),

        "carrier_mapped_frames":

            carrier_mapped,

        "possession_states":

            dict(

                Counter(

                    r["possession_state"]

                    for r in frame_rows

                )

            ),

        "candidate_transfers":

            transfers,

        "held_out_anchor_checks":

            [hits, len(CHECKS)],

        "stage_seconds":

            {

                key: round(value, 3)

                for key, value in stage.items()

            },

        "validation":

            "Coverage, not accuracy; "
            "field positions estimated; "
            "uniform clusters unverified; "
            "possession conditioned on manual "
            "past/future anchors."

    }

    # ==================================
    # EXPORT BENCHMARK FILES
    # ==================================

    write_csv(

        run / "trajectories.csv",

        point_rows

    )

    write_csv(

        run / "frames.csv",

        frame_rows

    )

    (run / "summary.json").write_text(

        json.dumps(summary, indent=2),

        encoding="utf-8"

    )

    # ==================================
    # PRINT BENCHMARK RESULTS
    # ==================================

    print(
        "\n--- Reconstruction MVP Benchmark ---"
    )

    print(

        json.dumps(

            summary,

            indent=2

        )

    )

    print(
        f"\nVideo: {OUTPUT}"
    )

    print(
        f"Benchmarks: {run}"
    )


if __name__ == "__main__":

    main()
