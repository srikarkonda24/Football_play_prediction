
"""
Run possession inference V3 using
existing cached player trajectories.
"""

# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))


import csv
import hashlib

from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2

from src.tracking.cached_player_tracker import CachedPlayerTracker
from src.possession.possession_estimator import infer_possession


# ==================================
# CONFIGURATION
# ==================================

SOURCE = Path("data/raw/play_03.mp4")

SOURCE_HASH = (
    "d6d6a38cbce20a5dce8bdfd7b64765"
    "ec765ac94db1ea5fa3ebc7ad69930d4106"
)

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

OUTPUT = Path(
    "data/processed/play_03_possession_v3.mp4"
)

CSV = Path(
    "benchmarks/play_03_possession_v3.csv"
)

# OpenCV BGR colors.

COLORS = {

    "manual anchor": (0, 220, 0),

    "inferred": (0, 220, 255),

    "transition inferred": (0, 140, 255),

    "inferred occluded": (255, 150, 200),

    "unknown": (200, 200, 200)

}


def main():

    start = perf_counter()

    print("\n--- Possession Estimation V3 ---")

    # Verify that anchors correspond to
    # the original source video.

    source_hash = hashlib.sha256(
        SOURCE.read_bytes()
    ).hexdigest()

    if source_hash != SOURCE_HASH:

        raise RuntimeError(
            "Expected original Play 03 video"
        )

    cap = cv2.VideoCapture(
        str(SOURCE)
    )

    writer = None

    rows = []

    try:

        if not cap.isOpened():

            raise RuntimeError(
                "Cannot open video"
            )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        count = int(
            cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        # ==================================
        # PASS 1: Load cached player trajectories
        # ==================================

        tracker = CachedPlayerTracker(
            SOURCE,
            count
        )

        if not tracker.cache_hit:

            raise RuntimeError(
                "Matching tracking cache required."
            )

        tracks = [

            {

                int(p["track_id"]): p["bbox"]

                for p in frame

            }

            for frame in tracker.frames

        ]

        if len(tracks) != count:

            raise RuntimeError(
                "Cache length differs from video"
            )

        print(
            f"Loaded {len(tracks)} cached frames"
        )

        # ==================================
        # PASS 2: Run possession inference
        # ==================================

        states, transfers = infer_possession(
            tracks,
            fps,
            ANCHORS
        )

        print(
            "\n--- Candidate Transitions ---"
        )

        for transfer in transfers:

            print(
                "Candidate transfer:",
                transfer
            )

        OUTPUT.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        CSV.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        writer = cv2.VideoWriter(

            str(OUTPUT),

            cv2.VideoWriter_fourcc(*"mp4v"),

            fps,

            (960, 540)

        )

        if not writer.isOpened():

            raise RuntimeError(
                "Cannot open video writer"
            )

        # ==================================
        # PASS 3: Render possession visualization
        # ==================================

        for n in range(1, count + 1):

            ok, frame = cap.read()

            if not ok:

                raise RuntimeError(
                    f"Video ended at frame {n}"
                )

            identity, state = states.get(
                n,
                (None, "unknown")
            )

            color = COLORS[state]

            bbox = tracks[n - 1].get(
                identity
            )

            proxy_x = ""
            proxy_y = ""

            # Only draw a player position when
            # a real tracking observation exists.

            if bbox is not None:

                x1, y1, x2, y2 = map(
                    int,
                    bbox
                )

                proxy_x = round(
                    (x1 + x2) / 2
                )

                proxy_y = round(
                    y1 + 0.4 * (y2 - y1)
                )

                cv2.rectangle(

                    frame,

                    (x1, y1),

                    (x2, y2),

                    color,

                    4

                )

                cv2.circle(

                    frame,

                    (proxy_x, proxy_y),

                    12,

                    color,

                    2

                )

            out = cv2.resize(
                frame,
                (960, 540)
            )

            # ==================================
            # STATUS PANEL
            # ==================================

            cv2.rectangle(

                out,

                (15, 15),

                (945, 110),

                (30, 30, 30),

                -1

            )

            if identity is not None:

                status = (
                    f"Carrier hypothesis: ID {identity}"
                )

            else:

                status = "Carrier: Unknown"

            if state == "manual anchor":

                status = (
                    f"Manually observed carrier: ID {identity}"
                )

            if (
                bbox is None
                and identity is not None
            ):

                status += " (location unavailable)"

            lines = [

                f"Frame {n} | Time {(n - 1) / fps:.2f}s",

                status,

                f"State: {state}"

            ]

            for i, line in enumerate(lines):

                cv2.putText(

                    out,

                    line,

                    (30, 40 + 27 * i),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.65,

                    color if i else (255, 255, 255),

                    2,

                    cv2.LINE_AA

                )

            writer.write(out)

            # ==================================
            # RECORD FRAME RESULTS
            # ==================================

            rows.append({

                "frame": n,

                "time_s": (n - 1) / fps,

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

    with CSV.open(

        "w",

        newline="",

        encoding="utf-8"

    ) as file:

        w = csv.DictWriter(

            file,

            fieldnames=rows[0].keys()

        )

        w.writeheader()

        w.writerows(rows)

    # ==================================
    # BENCHMARK RESULTS
    # ==================================

    counts = Counter(

        row["state"]

        for row in rows

    )

    hits = sum(

        states.get(
            n,
            (None, "")
        )[0] == identity

        for n, identity in CHECKS.items()

    )

    print("\n--- Possession V3 Results ---")

    for state, total in sorted(counts.items()):

        print(
            f"{state}: {total}"
        )

    print(

        f"Carrier hypothesis coverage: "
        f"{len(states) / count:.2%}"

    )

    print(

        f"Held-out sanity checks: "
        f"{hits}/{len(CHECKS)} "
        "(not transition accuracy)"

    )

    print(

        f"Runtime: "
        f"{perf_counter() - start:.2f}s"

    )

    print(
        f"Video: {OUTPUT}"
    )

    print(
        f"CSV: {CSV}"
    )


if __name__ == "__main__":

    main()
