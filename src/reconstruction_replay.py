"""
Clean replay of an existing reconstruction benchmark.

No new model inference.

Uses summary.json, frames.csv, trajectories.csv,
and the matching player tracking cache.

Never fills tracking gaps or treats unknown possession
as confirmed possession.
"""

import argparse
import csv
import hashlib
import json
import math
import time

from collections import defaultdict
from pathlib import Path

import numpy as np


# Visualization dimensions.
WIDTH = 960
VIDEO_H = 540
GRAPH_H = 650


# OpenCV BGR color format.
GOLD = (0, 159, 229)

TEAM = {
    0: (75, 74, 190),
    1: (165, 94, 40),
    -1: (120, 125, 132)
}

INK = (42, 48, 58)


def truth(value):

    return str(value).strip().lower() in (
        "true",
        "1"
    )


def csv_rows(path):

    with path.open(
        newline="",
        encoding="utf-8-sig"
    ) as f:

        return list(
            csv.DictReader(f)
        )


def load_run(run):

    summary = json.loads(
        (run / "summary.json").read_text()
    )

    frames = {
        int(r["frame"]): r
        for r in csv_rows(
            run / "frames.csv"
        )
    }

    observations = defaultdict(dict)

    for r in csv_rows(
        run / "trajectories.csv"
    ):

        if not truth(r["mapped"]):
            continue

        x = float(r["x_est_yd"])
        y = float(r["y_est_yd"])

        if (
            not math.isfinite(x)
            or not math.isfinite(y)
        ):

            raise ValueError(
                "Nonfinite coordinates in benchmark"
            )

        n = int(r["frame"])
        identity = int(r["track_id"])

        if identity in observations[n]:

            raise ValueError(
                "Duplicate mapped track in one frame"
            )

        observations[n][identity] = (
            x,
            y,
            int(r["uniform_cluster"])
        )

    return summary, frames, observations


def carrier_id(row):

    value = row.get(
        "carrier_id",
        ""
    ).strip()

    return int(value) if value else None


def carrier_segments(history):

    """
    Each drawn edge joins consecutive observed frames
    belonging to the same carrier track.
    """

    segments = []

    for n, identity, x, y in history:

        if (
            not segments
            or n != segments[-1][-1][0] + 1
            or identity != segments[-1][-1][1]
        ):

            segments.append([])

        segments[-1].append(
            (n, identity, x, y)
        )

    return segments


def bounds(observations):

    points = [
        (x, y)
        for frame in observations.values()
        for x, y, _ in frame.values()
    ]

    if not points:

        raise ValueError(
            "No mapped observations"
        )

    pts = np.asarray(points)

    lo = np.floor(
        (pts.min(axis=0) - 2) / 5
    ) * 5

    hi = np.ceil(
        (pts.max(axis=0) + 2) / 5
    ) * 5

    # Fixed viewport across the complete video.
    # Preserve equal scale on both axes.
    hi = np.maximum(
        hi,
        lo + 10
    )

    return lo, hi


def draw_graph(
    cv2,
    positions,
    history,
    carrier_history,
    row,
    fps,
    n,
    viewport,
    basis,
    final=False,
    show_recent=False
):

    img = np.full(
        (GRAPH_H, WIDTH, 3),
        250,
        np.uint8
    )

    lo, hi = viewport

    sx, sy = hi - lo

    scale = min(
        845 / sx,
        474 / sy
    )

    left = (
        WIDTH - scale * sx
    ) / 2

    top = 79 + (
        474 - scale * sy
    ) / 2

    def p(x, y):

        # Existing MVP convention:
        # Increasing x is away from the goal.
        return (
            round(
                left + (hi[0] - x) * scale
            ),
            round(
                top + (y - lo[1]) * scale
            )
        )

    def label(
        s,
        xy,
        size=.47,
        color=INK,
        thickness=1
    ):

        cv2.putText(
            img,
            str(s),
            tuple(map(int, xy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            size,
            color,
            thickness,
            cv2.LINE_AA
        )

    current = carrier_id(row)

    # Header.
    label(
        "PLAY RECONSTRUCTION"
        if not final
        else "END OF CLIP | CARRIER PATH",

        (24, 28),

        .76,

        thickness=2
    )

    label(
        f"Frame {n} | "
        f"{(n - 1) / fps:.2f}s | "
        f"Mapped {len(positions)} | "
        f"Detected {row['detected_tracks']}",

        (24, 52),

        .48
    )

    # White plotting area.
    tl = p(
        hi[0],
        lo[1]
    )

    br = p(
        lo[0],
        hi[1]
    )

    cv2.rectangle(
        img,
        tl,
        br,
        (255, 255, 255),
        -1
    )

    # Five-yard vertical grid.
    for x in np.arange(
        lo[0],
        hi[0] + .1,
        5
    ):

        a = p(x, lo[1])
        b = p(x, hi[1])

        cv2.line(
            img,
            a,
            b,
            (225, 229, 232),
            1
        )

        label(
            f"{x:g}",
            (a[0] - 9, br[1] + 18),
            .38
        )

    # Five-yard horizontal grid.
    for y in np.arange(
        lo[1],
        hi[1] + .1,
        5
    ):

        a = p(hi[0], y)
        b = p(lo[0], y)

        cv2.line(
            img,
            a,
            b,
            (225, 229, 232),
            1
        )

        label(
            f"{y:g}",
            (tl[0] - 34, a[1] + 3),
            .38
        )

    cv2.rectangle(
        img,
        tl,
        br,
        (187, 196, 205),
        1
    )

    # Optional recent non-carrier trajectories.
    # Keep them muted to reduce visual clutter.
    if show_recent and not final:

        for identity, pts in history.items():

            if (
                identity not in positions
                or identity == current
            ):
                continue

            color = (202, 207, 212)

            recent = [
                t for t in pts
                if t[0] >= n - round(fps * .55)
            ]

            for a, b in zip(
                recent,
                recent[1:]
            ):

                if b[0] == a[0] + 1:

                    cv2.line(
                        img,
                        p(*a[1:]),
                        p(*b[1:]),
                        color,
                        1,
                        cv2.LINE_AA
                    )

    # Draw the full observed carrier trajectory.
    # Disconnected observations remain disconnected.
    for segment in carrier_segments(
        carrier_history
    ):

        points = [
            p(x, y)
            for _, _, x, y in segment
        ]

        if len(points) > 1:

            cv2.polylines(
                img,
                [
                    np.asarray(
                        points,
                        np.int32
                    )
                ],
                False,
                GOLD,
                3,
                cv2.LINE_AA
            )

        else:

            cv2.circle(
                img,
                points[0],
                3,
                GOLD,
                -1,
                cv2.LINE_AA
            )

    # Draw player positions.
    for identity, (x, y, team) in positions.items():

        pos = p(x, y)

        color = TEAM.get(
            team,
            TEAM[-1]
        )

        if final:

            # Fade other players in the final summary.
            color = tuple(
                round(.5 * c + .5 * 250)
                for c in color
            )

        cv2.circle(
            img,
            pos,
            5,
            color,
            -1,
            cv2.LINE_AA
        )

        if identity == current:

            cv2.circle(
                img,
                pos,
                10,
                GOLD,
                2,
                cv2.LINE_AA
            )

        elif not final:

            label(
                identity,
                (
                    pos[0] + 7,
                    pos[1] - 5
                ),
                .36
            )

    # Keep the latest supported carrier location visible.
    if carrier_history:

        last, identity, x, y = (
            carrier_history[-1]
        )

        pos = p(x, y)

        cv2.circle(
            img,
            pos,
            8,
            GOLD,
            2,
            cv2.LINE_AA
        )

        label(
            f"ID {identity}",

            (
                min(
                    pos[0] + 12,
                    WIDTH - 62
                ),

                max(
                    pos[1] - 10,
                    75
                )
            ),

            .44,

            GOLD,

            2
        )

        note = (
            f"Last mapped carrier hypothesis: "
            f"ID {identity}, frame {last}"
        )

    else:

        note = (
            "No mapped carrier hypothesis yet"
        )

    state = (
        "unknown"
        if current is None
        else (
            f"ID {current} "
            f"({row['possession_state']})"
        )
    )

    # Footer and honest status reporting.
    label(
        f"Current possession: {state}",
        (24, 579),
        .48,
        GOLD,
        1
    )

    label(
        note,
        (24, 600),
        .46
    )

    label(
        "Gold: observed positions under carrier hypothesis "
        "| Red/blue: unverified clusters | Gray: unknown",

        (24, 620),

        .41
    )

    label(
        basis
        + " | Disconnected gaps are not interpolated.",

        (24, 640),

        .41
    )

    return img


def annotate_video(
    cv2,
    frame,
    boxes,
    positions,
    current
):

    h, w = frame.shape[:2]

    top = cv2.resize(
        frame,
        (WIDTH, VIDEO_H)
    )

    for player in boxes:

        identity = int(
            player["track_id"]
        )

        x1, y1, x2, y2 = player["bbox"]

        a = (
            round(x1 * WIDTH / w),
            round(y1 * VIDEO_H / h)
        )

        b = (
            round(x2 * WIDTH / w),
            round(y2 * VIDEO_H / h)
        )

        color = TEAM.get(

            positions.get(
                identity,
                (0, 0, -1)
            )[2],

            TEAM[-1]
        )

        if identity == current:

            color = GOLD

        # Bounding box.
        cv2.rectangle(
            top,
            a,
            b,
            color,
            2 if identity == current else 1
        )

        # Foot position used for field projection.
        cv2.circle(
            top,
            (
                (a[0] + b[0]) // 2,
                b[1]
            ),
            3,
            color,
            -1
        )

        # Track ID.
        cv2.putText(
            top,

            str(identity),

            (
                a[0],
                max(14, a[1] - 4)
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            .38,

            color,

            1,

            cv2.LINE_AA
        )

    return top


def main():

    import cv2

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--video",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--run",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--cache",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--out",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--hold",
        type=float,
        default=2.0,

        help="Seconds to hold final analysis"
    )

    parser.add_argument(
        "--recent-trails",
        action="store_true"
    )

    args = parser.parse_args()

    if (
        not math.isfinite(args.hold)
        or not 0 <= args.hold <= 10
    ):

        parser.error(
            "--hold must be between 0 and 10"
        )

    start = time.perf_counter()

    summary, rows, obs = load_run(
        args.run
    )

    cache = json.loads(
        args.cache.read_text()
    )

    # Verify that the video, benchmark, and cache match.
    # The hash is calculated dynamically, not hardcoded.
    source_hash = hashlib.sha256(
        args.video.read_bytes()
    ).hexdigest()

    if (
        source_hash != summary["source_sha256"]
        or source_hash
        != cache["signature"]["video_sha256"]
    ):

        raise ValueError(
            "Benchmark, source video and tracking "
            "cache do not match"
        )

    if (
        summary.get("cache_signature")
        != cache["signature"]
    ):

        raise ValueError(
            "Tracking cache signature does not "
            "match benchmark"
        )

    count = int(
        summary["source_frames"]
    )

    if (
        set(rows) != set(range(1, count + 1))
        or len(cache["frames"]) != count
    ):

        raise ValueError(
            "Frame timelines do not match"
        )

    view = bounds(obs)

    basis = (
        "Estimated yards | manual initial calibration "
        "| anchor-conditioned possession"
    )

    cap = cv2.VideoCapture(
        str(args.video)
    )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if (
        not cap.isOpened()
        or fps <= 0
        or abs(
            fps - float(summary["source_fps"])
        ) > .01
    ):

        cap.release()

        raise ValueError(
            "Video could not be opened or FPS differs"
        )

    if (
        args.out.resolve()
        == args.video.resolve()
    ):

        cap.release()

        raise ValueError(
            "Output must differ from source video"
        )

    args.out.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    writer = cv2.VideoWriter(

        str(args.out),

        cv2.VideoWriter_fourcc(*"mp4v"),

        fps,

        (
            WIDTH,
            VIDEO_H + GRAPH_H
        )
    )

    if not writer.isOpened():

        cap.release()

        raise RuntimeError(
            "Cannot open output"
        )

    history = defaultdict(list)

    carrier_history = []

    try:

        for n in range(
            1,
            count + 1
        ):

            ok, frame = cap.read()

            if not ok:

                raise ValueError(
                    f"Unexpected end of video at frame {n}"
                )

            positions = obs[n]

            row = rows[n]

            current = carrier_id(row)

            for identity, (x, y, _) in (
                positions.items()
            ):

                history[identity].append(
                    (n, x, y)
                )

            # Only record mapped carrier observations.
            # Do not extend a path through unknown frames.
            if (
                current in positions
                and truth(row["carrier_mapped"])
            ):

                x, y, _ = positions[current]

                carrier_history.append(
                    (
                        n,
                        current,
                        x,
                        y
                    )
                )

            top = annotate_video(

                cv2,

                frame,

                cache["frames"][n - 1],

                positions,

                current
            )

            graph = draw_graph(

                cv2,

                positions,

                history,

                carrier_history,

                row,

                fps,

                n,

                view,

                basis,

                show_recent=args.recent_trails
            )

            writer.write(
                np.vstack(
                    [top, graph]
                )
            )

        # Final summary with the carrier path prioritized.
        final = draw_graph(

            cv2,

            positions,

            history,

            carrier_history,

            row,

            fps,

            count,

            view,

            basis,

            final=True
        )

        hold_frames = round(
            args.hold * fps
        )

        for _ in range(hold_frames):

            writer.write(
                np.vstack(
                    [top, final]
                )
            )

    finally:

        cap.release()

        writer.release()

    elapsed = (
        time.perf_counter() - start
    )

    # Benchmark reporting.
    metrics = dict(

        source_frames=count,

        hold_frames=hold_frames,

        output_frames=count + hold_frames,

        carrier_observation_frames=len(
            carrier_history
        ),

        carrier_path_segments=len(
            carrier_segments(
                carrier_history
            )
        ),

        rendered_source_fps=(
            count / elapsed
        ),

        runtime_seconds=elapsed,

        note=(
            "Replay only; no new detections, field "
            "mapping, possession predictions or "
            "accuracy claims."
        )
    )

    report = args.out.with_suffix(
        ".json"
    )

    report.write_text(
        json.dumps(
            metrics,
            indent=2
        )
    )

    print(
        json.dumps(
            metrics,
            indent=2
        )
    )

    print(
        f"Video: {args.out}\n"
        f"Report: {report}"
    )


if __name__ == "__main__":

    main()