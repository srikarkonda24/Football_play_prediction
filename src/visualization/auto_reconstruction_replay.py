
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import argparse
import csv
import hashlib
import json

from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.calibration.auto_field_geometry import transform

from src.visualization.reconstruction_replay import (
    WIDTH,
    VIDEO_H,
    GRAPH_H,
    annotate_video,
    bounds,
    carrier_id,
    carrier_segments,
    csv_rows,
    draw_graph
)


def main():

    parser = argparse.ArgumentParser()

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
        "--geometry",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--field",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--out",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    if args.out.resolve() == args.video.resolve():

        raise ValueError(
            "Output must not overwrite input"
        )

    start = perf_counter()

    benchmark = json.loads(
        (args.run / "summary.json").read_text()
    )

    cache = json.loads(
        args.cache.read_text()
    )

    temporal = json.loads(
        args.geometry.read_text()
    )

    field = json.loads(
        args.field.read_text()
    )

    # Verify that the source video and cached tracks match.

    source_hash = hashlib.sha256(
        args.video.read_bytes()
    ).hexdigest()

    if (
        source_hash != benchmark["source_sha256"]
        or source_hash != cache["signature"]["video_sha256"]
        or benchmark["cache_signature"] != cache["signature"]
    ):

        raise ValueError(
            "Source, benchmark and player cache do not match"
        )

    if (
        args.geometry.parent.name != args.video.stem
        or args.field.stem != args.video.stem + "_geometry"
    ):

        raise ValueError(
            "Geometry inputs must belong to the selected play"
        )

    count = int(
        benchmark["source_frames"]
    )

    frames = {
        int(r["frame"]): r
        for r in csv_rows(
            args.run / "frames.csv"
        )
    }

    geometry = {
        int(r["frame"]): r
        for r in temporal["frames"]
    }

    expected = set(
        range(1, count + 1)
    )

    if (
        set(frames) != expected
        or set(geometry) != expected
        or len(cache["frames"]) != count
    ):

        raise ValueError(
            "Frame timelines do not match"
        )

    anchor = int(
        temporal["summary"]["automatic_anchor_frame"]
    )

    field_anchor = next(
        r for r in field["frames"]
        if int(r["frame"]) == anchor
    )

    aw = int(
        field_anchor["analysis_width"]
    )

    ah = int(
        field_anchor["analysis_height"]
    )

    if not np.allclose(

        np.array(
            field_anchor["H_pixel_to_relative_yards"]
        ),

        np.array(
            geometry[anchor]["H_pixel_to_relative_yards"]
        )

    ):

        raise ValueError(
            "Field anchor and temporal anchor do not match"
        )

    # Reuse existing uniform classification.

    teams = {}

    for r in csv_rows(
        args.run / "trajectories.csv"
    ):

        teams[
            (
                int(r["frame"]),
                int(r["track_id"])
            )
        ] = int(
            r["uniform_cluster"]
        )

    cap = cv2.VideoCapture(
        str(args.video)
    )

    writer = None

    try:

        if not cap.isOpened():

            raise RuntimeError(
                "Cannot open video"
            )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        sw = cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )

        sh = cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )

        if (
            min(fps, sw, sh) <= 0
            or abs(
                fps - float(benchmark["source_fps"])
            ) > .01
        ):

            raise ValueError(
                "Invalid or mismatched source metadata"
            )

        # Remap cached player observations using
        # automatically calculated homographies.

        observations = defaultdict(dict)

        point_rows = []

        detected = 0

        for n in range(1, count + 1):

            H = geometry[n][
                "H_pixel_to_relative_yards"
            ]

            H = (
                np.asarray(H, float)
                if H is not None
                else None
            )

            for player in cache["frames"][n - 1]:

                detected += 1

                identity = int(
                    player["track_id"]
                )

                x1, y1, x2, y2 = player["bbox"]

                # Project the bottom-center of each box.

                foot = [

                    (x1 + x2) / 2 * aw / sw,

                    y2 * ah / sh

                ]

                if H is None:

                    continue

                x, y = transform(
                    H,
                    [foot]
                )[0]

                if not np.isfinite([x, y]).all():

                    continue

                # Reject positions outside plausible field bounds.

                if not (
                    -.5 <= y <= 160 / 3 + .5
                    and abs(x) <= 120
                ):

                    continue

                # Preserve the left/right orientation
                # of the existing replay renderer.

                x = -float(x)
                y = float(y)

                team = teams.get(
                    (n, identity),
                    -1
                )

                observations[n][identity] = (
                    x,
                    y,
                    team
                )

                point_rows.append(
                    dict(

                        frame=n,

                        track_id=identity,

                        x_relative_yd=x,

                        y_relative_yd=y,

                        uniform_cluster=team

                    )
                )

        viewport = bounds(
            observations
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

            raise RuntimeError(
                "Cannot create output video"
            )

        history = defaultdict(list)

        carrier_history = []

        mapped = 0

        for n in range(1, count + 1):

            ok, frame = cap.read()

            if not ok:

                raise RuntimeError(
                    f"Unexpected end of video at frame {n}"
                )

            positions = observations[n]

            mapped += len(positions)

            row = frames[n]

            current = carrier_id(row)

            state = geometry[n]["status"]

            for identity, (x, y, _) in (
                positions.items()
            ):

                history[identity].append(
                    (n, x, y)
                )

            # Retain only observed carrier positions.

            if (
                current is not None
                and current in positions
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

            basis = (
                f"Auto relative yards | {state} | "
                "Anchor-conditioned carrier"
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

                viewport,

                basis,

                show_recent=True

            )

            writer.write(
                np.vstack(
                    (top, graph)
                )
            )

        # Hold the final carrier trajectory for two seconds.

        final = draw_graph(

            cv2,

            positions,

            history,

            carrier_history,

            row,

            fps,

            count,

            viewport,

            basis,

            final=True

        )

        hold = round(2 * fps)

        for _ in range(hold):

            writer.write(
                np.vstack(
                    (top, final)
                )
            )

    finally:

        cap.release()

        if writer is not None:

            writer.release()

    elapsed = perf_counter() - start

    carrier_frames = sum(
        carrier_id(r) is not None
        for r in frames.values()
    )

    report = dict(

        frames=count,

        automatic_calibrated_frames=sum(
            r["H_pixel_to_relative_yards"] is not None
            for r in geometry.values()
        ),

        track_observations=detected,

        mapped_observations=mapped,

        mapping_coverage_percent=(
            100 * mapped / max(1, detected)
        ),

        carrier_hypothesis_frames=carrier_frames,

        mapped_carrier_hypothesis_frames=len(
            carrier_history
        ),

        carrier_path_segments=len(
            carrier_segments(
                carrier_history
            )
        ),

        last_mapped_carrier_frame=(
            carrier_history[-1][0]
            if carrier_history
            else None
        ),

        runtime_seconds=elapsed,

        replay_processing_fps=(
            count / max(elapsed, 1e-9)
        ),

        note=(
            "Relative automatic coordinates; "
            "x increases toward screen left. "
            "Uniform clusters and anchor-conditioned "
            "possession are reused, not validated. "
            "Geometry v1 has no source hash; "
            "paired anchor/timeline checked. "
            "No gap filling."
        )
    )

    with args.out.with_suffix(".csv").open(

        "w",

        newline="",

        encoding="utf-8"

    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=[
                "frame",
                "track_id",
                "x_relative_yd",
                "y_relative_yd",
                "uniform_cluster"
            ]
        )

        writer.writeheader()

        writer.writerows(point_rows)

    args.out.with_suffix(".json").write_text(
        json.dumps(report, indent=2)
    )

    print(
        json.dumps(
            report,
            indent=2
        )
    )

    print(
        f"Video: {args.out}"
    )


if __name__ == "__main__":

    main()