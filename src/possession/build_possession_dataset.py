"""Build causal player features and separate human possession targets."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


FEATURES = [
    "speed_short",
    "speed_long",
    "acceleration",
    "speed_longitudinal",
    "speed_lateral",
    "nearest_distance",
    "mean_3_distance",
    "neighbors_2yd",
    "neighbors_5yd",
    "nearest_closing_speed",
    "offset_x",
    "offset_y",
]


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def build(
    cache,
    labels,
    temporal,
    field,
    width,
    height,
    fps,
    start_frame
):

    n = len(cache["frames"])

    if labels["cache_signature"] != cache["signature"]:
        raise ValueError(
            "Labels and player cache do not match"
        )

    if (
        labels["source_sha256"]
        != cache["signature"]["video_sha256"]
        or temporal["summary"]["source_sha256"]
        != labels["source_sha256"]
    ):
        raise ValueError(
            "Input video hashes do not match"
        )

    if (
        len(labels["labels"]) != n
        or abs(labels["fps"] - fps) > 0.01
    ):
        raise ValueError(
            "Label timeline does not match video"
        )

    geometry = {
        int(r["frame"]): r
        for r in temporal["frames"]
    }

    if (
        len(temporal["frames"]) != n
        or set(geometry) != set(range(1, n + 1))
    ):
        raise ValueError(
            "Geometry timeline does not match cache"
        )

    anchor = temporal["summary"][
        "automatic_anchor_frame"
    ]

    a = next(
        r for r in field["frames"]
        if r["frame"] == anchor
    )

    if not np.allclose(
        a["H_pixel_to_relative_yards"],
        geometry[anchor]["H_pixel_to_relative_yards"]
    ):
        raise ValueError(
            "Field and temporal anchors do not match"
        )

    aw = a["analysis_width"]
    ah = a["analysis_height"]

    # Convert cached player positions into field coordinates.

    points = {}

    for f in range(1, n + 1):

        points[f] = {}

        h = geometry[f]["H_pixel_to_relative_yards"]

        if h is None:
            continue

        h = np.asarray(h, dtype=float)

        for p in cache["frames"][f - 1]:

            x, y = p["foot_position"]

            v = h @ np.array([
                x * aw / width,
                y * ah / height,
                1.0
            ])

            if (
                not np.isfinite(v).all()
                or abs(v[2]) < 1e-10
            ):
                continue

            x, y = v[:2] / v[2]

            if (
                abs(x) <= 120
                and -0.5 <= y <= 160 / 3 + 0.5
            ):

                points[f][int(p["track_id"])] = (
                    np.array([-x, y])
                )

    # Feature history windows.
    # At 30 FPS, these correspond to 3 and 9 frames.

    short = max(1, round(fps * 0.1))

    long = max(
        short + 1,
        round(fps * 0.3)
    )

    def history(f, i, lag):

        # Do not bridge missing observations.
        # Do not use future frames.

        if f - lag < 1:
            return None

        if any(
            i not in points[k]
            for k in range(f - lag, f + 1)
        ):
            return None

        return (
            points[f][i] - points[f - lag][i]
        ) * fps / lag

    rows = []

    counts = Counter()

    for f, current in points.items():

        lab = labels["labels"][f - 1]

        if lab and lab["frame"] != f:
            raise ValueError(
                "Label frame number mismatch"
            )

        carrier = None

        # Decide whether this frame has a reliable
        # supervised training target.

        if f < start_frame:

            reason = "before_active_start"

        elif not lab or lab["state"] != "carrier":

            reason = "unlabeled_or_noncarrier"

        else:

            i = int(lab["track_id"])

            visible = any(
                int(p["track_id"]) == i
                for p in cache["frames"][f - 1]
            )

            if not visible:

                reason = "carrier_missing_from_tracker"

            elif i not in current:

                reason = "carrier_missing_from_mapping"

            elif len(current) < 2:

                reason = "too_few_candidates"

            else:

                carrier = i

                reason = "eligible"

        counts[reason] += 1

        if not current:
            continue

        median = np.median(
            list(current.values()),
            axis=0
        )

        # Extract features independently for each player.

        for i, xy in current.items():

            v = history(f, i, short)

            vl = history(f, i, long)

            prev = (
                history(f - short, i, short)
                if f > short
                else None
            )

            # Acceleration estimate.

            acc = (
                np.linalg.norm(v - prev) * fps / short
                if v is not None and prev is not None
                else None
            )

            # Calculate distances to other players.

            distances = sorted(
                (
                    float(np.linalg.norm(xy - p)),
                    j
                )
                for j, p in current.items()
                if j != i
            )

            # How quickly the nearest player
            # is approaching or moving away.

            closing = None

            if distances:

                d, j = distances[0]

                if (
                    v is not None
                    and history(f, j, short) is not None
                ):

                    before = np.linalg.norm(
                        points[f - short][i]
                        - points[f - short][j]
                    )

                    closing = (
                        before - d
                    ) * fps / short

            # Construct the feature row.

            row = dict(

                frame=f,

                track_id=i,

                speed_short=(
                    np.linalg.norm(v)
                    if v is not None
                    else None
                ),

                speed_long=(
                    np.linalg.norm(vl)
                    if vl is not None
                    else None
                ),

                acceleration=acc,

                speed_longitudinal=(
                    abs(v[0])
                    if v is not None
                    else None
                ),

                speed_lateral=(
                    abs(v[1])
                    if v is not None
                    else None
                ),

                nearest_distance=(
                    distances[0][0]
                    if distances
                    else None
                ),

                mean_3_distance=(
                    np.mean([
                        d for d, _ in distances[:3]
                    ])
                    if distances
                    else None
                ),

                neighbors_2yd=sum(
                    d <= 2
                    for d, _ in distances
                ),

                neighbors_5yd=sum(
                    d <= 5
                    for d, _ in distances
                ),

                nearest_closing_speed=closing,

                offset_x=abs(
                    xy[0] - median[0]
                ),

                offset_y=abs(
                    xy[1] - median[1]
                ),

                # Human annotation is only used
                # as the supervised learning target.

                target=(
                    int(i == carrier)
                    if carrier is not None
                    else None
                ),

            )

            rows.append(row)

    return rows, counts


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    for name in [
        "video",
        "cache",
        "labels",
        "geometry",
        "field",
        "out"
    ]:

        parser.add_argument(
            "--" + name,
            required=True,
            type=Path
        )

    parser.add_argument(
        "--start-frame",
        type=int,
        default=1
    )

    args = parser.parse_args()

    import cv2

    cache, labels, temporal, field = map(
        read_json,
        [
            args.cache,
            args.labels,
            args.geometry,
            args.field
        ]
    )

    # Verify that the source video matches the labels.

    source_hash = hashlib.sha256(
        args.video.read_bytes()
    ).hexdigest()

    if source_hash != labels["source_sha256"]:
        raise ValueError(
            "Video and labels do not match"
        )

    cap = cv2.VideoCapture(str(args.video))

    try:

        if not cap.isOpened():
            raise RuntimeError(
                "Cannot open source video"
            )

        w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)

        h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

        fps = cap.get(cv2.CAP_PROP_FPS)

    finally:

        cap.release()

    if (
        min(w, h, fps) <= 0
        or not 1 <= args.start_frame <= len(cache["frames"])
    ):

        raise ValueError(
            "Invalid metadata or start frame"
        )

    rows, counts = build(
        cache,
        labels,
        temporal,
        field,
        w,
        h,
        fps,
        args.start_frame
    )

    # Create output directory.

    args.out.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Export features and targets.

    with args.out.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame",
                "track_id",
                *FEATURES,
                "target"
            ]
        )

        writer.writeheader()

        writer.writerows(rows)

    # Generate dataset statistics.

    summary = dict(

        frames=len(cache["frames"]),

        first_active_frame=args.start_frame,

        frame_status=dict(counts),

        feature_rows=len(rows),

        positive_rows=sum(
            r["target"] == 1
            for r in rows
        ),

        negative_rows=sum(
            r["target"] == 0
            for r in rows
        ),

        unlabeled_rows=sum(
            r["target"] is None
            for r in rows
        ),

        features=FEATURES,

        note=(
            "Provisional human targets; "
            "not model accuracy. "
            "Blank features are missing. "
            "Never use frame, track_id or target "
            "as model inputs."
        )

    )

    args.out.with_suffix(".json").write_text(
        json.dumps(summary, indent=2)
    )

    print(
        json.dumps(summary, indent=2)
    )

    print("Dataset:", args.out)


if __name__ == "__main__":
    main()