"""General-purpose automatic football reconstruction."""

# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from src.utils.source_paths import source_path


import argparse
import csv
import hashlib
import json
import subprocess
import sys

from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def map_tracks(frames, geometry, aw, ah, sw, sh):

    observations = {}

    for n, players in enumerate(frames, 1):

        mapped = {}
        observations[n] = mapped

        matrix = geometry[n].get(
            "H_pixel_to_relative_yards"
        )

        if matrix is None:
            continue

        H = np.asarray(matrix, dtype=float)

        for p in players:

            x, y = p["foot_position"]

            v = H @ np.array([
                x * aw / sw,
                y * ah / sh,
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

                mapped[int(p["track_id"])] = (
                    -float(x),
                    float(y)
                )

    return observations


def viewport(observations):

    pts = np.array([
        p
        for frame in observations.values()
        for p in frame.values()
    ])

    if not len(pts):
        return None

    lo = np.floor(
        (pts.min(axis=0) - 2) / 5
    ) * 5

    hi = np.maximum(
        np.ceil(
            (pts.max(axis=0) + 2) / 5
        ) * 5,
        lo + 10
    )

    return lo, hi


# ==========================================
# AUTOMATIC UNIFORM CLASSIFICATION
# ==========================================

def uniform_clusters(cv2, video, frames):

    samples = defaultdict(list)

    cap = cv2.VideoCapture(str(video))

    try:

        if not cap.isOpened():

            raise RuntimeError(
                "Cannot open video for uniform sampling"
            )

        for n, players in enumerate(frames):

            ok, frame = cap.read()

            if not ok:

                raise RuntimeError(
                    "Unexpected end during uniform sampling"
                )

            # Sample every fifth frame.

            if n % 5:
                continue

            h, w = frame.shape[:2]

            for p in players:

                identity = int(p["track_id"])

                x1, y1, x2, y2 = p["bbox"]

                bw = x2 - x1
                bh = y2 - y1

                if bw < 8 or bh < 16:
                    continue

                # Extract the central upper torso.

                xa = max(
                    0, round(x1 + 0.25 * bw)
                )

                xb = min(
                    w, round(x1 + 0.75 * bw)
                )

                ya = max(
                    0, round(y1 + 0.20 * bh)
                )

                yb = min(
                    h, round(y1 + 0.55 * bh)
                )

                crop = frame[ya:yb, xa:xb]

                if crop.size == 0:
                    continue

                hsv = cv2.cvtColor(
                    crop,
                    cv2.COLOR_BGR2HSV
                )

                lab = cv2.cvtColor(
                    crop,
                    cv2.COLOR_BGR2LAB
                )

                # Remove likely turf pixels.
                # No team-specific color assumptions.

                mask = ~(
                    (hsv[:, :, 0] >= 28)
                    & (hsv[:, :, 0] <= 95)
                    & (hsv[:, :, 1] > 65)
                    & (hsv[:, :, 2] > 35)
                )

                pixels = lab[mask]

                if len(pixels) >= max(
                    12,
                    0.25 * mask.size
                ):

                    samples[identity].append(

                        np.median(
                            pixels,
                            axis=0
                        )

                    )

    finally:

        cap.release()

    # Build one representative color feature
    # for each tracked identity.

    ids = sorted(

        i for i, s in samples.items()

        if len(s) >= 2

    )

    if len(ids) < 4:
        return {}

    features = np.asarray(

        [

            np.median(
                samples[i],
                axis=0
            )

            for i in ids

        ],

        dtype=np.float32

    )

    cv2.setRNGSeed(42)

    # K-means automatically discovers two
    # dominant uniform-color clusters.

    _, labels, centers = cv2.kmeans(

        features,

        2,

        None,

        (
            cv2.TERM_CRITERIA_EPS
            + cv2.TERM_CRITERIA_MAX_ITER,
            50,
            0.1
        ),

        5,

        cv2.KMEANS_PP_CENTERS

    )

    separation = np.linalg.norm(
        centers[0] - centers[1]
    )

    # Avoid forcing classification when
    # the clusters are insufficiently distinct.

    if (

        separation < 18

        or min(

            np.bincount(
                labels.ravel(),
                minlength=2
            )

        ) < 2

    ):

        return {}

    order = np.argsort(
        centers[:, 0]
    )

    mapping = {
        int(k): i
        for i, k in enumerate(order)
    }

    result = {}

    for identity, f, k in zip(
        ids,
        features,
        labels.ravel()
    ):

        d = np.linalg.norm(
            centers - f,
            axis=1
        )

        # Leave ambiguous tracks unclassified.

        if (
            d[1 - int(k)] - d[int(k)]
            >= 0.15 * separation
        ):

            result[identity] = mapping[int(k)]

    return result


# ==========================================
# SCIENTIFIC VISUALIZATION
# ==========================================

def render(
    cv2,
    video,
    out,
    frames,
    geometry,
    obs,
    fps,
    hold
):

    W = 1080
    VH = 530
    GH = 820

    INK = (37, 43, 51)

    MUTED = (110, 116, 125)

    GRID = (228, 231, 234)

    # OpenCV uses BGR colors.

    COLORS = {

        0: (61, 62, 191),     # Red

        1: (181, 93, 43),     # Blue

        -1: (132, 132, 132)   # Unknown

    }

    groups = uniform_clusters(
        cv2,
        video,
        frames
    )

    print(
        f"Uniform clusters assigned to "
        f"{len(groups)} track IDs",
        flush=True
    )

    view = viewport(obs)

    history = defaultdict(list)

    last_mapped = None

    cap = cv2.VideoCapture(str(video))

    writer = cv2.VideoWriter(

        str(out),

        cv2.VideoWriter_fourcc(*"mp4v"),

        fps,

        (W, VH + GH)

    )

    def color(identity):

        return COLORS[
            groups.get(identity, -1)
        ]

    def text(
        img,
        s,
        x,
        y,
        size=0.55,
        c=INK,
        thick=1
    ):

        cv2.putText(

            img,

            str(s),

            (int(x), int(y)),

            cv2.FONT_HERSHEY_SIMPLEX,

            size,

            c,

            thick,

            cv2.LINE_AA

        )

    def graph(n, current):

        g = np.full(
            (GH, W, 3),
            255,
            np.uint8
        )

        text(

            g,

            "PLAY RECONSTRUCTION",

            35, 42,

            0.88, INK, 2

        )

        text(

            g,

            f"{(n - 1) / fps:.2f}s | "
            f"Frame {n}/{len(frames)} | "
            f"{len(current)} mapped / "
            f"{len(frames[n - 1])} detected | "
            f"{geometry[n]['status']}",

            35, 75, 0.55, MUTED

        )

        if view is None:

            text(

                g,

                "No field coordinates available for this clip",

                35, 410, 0.8

            )

        else:

            lo, hi = view

            # Maintain the same physical scale
            # on the horizontal and vertical axes.

            scale = min(

                900 / (hi[0] - lo[0]),

                585 / (hi[1] - lo[1])

            )

            left = (

                W - scale * (hi[0] - lo[0])

            ) / 2

            top = 120 + (

                585 - scale * (hi[1] - lo[1])

            ) / 2

            def xy(p):

                return (

                    round(
                        left + (hi[0] - p[0]) * scale
                    ),

                    round(
                        top + (p[1] - lo[1]) * scale
                    )

                )

            tl = xy((hi[0], lo[1]))

            br = xy((lo[0], hi[1]))

            # Five-yard coordinate grid.

            for x in np.arange(
                lo[0], hi[0] + 0.1, 5
            ):

                a = xy((x, lo[1]))
                b = xy((x, hi[1]))

                cv2.line(g, a, b, GRID, 1)

                text(
                    g,
                    f"{x:g}",
                    b[0] - 13,
                    b[1] + 24,
                    0.44,
                    MUTED
                )

            for y in np.arange(
                lo[1], hi[1] + 0.1, 5
            ):

                a = xy((hi[0], y))
                b = xy((lo[0], y))

                cv2.line(g, a, b, GRID, 1)

                text(
                    g,
                    f"{y:g}",
                    a[0] - 39,
                    a[1] + 5,
                    0.44,
                    MUTED
                )

            cv2.rectangle(

                g,
                tl,
                br,
                (172, 181, 189),
                1

            )

            # PERSISTENT PLAYER TRAJECTORIES.
            #
            # Draw the entire observed history.
            # Previously observed paths never disappear.
            # Do not join disconnected observations.

            for identity, path in history.items():

                c = tuple(

                    round(0.55 * v + 0.45 * 255)

                    for v in color(identity)

                )

                for a, b in zip(
                    path,
                    path[1:]
                ):

                    if b[0] == a[0] + 1:

                        cv2.line(

                            g,

                            xy(a[1]),

                            xy(b[1]),

                            c,

                            2,

                            cv2.LINE_AA

                        )

            # Current player positions.
            # Historical paths remain, but stale player
            # positions are not displayed as current.

            for identity, p in current.items():

                q = xy(p)

                cv2.circle(

                    g,

                    q,

                    6,

                    color(identity),

                    -1,

                    cv2.LINE_AA

                )

                text(

                    g,

                    str(identity),

                    q[0] + 9,

                    q[1] - 7,

                    0.42

                )

            text(

                g,

                "Relative longitudinal position (yd)",

                35, 752, 0.54

            )

            text(

                g,

                "Vertical axis: lateral position (yd)",

                35, 774, 0.49, MUTED

            )

        # Keep previous trajectories when
        # automatic calibration is unavailable.

        if not current:

            cv2.rectangle(

                g,

                (30, 86),

                (W - 30, 113),

                (230, 241, 255),

                -1

            )

            latest = (

                f" | Last mapped frame {last_mapped}"

                if last_mapped

                else ""

            )

            text(

                g,

                "No mapped positions; historical paths retained"

                + latest,

                42, 105, 0.49

            )

        # Legend.

        for x, k, name in [

            (35, 0, "Cluster A"),

            (210, 1, "Cluster B"),

            (385, -1, "Unknown")

        ]:

            cv2.circle(

                g,

                (x + 6, 802),

                5,

                COLORS[k],

                -1,

                cv2.LINE_AA

            )

            text(
                g,
                name,
                x + 17,
                808,
                0.44,
                MUTED
            )

        text(

            g,

            "Unverified uniform clusters | No ball carrier inferred",

            570, 808, 0.43, MUTED

        )

        return g

    try:

        if (
            not cap.isOpened()
            or not writer.isOpened()
        ):

            raise RuntimeError(
                "Cannot open source or output video"
            )

        for n, players in enumerate(frames, 1):

            ok, frame = cap.read()

            if not ok:

                raise RuntimeError(
                    f"Video ended at frame {n}"
                )

            h, w = frame.shape[:2]

            scale = min(W / w, VH / h)

            rw = round(w * scale)

            rh = round(h * scale)

            left = (W - rw) // 2

            top = (VH - rh) // 2

            raw = np.zeros(
                (VH, W, 3),
                np.uint8
            )

            raw[
                top:top + rh,
                left:left + rw
            ] = cv2.resize(
                frame,
                (rw, rh)
            )

            current = obs[n]

            # RESTORE ALL PLAYER BOUNDING BOXES.

            for p in players:

                identity = int(p["track_id"])

                x1, y1, x2, y2 = p["bbox"]

                a = (

                    round(left + x1 * scale),

                    round(top + y1 * scale)

                )

                b = (

                    round(left + x2 * scale),

                    round(top + y2 * scale)

                )

                c = (

                    color(identity)

                    if identity in current

                    else COLORS[-1]

                )

                cv2.rectangle(

                    raw,

                    a,

                    b,

                    c,

                    2

                )

                at = (

                    a[0],

                    max(13, a[1] - 4)

                )

                cv2.putText(

                    raw,

                    str(identity),

                    at,

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.47,

                    (0, 0, 0),

                    3,

                    cv2.LINE_AA

                )

                cv2.putText(

                    raw,

                    str(identity),

                    at,

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.47,

                    (255, 255, 255),

                    1,

                    cv2.LINE_AA

                )

            # Accumulate observed trajectories.

            for identity, q in current.items():

                history[identity].append(
                    (n, q)
                )

            if current:

                last_mapped = n

            combined = np.vstack((

                raw,

                graph(n, current)

            ))

            writer.write(combined)

        # No separate final trajectory animation.
        # Optional hold only repeats the last frame.

        for _ in range(round(hold * fps)):

            writer.write(combined)

    finally:

        cap.release()

        writer.release()

    return groups


# ==========================================
# MAIN AUTOMATIC PIPELINE
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "video",
        type=Path
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=5
    )

    parser.add_argument(
        "--hold",
        type=float,
        default=0
    )

    args = parser.parse_args()

    if (

        not args.video.is_file()

        or args.samples < 1

        or args.hold < 0

    ):

        raise ValueError(
            "Invalid input video or settings"
        )

    import cv2

    from src.tracking.cached_player_tracker import (
        CachedPlayerTracker
    )

    video = args.video.resolve()


    tag = video.stem

    out = (

        Path("data/processed")

        / f"{tag}_unassisted_reconstruction.mp4"

    )

    out.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if out.resolve() == video:

        raise ValueError(
            "Output cannot overwrite source"
        )

    start = perf_counter()

    # ==========================================
    # PLAYER DETECTION AND TRACKING
    # ==========================================

    cap = cv2.VideoCapture(str(video))

    try:

        if not cap.isOpened():

            raise RuntimeError(
                "Cannot open source video"
            )

        count = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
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

        if min(count, fps, sw, sh) <= 0:

            raise ValueError(
                "Invalid source metadata"
            )

        tracker = CachedPlayerTracker(
            video,
            count
        )

        for n in range(1, count + 1):

            ok, frame = cap.read()

            if not ok:

                raise RuntimeError(
                    f"Unexpected end at frame {n}"
                )

            tracker.track(frame)

            if n % 30 == 0:

                print(

                    f"Tracking {n}/{count}",

                    flush=True

                )

        tracker.finish()

    finally:

        cap.release()

    cache = read_json(tracker.path)

    source_hash = hashlib.sha256(
        video.read_bytes()
    ).hexdigest()

    if (

        cache["signature"]["video_sha256"]
        != source_hash

        or len(cache["frames"]) != count

    ):

        raise ValueError(
            "Cache does not match source"
        )

    def run(script, *arguments):

        subprocess.run(

            [

                sys.executable,

                str(source_path(script)),

                *map(str, arguments)

            ],

            check=True

        )

    candidates = (

        Path("benchmarks/auto_field_markings")

        / tag

        / "candidates.json"

    )

    field_file = (

        Path("data/processed/field_geometry")

        / f"{tag}_geometry.json"

    )

    # ==========================================
    # AUTOMATIC FIELD DETECTION
    # ==========================================

    run(

        "auto_field_calibration_test.py",

        video,

        "--samples",

        args.samples

    )

    # ==========================================
    # AUTOMATIC FIELD GEOMETRY
    # ==========================================

    run(

        "auto_field_geometry.py",

        candidates

    )

    field = read_json(field_file)

    anchors = [

        r for r in field["frames"]

        if r["status"] == "relative_candidate"

    ]

    # ==========================================
    # CAMERA MOTION COMPENSATION
    # ==========================================

    if anchors:

        run(

            "auto_temporal_calibration_v2.py",

            video,

            field_file,

            "--cache",

            tracker.path

        )

        temporal = read_json(

            Path(
                "benchmarks/auto_temporal_calibration_v2"
            )

            / tag

            / "temporal_geometry.json"

        )

        if (

            temporal["summary"]["source_sha256"]

            != source_hash

        ):

            raise ValueError(
                "Geometry does not match source"
            )

        geometry = {

            int(r["frame"]): r

            for r in temporal["frames"]

        }

        if set(geometry) != set(
            range(1, count + 1)
        ):

            raise ValueError(
                "Invalid geometry timeline"
            )

        anchor = next(

            r for r in anchors

            if r["frame"] == temporal[
                "summary"
            ]["automatic_anchor_frame"]

        )

        aw = anchor["analysis_width"]

        ah = anchor["analysis_height"]

    else:

        print(

            "No automatic anchor. "

            "Showing detections only."

        )

        geometry = {

            n: {

                "status": "unmapped",

                "H_pixel_to_relative_yards": None

            }

            for n in range(1, count + 1)

        }

        aw = sw

        ah = sh

    # ==========================================
    # FIELD COORDINATE RECONSTRUCTION
    # ==========================================

    obs = map_tracks(

        cache["frames"],

        geometry,

        aw,

        ah,

        sw,

        sh

    )

    # ==========================================
    # RENDER SCIENTIFIC VISUALIZATION
    # ==========================================

    groups = render(

        cv2,

        video,

        out,

        cache["frames"],

        geometry,

        obs,

        fps,

        args.hold

    )

    # ==========================================
    # BENCHMARK RESULTS
    # ==========================================

    total = sum(
        map(len, cache["frames"])
    )

    mapped = sum(
        map(len, obs.values())
    )

    summary = dict(

        frames=count,

        source_sha256=source_hash,

        cache=str(tracker.path),

        calibrated_frames=sum(

            r["H_pixel_to_relative_yards"] is not None

            for r in geometry.values()

        ),

        detections=total,

        mapped_observations=mapped,

        mapping_coverage_percent=(

            100 * mapped / max(1, total)

        ),

        runtime_seconds=(

            perf_counter() - start

        ),

        possession="not inferred",

        teams="unverified uniform clusters",

        uniform_cluster_tracks=len(groups),

        note=(

            "Relative coordinates and coverage "

            "are not verified accuracy."

        )

    )

    out.with_suffix(".json").write_text(

        json.dumps(
            summary,
            indent=2
        )

    )

    with out.with_suffix(".csv").open(

        "w",

        newline=""

    ) as f:

        w = csv.writer(f)

        w.writerow([

            "frame",

            "track_id",

            "x_relative_yd",

            "y_relative_yd",

            "uniform_cluster"

        ])

        for n, positions in obs.items():

            for identity, (x, y) in positions.items():

                w.writerow([

                    n,

                    identity,

                    x,

                    y,

                    groups.get(identity, -1)

                ])

    print(
        json.dumps(summary, indent=2)
    )

    print(
        "Video:", out
    )


if __name__ == "__main__":
    main()