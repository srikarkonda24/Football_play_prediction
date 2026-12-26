
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
import time

from pathlib import Path

import cv2
import numpy as np

from src.calibration.auto_field_geometry import transform

from src.calibration.auto_temporal_calibration import (
    propagate,
    compare_independent,
    grid_coordinates
)


def background_mask(
    frame, H, pixels, boxes, sw, sh
):

    h, w = frame.shape[:2]

    coords = grid_coordinates(
        H,
        pixels
    )

    x = coords[:, :, 0]
    y = coords[:, :, 1]

    mask = (
        np.isfinite(coords).all(axis=2)
        & (y >= .3)
        & (y <= 160 / 3 - .3)
        & (np.abs(x) <= 120)
    ).astype(np.uint8) * 255

    # Exclude common broadcast overlay regions.

    mask[:round(h * .05)] = 0
    mask[round(h * .80):] = 0
    mask[:, :round(w * .035)] = 0
    mask[:, round(w * .965):] = 0

    # Exclude detected people.

    for player in boxes:

        x1, y1, x2, y2 = player["bbox"]

        a = (
            max(0, round(x1 * w / sw) - 8),
            max(0, round(y1 * h / sh) - 8)
        )

        b = (
            min(w - 1, round(x2 * w / sw) + 8),
            min(h - 1, round(y2 * h / sh) + 8)
        )

        cv2.rectangle(
            mask,
            a,
            b,
            0,
            -1
        )

    return mask


def recovery(
    ref,
    frame,
    H,
    pixels,
    ref_boxes,
    boxes,
    sw,
    sh
):

    h, w = frame.shape[:2]

    a = cv2.cvtColor(
        ref,
        cv2.COLOR_BGR2GRAY
    )

    b = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    mask = background_mask(
        ref,
        H,
        pixels,
        ref_boxes,
        sw,
        sh
    )

    # Detect background corners, including
    # painted end-zone patterns.

    p = cv2.goodFeaturesToTrack(
        a,
        450,
        .006,
        8,
        mask=mask
    )

    if p is None or len(p) < 12:

        return None, 0, None

    opts = dict(

        winSize=(31, 31),

        maxLevel=3,

        criteria=(
            cv2.TERM_CRITERIA_EPS
            | cv2.TERM_CRITERIA_COUNT,
            30,
            .01
        )
    )

    q, s, _ = cv2.calcOpticalFlowPyrLK(
        a,
        b,
        p,
        None,
        **opts
    )

    if q is None or s is None:

        return None, 0, None

    back, t, _ = cv2.calcOpticalFlowPyrLK(
        b,
        a,
        q,
        None,
        **opts
    )

    if back is None or t is None:

        return None, 0, None

    p, q, back = [
        v.reshape(-1, 2)
        for v in (p, q, back)
    ]

    keep = (
        (s.ravel() == 1)
        & (t.ravel() == 1)
        & (
            np.linalg.norm(
                p - back,
                axis=1
            ) < 1.25
        )
    )

    keep &= np.isfinite(q).all(axis=1)

    keep &= (
        (q[:, 0] >= 0)
        & (q[:, 0] < w)
        & (q[:, 1] >= 0)
        & (q[:, 1] < h)
    )

    # Reject features that land on moving players.

    for player in boxes:

        x1, y1, x2, y2 = player["bbox"]

        keep &= ~(
            (q[:, 0] >= x1 * w / sw - 8)
            & (q[:, 0] <= x2 * w / sw + 8)
            & (q[:, 1] >= y1 * h / sh - 8)
            & (q[:, 1] <= y2 * h / sh + 8)
        )

    p = p[keep]
    q = q[keep]

    if len(p) < 12:

        return None, 0, None

    G, inliers = cv2.findHomography(
        q,
        p,
        cv2.RANSAC,
        2.0
    )

    if G is None or inliers is None:

        return None, 0, None

    keep = inliers.ravel().astype(bool)

    p = p[keep]
    q = q[keep]

    if (
        len(q) < 12
        or keep.mean() < .65
    ):

        return None, len(q), None

    # Require spatially distributed features.

    if (
        np.ptp(q[:, 0]) < .22 * w
        or np.ptp(q[:, 1]) < .15 * h
    ):

        return None, len(q), None

    hull = cv2.convexHull(
        q.astype(np.float32)
    )

    if cv2.contourArea(hull) < .035 * w * h:

        return None, len(q), None

    error = np.linalg.norm(
        transform(G, q) - p,
        axis=1
    )

    rmse = float(
        np.sqrt(
            np.mean(error ** 2)
        )
    )

    if (
        not np.isfinite(rmse)
        or rmse > 1.8
    ):

        return None, len(q), None

    corners = np.array(
        [
            [.2 * w, .2 * h],
            [.8 * w, .2 * h],
            [.8 * w, .75 * h],
            [.2 * w, .75 * h]
        ]
    )

    warped = transform(
        G,
        corners
    )

    if not np.isfinite(warped).all():

        return None, len(q), None

    edges = np.linalg.norm(
        np.roll(warped, -1, axis=0) - warped,
        axis=1
    )

    original = np.linalg.norm(
        np.roll(corners, -1, axis=0) - corners,
        axis=1
    )

    if (
        np.any(edges / original < .55)
        or np.any(edges / original > 1.8)
    ):

        return None, len(q), None

    new = H @ G

    if (
        not np.isfinite(new).all()
        or np.linalg.norm(new) == 0
    ):

        return None, len(q), None

    return (
        new / np.linalg.norm(new),
        len(q),
        rmse
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "video",
        type=Path
    )

    parser.add_argument(
        "geometry",
        type=Path
    )

    parser.add_argument(
        "--cache",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    cache = json.loads(
        args.cache.read_text()
    )

    source_hash = hashlib.sha256(
        args.video.read_bytes()
    ).hexdigest()

    if (
        source_hash
        != cache["signature"]["video_sha256"]
    ):

        raise ValueError(
            "Cache does not match source video"
        )

    frames = cache["frames"]

    if (
        args.geometry.stem
        != args.video.stem + "_geometry"
    ):

        raise ValueError(
            "Geometry file does not match play name"
        )

    geometry = json.loads(
        args.geometry.read_text()
    )["frames"]

    samples = {
        r["frame"]: r
        for r in geometry
        if r["status"] == "relative_candidate"
    }

    if not samples:

        raise RuntimeError(
            "No automatic anchor"
        )

    anchor = min(samples)

    w = samples[anchor]["analysis_width"]
    h = samples[anchor]["analysis_height"]

    xx, yy = np.meshgrid(
        np.arange(w, dtype=float),
        np.arange(h, dtype=float)
    )

    pixels = np.stack(
        [xx, yy],
        axis=-1
    )

    folder = (
        Path("benchmarks/auto_temporal_calibration_v2")
        / args.video.stem
    )

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    cap = cv2.VideoCapture(
        str(args.video)
    )

    rows = []
    checks = []

    H = None
    ref = None
    last = 0

    fallback_attempts = 0

    start = time.perf_counter()

    try:

        if not cap.isOpened():

            raise RuntimeError(
                "Cannot open video"
            )

        sw = cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )

        sh = cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )

        if min(sw, sh) <= 0:

            raise RuntimeError(
                "Invalid source dimensions"
            )

        for n in range(1, len(frames) + 1):

            ok, frame = cap.read()

            if not ok:

                raise RuntimeError(
                    f"Unexpected end at frame {n}"
                )

            frame = cv2.resize(
                frame,
                (w, h)
            )

            current = None

            inliers = 0

            residual = None

            state = "unmapped"

            if n == anchor:

                current = np.asarray(

                    samples[n][
                        "H_pixel_to_relative_yards"
                    ],

                    float
                )

                state = "automatic_anchor"

            elif H is not None and n - last <= 12:

                # First attempt our original algorithm.

                current, inliers, residual = propagate(
                    ref,
                    frame,
                    H,
                    pixels
                )

                if current is not None:

                    state = "propagated"

                else:

                    # Fall back to other static field features.

                    fallback_attempts += 1

                    current, inliers, residual = recovery(

                        ref,

                        frame,

                        H,

                        pixels,

                        frames[last - 1],

                        frames[n - 1],

                        sw,

                        sh
                    )

                    if current is not None:

                        state = "background_recovered"

            check = None

            if current is not None:

                if n in samples and n != anchor:

                    check = compare_independent(
                        current,
                        samples[n]
                    )

                    if check is not None:

                        checks.append(
                            dict(
                                frame=n,
                                **check
                            )
                        )

                H = current

                ref = frame.copy()

                last = n

            rows.append(
                dict(

                    frame=n,

                    status=state,

                    inliers=inliers,

                    optical_flow_fit_rmse_px=residual,

                    independent_consistency=check,

                    H_pixel_to_relative_yards=(
                        current.tolist()
                        if current is not None
                        else None
                    )
                )
            )

            if n % 30 == 0:

                print(
                    f"Frame {n}: "
                    f"{state}, inliers={inliers}"
                )

    finally:

        cap.release()

    elapsed = time.perf_counter() - start

    mapped = sum(
        r["H_pixel_to_relative_yards"] is not None
        for r in rows
    )

    summary = dict(

        frames=len(rows),

        source_sha256=source_hash,

        automatic_anchor_frame=anchor,

        mapped_frames=mapped,

        availability_percent=(
            100 * mapped / max(1, len(rows))
        ),

        fallback_attempts=fallback_attempts,

        background_recovered_frames=sum(
            r["status"] == "background_recovered"
            for r in rows
        ),

        last_calibrated_frame=last,

        runtime_seconds=elapsed,

        processing_fps=(
            len(rows) / max(elapsed, 1e-9)
        ),

        independent_checks=checks,

        note=(
            "Experimental recovery; availability "
            "and consistency are not verified accuracy."
        )
    )

    output = folder / "temporal_geometry.json"

    output.write_text(
        json.dumps(
            dict(
                summary=summary,
                frames=rows
            ),
            indent=2
        )
    )

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print(f"Output: {output}")


if __name__ == "__main__":

    main()  