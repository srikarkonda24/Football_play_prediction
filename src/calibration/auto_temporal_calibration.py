
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import argparse
import json
import time

from pathlib import Path

import cv2
import numpy as np

from src.calibration.auto_field_geometry import transform


def grid_coordinates(H, pixels):

    q = transform(
        H,
        pixels.reshape(-1, 2)
    )

    return q.reshape(pixels.shape)


def make_feature_mask(frame, H, pixels):

    h, w = frame.shape[:2]

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    turf = cv2.inRange(
        hsv,
        (24, 35, 35),
        (95, 255, 255)
    )

    white = cv2.inRange(
        hsv,
        (0, 0, 135),
        (179, 90, 255)
    )

    near_turf = cv2.dilate(
        turf,
        np.ones((13, 13), np.uint8)
    )

    white = cv2.bitwise_and(
        white,
        near_turf
    )

    q = grid_coordinates(H, pixels)

    x = q[:, :, 0]
    y = q[:, :, 1]

    with np.errstate(invalid="ignore"):

        yard = (
            np.abs(x - 5 * np.rint(x / 5))
            < .25
        )

        hashes = (
            (np.abs(x - np.rint(x)) < .25)
            & (
                (np.abs(y - 20) < .5)
                | (np.abs(y - 100 / 3) < .5)
            )
        )

        valid = (
            np.isfinite(q).all(axis=2)
            & (y >= -.5)
            & (y <= 160 / 3 + .5)
        )

    mask = (
        (yard | hashes) & valid
    ).astype(np.uint8) * 255

    mask = cv2.bitwise_and(
        mask,
        white
    )

    mask = cv2.dilate(
        mask,
        np.ones((9, 9), np.uint8)
    )

    # Ignore extreme image borders and
    # common broadcast overlay regions.

    mask[:round(h * .05)] = 0
    mask[round(h * .80):] = 0
    mask[:, :round(w * .035)] = 0
    mask[:, round(w * .965):] = 0

    return mask


def propagate(ref, frame, H, pixels):

    h, w = frame.shape[:2]

    a = cv2.cvtColor(
        ref,
        cv2.COLOR_BGR2GRAY
    )

    b = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    mask = make_feature_mask(
        ref,
        H,
        pixels
    )

    # Detect stationary field features.

    p = cv2.goodFeaturesToTrack(
        a,
        350,
        .008,
        7,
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

    # Forward optical flow.

    q, s, _ = cv2.calcOpticalFlowPyrLK(
        a,
        b,
        p,
        None,
        **opts
    )

    if q is None:

        return None, 0, None

    # Backward optical flow.

    back, t, _ = cv2.calcOpticalFlowPyrLK(
        b,
        a,
        q,
        None,
        **opts
    )

    if back is None:

        return None, 0, None

    p, q, back = [
        v.reshape(-1, 2)
        for v in (p, q, back)
    ]

    # Reject unreliable feature matches.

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

    p = p[keep]
    q = q[keep]

    if len(p) < 12:

        return None, 0, None

    # Estimate camera transformation using RANSAC.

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

    if len(q) < 12 or keep.mean() < .65:

        return None, len(q), None

    # Features must be spatially distributed.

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

    residual = np.linalg.norm(
        transform(G, q) - p,
        axis=1
    )

    rmse = float(
        np.sqrt(
            np.mean(residual ** 2)
        )
    )

    if (
        not np.isfinite(rmse)
        or rmse > 1.8
    ):

        return None, len(q), None

    # Reject large, implausible projective distortions.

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

    orig = np.linalg.norm(
        np.roll(corners, -1, axis=0) - corners,
        axis=1
    )

    if (
        np.any(edges / orig < .55)
        or np.any(edges / orig > 1.8)
    ):

        return None, len(q), None

    # Preserve the original field coordinate system.

    new = H @ G

    if not np.isfinite(new).all():

        return None, len(q), None

    return (
        new / np.linalg.norm(new),
        len(q),
        rmse
    )


def compare_independent(H, r):

    # Compare against independent geometric detections.

    h = r["analysis_height"]

    pts = []

    for l in r["yard_lines"]:

        b = l["center_x"]
        a = l["slope"]

        for row in r["hash_rows"]:

            m = row["slope"]
            c = row["intercept"]

            x = (
                b + a * (c - h / 2)
            ) / (1 - a * m)

            pts.append(
                [x, m * x + c]
            )

    if not pts:

        return None

    a = transform(
        H,
        pts
    )

    b = transform(
        np.asarray(
            r["H_pixel_to_relative_yards"]
        ),
        pts
    )

    delta = a - b

    if not np.isfinite(delta).all():

        return None

    # Resolve differing relative yard-line origins.

    shift = 5 * round(
        float(np.median(delta[:, 0])) / 5
    )

    delta[:, 0] -= shift

    return dict(

        origin_offset_yards=shift,

        alignment_rmse_yards=float(
            np.sqrt(
                np.mean(
                    np.sum(delta ** 2, axis=1)
                )
            )
        )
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

    args = parser.parse_args()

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
            "No automatic anchor candidate"
        )

    # Automatically select the first valid calibration.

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
        Path("benchmarks/auto_temporal_calibration")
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

    ref = None
    H = None
    last = 0

    checks = []

    start = time.perf_counter()

    try:

        if not cap.isOpened():

            raise RuntimeError(
                "Cannot open video"
            )

        n = 0

        while True:

            ok, frame = cap.read()

            if not ok:

                break

            n += 1

            frame = cv2.resize(
                frame,
                (w, h)
            )

            state = "unmapped"

            inliers = 0
            residual = None
            current = None

            if n == anchor:

                current = np.asarray(

                    samples[n][
                        "H_pixel_to_relative_yards"
                    ],

                    float
                )

                state = "automatic_anchor"

            elif H is not None and n - last <= 12:

                current, inliers, residual = propagate(
                    ref,
                    frame,
                    H,
                    pixels
                )

                if current is not None:

                    state = "propagated"

            check = None

            if current is not None:

                # Later geometry samples are independent
                # consistency checks, not new origins.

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
                    f"Frame {n}: {state}, "
                    f"inliers={inliers}"
                )

    finally:

        cap.release()

    elapsed = (
        time.perf_counter() - start
    )

    mapped = sum(
        r["H_pixel_to_relative_yards"] is not None
        for r in rows
    )

    summary = dict(

        frames=len(rows),

        automatic_anchor_frame=anchor,

        mapped_frames=mapped,

        availability_percent=(
            100 * mapped / max(1, len(rows))
        ),

        runtime_seconds=elapsed,

        processing_fps=(
            len(rows) / max(elapsed, 1e-9)
        ),

        independent_checks=checks,

        note=(
            "Temporal availability and agreement only, "
            "not verified coordinate accuracy. "
            "No reset after lost reference."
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