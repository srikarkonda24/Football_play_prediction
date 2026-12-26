"""
Offline field-geometry experiment using existing candidate JSON.

No per-play landmarks, player IDs or yard numbers supplied
at inference.

Produces provisional relative coordinates, NOT a temporally
aligned map.
"""

import argparse
import json
import time

from pathlib import Path

import numpy as np


def filter_lines(segments, w, h):

    y0 = h / 2
    candidates = []

    for x1, y1, x2, y2 in segments:

        dy = y2 - y1
        dx = x2 - x1

        if abs(dy) < .18 * h or abs(dx) > abs(dy):
            continue

        a = dx / dy
        b = x1 + a * (y0 - y1)

        if not -.15 * w <= b <= 1.15 * w:
            continue

        candidates.append(
            (
                b,
                a,
                min(y1, y2),
                max(y1, y2),
                abs(dy)
            )
        )

    groups = []

    for r in sorted(
        candidates,
        key=lambda z: z[4],
        reverse=True
    ):

        b, a, lo, hi, weight = r

        match = next(
            (
                g for g in groups
                if abs(g[0][0] - b) < .012 * w
                and abs(g[0][1] - a) < .10
            ),
            None
        )

        if match is not None:
            match.append(r)
        else:
            groups.append([r])

    result = []

    for g in groups:

        arr = np.asarray(g)

        b, a = np.average(
            arr[:, :2],
            axis=0,
            weights=arr[:, 4]
        )

        # Require sufficient vertical coverage.
        seen = np.zeros(h, bool)

        for lo, hi in arr[:, 2:4].astype(int):

            seen[max(0, lo):min(h, hi + 1)] = 1

        if seen.sum() < .22 * h:
            continue

        result.append(
            (
                float(b),
                float(a),
                int(seen.sum())
            )
        )

    return sorted(result)


def rows_detect(hashes, lines, w, h):

    pts = []

    for item in hashes:

        x, y = item["center"]
        _, _, bw, bh = item["bbox"]

        if not (
            2 <= bw <= .035 * w
            and 2 <= bh <= .065 * h
        ):
            continue

        if bw > 1.7 * bh:
            continue

        if any(
            abs(x - (b + a * (y - h / 2))) < .009 * w
            for b, a, s in lines
        ):
            continue

        pts.append((x, y))

    pts = np.array(pts)

    outs = []

    for _ in range(4):

        if len(pts) < 6:
            break

        x, y = pts.T

        i, j = np.triu_indices(
            len(x),
            1
        )

        dx = x[j] - x[i]
        dy = y[j] - y[i]

        sel = (
            (abs(dx) > .3 * w)
            & (abs(dy) < .25 * abs(dx))
        )

        i = i[sel]
        j = j[sel]

        if not len(i):
            break

        a = (y[j] - y[i]) / (x[j] - x[i])
        b = y[i] - a * x[i]

        masks = (
            abs(
                y[None, :]
                - (a[:, None] * x + b[:, None])
            )
            <= .008 * h
        )

        # Prefer widely distributed markings rather
        # than clusters of logos or players.
        bins = np.minimum(
            23,
            (x / w * 24).astype(int)
        )

        counts = np.zeros(
            len(a),
            int
        )

        for k in np.unique(bins):

            counts += masks[
                :, bins == k
            ].any(axis=1)

        best = np.argmax(counts)
        mask = masks[best]

        if (
            counts[best] < 6
            or np.ptp(x[mask]) < .35 * w
        ):
            break

        aa, bb = np.polyfit(
            x[mask],
            y[mask],
            1
        )

        mask = abs(
            y - (aa * x + bb)
        ) <= .012 * h

        outs.append(
            (
                float(aa),
                float(bb),
                int(mask.sum()),
                int(counts[best]),
                float(np.ptp(x[mask])),
                pts[mask].copy()
            )
        )

        pts = pts[~mask]

    return outs


def grid(L, w, h):

    if len(L) < 3:
        return []

    arr = np.array(L)
    b, a, s = arr.T

    best = None

    for i in range(len(b)):

        for j in range(i + 1, len(b)):

            for k in (1, 2, 3):

                step = (b[j] - b[i]) / k

                if not .035 * w <= step <= .5 * w:
                    continue

                ind = np.rint(
                    (b - b[i]) / step
                ).astype(int)

                err = abs(
                    b - (b[i] + step * ind)
                )

                slope = (
                    (a[j] - a[i])
                    / (b[j] - b[i])
                )

                mask = (
                    err <= max(5, .075 * step)
                ) & (
                    abs(
                        a - (
                            a[i]
                            + slope * (b - b[i])
                        )
                    ) < .085
                )

                pick = {}

                for l in np.flatnonzero(mask):

                    t = ind[l]

                    quality = (
                        s[l] / h
                        - err[l]
                        / max(5, .075 * step)
                        * .3
                    )

                    if (
                        t not in pick
                        or quality > pick[t][0]
                    ):

                        pick[t] = (quality, l)

                if len(pick) < 3:
                    continue

                ids = sorted(pick)

                selected = [
                    pick[t][1]
                    for t in ids
                ]

                holes = (
                    ids[-1]
                    - ids[0]
                    + 1
                    - len(ids)
                )

                score = (
                    len(ids)
                    - .9 * holes
                    + .25 * sum(s[selected] / h)
                )

                if best is None or score > best[0]:

                    best = (
                        score,
                        [
                            (int(ids[k]), L[l])
                            for k, l in enumerate(selected)
                        ],
                        step
                    )

    return best


def transform(H, points):

    points = np.asarray(points).reshape(-1, 2)

    q = np.c_[
        points,
        np.ones(len(points))
    ] @ H.T

    with np.errstate(
        divide="ignore",
        invalid="ignore"
    ):

        return q[:, :2] / q[:, 2, None]


def fit_homography(src, dst):

    """
    Normalized Direct Linear Transform (DLT).

    Maps image coordinates to provisional field coordinates.
    """

    def normalize(p):

        center = p.mean(axis=0)

        scale = np.sqrt(2) / np.mean(
            np.linalg.norm(
                p - center,
                axis=1
            )
        )

        T = np.array(
            [
                [scale, 0, -scale * center[0]],
                [0, scale, -scale * center[1]],
                [0, 0, 1]
            ]
        )

        return transform(T, p), T

    a, A = normalize(
        np.asarray(src, float)
    )

    b, B = normalize(
        np.asarray(dst, float)
    )

    rows = []

    for (x, y), (u, v) in zip(a, b):

        rows.extend(
            [
                [
                    -x, -y, -1,
                    0, 0, 0,
                    u * x, u * y, u
                ],
                [
                    0, 0, 0,
                    -x, -y, -1,
                    v * x, v * y, v
                ]
            ]
        )

    _, _, vh = np.linalg.svd(rows)

    H = (
        np.linalg.inv(B)
        @ vh[-1].reshape(3, 3)
        @ A
    )

    return H / np.linalg.norm(H)


def intersection(line, row, h):

    b, a, _ = line
    m, c = row[:2]

    x = (
        b + a * (c - h / 2)
    ) / (1 - a * m)

    return [
        x,
        m * x + c
    ]


def evaluate_frame(record):

    w = record["analysis_width"]
    h = record["analysis_height"]

    L = filter_lines(
        record["line_segment_candidates"],
        w,
        h
    )

    G = grid(
        L,
        w,
        h
    )

    result = dict(
        frame=record["frame"],
        analysis_width=w,
        analysis_height=h,
        merged_line_count=len(L),
        yard_lines=[],
        hash_rows=[],
        status="no_grid",
        H_pixel_to_relative_yards=None
    )

    if not G:
        return result

    _, selected, step = G

    result["yard_lines"] = [
        dict(
            index=i,
            center_x=b,
            slope=a,
            support_px=s
        )
        for i, (b, a, s) in selected
    ]

    result["status"] = "grid_only"

    R = rows_detect(
        record["small_marking_candidates"],
        [l for _, l in selected],
        w,
        h
    )

    # Hash marks should be discontinuous.
    # Reject candidate rows resembling continuous sidelines.
    def continuous_row(row):

        covered = np.zeros(
            w,
            dtype=bool
        )

        m, c = row[:2]

        for x1, y1, x2, y2 in (
            record["line_segment_candidates"]
        ):

            if abs(x2 - x1) < .08 * w:
                continue

            if max(
                abs(y1 - m * x1 - c),
                abs(y2 - m * x2 - c)
            ) > .026 * h:

                continue

            lo, hi = sorted(
                (round(x1), round(x2))
            )

            covered[
                max(0, lo):min(w, hi + 1)
            ] = True

        return covered.mean() > .42

    best = None

    if len(selected) < 4:
        return result

    for i, r in enumerate(R):

        for s in R[i + 1:]:

            top, bottom = sorted(
                (r, s),
                key=lambda t: (
                    t[0] * w / 2 + t[1]
                )
            )

            yt, yb = [
                t[0] * w / 2 + t[1]
                for t in (top, bottom)
            ]

            if not (
                .10 * h < yt < yb < .85 * h
                and .12 * h < yb - yt < .43 * h
            ):
                continue

            if (
                continuous_row(top)
                or continuous_row(bottom)
            ):
                continue

            if (
                min(top[3], bottom[3]) < 8
                or abs(top[0] - bottom[0]) > .10
            ):
                continue

            src = []
            dst = []

            # Standard college football hash-mark geometry.
            # These are field dimensions, not manually
            # supplied image coordinates.
            for row, Y in (
                (top, 20.),
                (bottom, 100 / 3)
            ):

                for index, line in selected:

                    src.append(
                        intersection(
                            line,
                            row,
                            h
                        )
                    )

                    dst.append(
                        [
                            5. * (
                                index
                                - selected[0][0]
                            ),
                            Y
                        ]
                    )

            try:

                H = fit_homography(
                    src,
                    dst
                )

                predicted = transform(
                    H,
                    src
                )

                errors = np.linalg.norm(
                    predicted - np.asarray(dst),
                    axis=1
                )

                if (
                    not np.isfinite(errors).all()
                    or np.max(errors) > .6
                ):
                    continue

                checks = []

                for row, Y in (
                    (top, 20.),
                    (bottom, 100 / 3)
                ):

                    q = transform(
                        H,
                        row[5]
                    )

                    q = q[
                        np.isfinite(q).all(axis=1)
                    ]

                    q = q[
                        (q[:, 0] >= -1)
                        & (q[:, 0] <= dst[-1][0] + 1)
                    ]

                    if len(q) < 8:
                        break

                    dx = np.abs(
                        q[:, 0] - np.rint(q[:, 0])
                    )

                    good = (
                        (dx < .23)
                        & (np.abs(q[:, 1] - Y) < .65)
                    )

                    unique = len(
                        np.unique(
                            np.rint(q[good, 0])
                        )
                    )

                    ratio = float(good.mean())

                    checks.append(
                        (
                            unique,
                            ratio,
                            float(np.median(dx))
                        )
                    )

                if (
                    len(checks) != 2
                    or min(c[0] for c in checks) < 6
                    or min(c[1] for c in checks) < .55
                ):
                    continue

                score = (
                    sum(c[0] * c[1] for c in checks)
                    - 10 * float(errors.mean())
                )

                if best is None or score > best[0]:

                    best = (
                        score,
                        H,
                        top,
                        bottom,
                        checks,
                        errors
                    )

            except (
                ValueError,
                np.linalg.LinAlgError,
                FloatingPointError
            ):

                continue

    if best is None:
        return result

    _, H, top, bottom, checks, errors = best

    result.update(
        status="relative_candidate",

        H_pixel_to_relative_yards=H.tolist(),

        intersection_fit_rmse_yards=float(
            np.sqrt(
                np.mean(errors ** 2)
            )
        ),

        hash_rows=[
            dict(
                slope=r[0],
                intercept=r[1],
                unique_aligned_marks=c[0],
                aligned_fraction=c[1],
                median_x_residual_yards=c[2]
            )
            for r, c in zip(
                (top, bottom),
                checks
            )
        ]
    )

    # The horizontal origin is arbitrary.
    # Direction of play is not yet identified.
    return result


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "candidates",
        type=Path,
        nargs="+"
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "data/processed/field_geometry"
        )
    )

    args = parser.parse_args()

    args.out.mkdir(
        parents=True,
        exist_ok=True
    )

    for path in args.candidates:

        source = json.loads(
            path.read_text()
        )

        start = time.perf_counter()

        results = [
            evaluate_frame(r)
            for r in source
        ]

        elapsed = (
            time.perf_counter() - start
        )

        summary = dict(

            source=str(path),

            sampled_frames=len(results),

            grid_frames=sum(
                bool(r["yard_lines"])
                for r in results
            ),

            relative_candidate_frames=sum(
                r["status"] == "relative_candidate"
                for r in results
            ),

            elapsed_seconds=elapsed,

            mean_ms=(
                1000 * elapsed
                / max(len(results), 1)
            ),

            note=(
                "Geometric fit only; not ground-truth "
                "error or verified yard spacing. "
                "Each frame has its own arbitrary x origin."
            )
        )

        tag = (
            path.parent.name
            if path.stem == "candidates"
            and path.parent.name
            else path.stem
        )

        output = args.out / (
            tag + "_geometry.json"
        )

        output.write_text(
            json.dumps(
                {
                    "summary": summary,
                    "frames": results
                },
                indent=2
            )
        )

        print(
            json.dumps(
                summary,
                indent=2
            )
        )

        # Generate diagnostic overlays.
        try:

            import cv2

        except ImportError:

            cv2 = None

        if cv2 is not None:

            for r in results:

                original = path.parent / (
                    f"frame_{r['frame']:04d}_original.png"
                )

                if not original.exists():
                    continue

                im = cv2.imread(
                    str(original)
                )

                if im is None:
                    continue

                h, w = im.shape[:2]

                for line in r["yard_lines"]:

                    b = line["center_x"]
                    a = line["slope"]

                    cv2.line(
                        im,
                        (
                            round(b - a * h / 2),
                            0
                        ),
                        (
                            round(b + a * h / 2),
                            h - 1
                        ),
                        (255, 210, 0),
                        2
                    )

                for row in r["hash_rows"]:

                    a = row["slope"]
                    b = row["intercept"]

                    cv2.line(
                        im,
                        (0, round(b)),
                        (
                            w - 1,
                            round(a * (w - 1) + b)
                        ),
                        (0, 200, 255),
                        2
                    )

                cv2.putText(
                    im,
                    r["status"],
                    (35, h - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    .65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                cv2.imwrite(
                    str(
                        args.out / (
                            f"{tag}_frame_"
                            f"{r['frame']:04d}.png"
                        )
                    ),
                    im
                )

        for r in results:

            print(
                f"Frame {r['frame']:4}: "
                f"{r['status']:20} | "
                f"{len(r['yard_lines'])} "
                f"yard-line candidates"
            )


if __name__ == "__main__":

    main()