
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

from collections import deque

import cv2
import numpy as np

from src.calibration.field_mapper import FieldMapper


class RecoveringFieldMapper(FieldMapper):

    def __init__(self):

        super().__init__()

        self.refs = deque(maxlen=12)

        self.frames = 0
        self.failures = 0
        self.recoveries = 0
        self.fallbacks = 0

        self.was_lost = False
        self.inliers = 0

    def prepare(self, frame, boxes):

        image = cv2.resize(
            frame,
            (960, 540),
            interpolation=cv2.INTER_AREA
        )

        hsv = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV
        )

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        # Identify field colors.

        green = cv2.inRange(
            hsv,
            (23, 30, 35),
            (95, 255, 255)
        )

        white = cv2.inRange(
            hsv,
            (0, 0, 110),
            (179, 110, 255)
        )

        orange = cv2.inRange(
            hsv,
            (0, 95, 80),
            (26, 255, 255)
        )

        # Include both turf and painted end zones.

        colored = cv2.bitwise_or(
            green,
            orange
        )

        near_color = cv2.dilate(
            colored,
            np.ones((13, 13), np.uint8)
        )

        paint = cv2.bitwise_and(
            white,
            near_color
        )

        mask = cv2.dilate(
            paint,
            np.ones((9, 9), np.uint8)
        )

        # Ignore broadcast graphics and black bars.

        mask[:30] = 0
        mask[436:] = 0
        mask[:, :50] = 0
        mask[:, 910:] = 0

        # Exclude moving players from camera estimation.

        for box in boxes.values():

            a, b, c, d = np.rint(
                np.array(box) * .5
            ).astype(int)

            cv2.rectangle(
                mask,
                (a - 5, b - 5),
                (c + 5, d + 5),
                0,
                -1
            )

        return gray, mask

    def estimate(self, ref, gray, mask):

        _, old, oldmask, world = ref

        # Identify useful landmark features.

        pts = cv2.goodFeaturesToTrack(
            old,
            700,
            .008,
            5,
            mask=oldmask
        )

        if pts is None or len(pts) < 12:
            return None

        lk = dict(
            winSize=(31, 31),
            maxLevel=3
        )

        # Forward optical flow.

        nxt, status, err = cv2.calcOpticalFlowPyrLK(
            old,
            gray,
            pts,
            None,
            **lk
        )

        if nxt is None:
            return None

        # Backward consistency check.

        back, back_status, _ = cv2.calcOpticalFlowPyrLK(
            gray,
            old,
            nxt,
            None,
            **lk
        )

        if back is None:
            return None

        p = pts.reshape(-1, 2)
        q = nxt.reshape(-1, 2)

        ok = (
            (status.ravel() == 1)
            & (back_status.ravel() == 1)
            & (err.ravel() < 25)
            & (
                np.linalg.norm(
                    p - back.reshape(-1, 2),
                    axis=1
                ) < 1.0
            )
        )

        p, q = p[ok], q[ok]

        if len(p) < 12:
            return None

        x, y = np.rint(q).astype(int).T

        inside = (
            (x >= 0)
            & (x < 960)
            & (y >= 0)
            & (y < 540)
        )

        p, q = p[inside], q[inside]
        x, y = x[inside], y[inside]

        keep = mask[y, x] > 0

        p, q = p[keep], q[keep]

        if len(p) < 12:
            return None

        # Estimate camera movement using RANSAC.

        M, inliers = cv2.findHomography(
            p,
            q,
            cv2.RANSAC,
            1.8
        )

        if M is None or inliers is None:
            return None

        good = inliers.ravel().astype(bool)

        if good.sum() < 12 or good.mean() < .55:
            return None

        # Reject matches concentrated in a small image region.

        min_area = .022 * 960 * 540

        if cv2.contourArea(
            cv2.convexHull(p[good])
        ) < min_area:

            return None

        if cv2.contourArea(
            cv2.convexHull(q[good])
        ) < min_area:

            return None

        # Reject unrealistic perspective changes.

        corners = np.float32([
            [0, 0],
            [959, 0],
            [959, 539],
            [0, 539]
        ])

        warp = cv2.perspectiveTransform(
            corners[None],
            M
        )[0]

        if not np.isfinite(warp).all():
            return None

        if np.max(abs(warp - corners)) > 230:
            return None

        if not cv2.isContourConvex(
            warp.reshape(-1, 1, 2)
        ):
            return None

        ratio = (
            cv2.contourArea(warp)
            / cv2.contourArea(corners)
        )

        if not (.65 <= ratio <= 1.6):
            return None

        # Convert current image coordinates into field coordinates.

        try:

            newworld = (
                world @ np.linalg.inv(M)
            )

        except np.linalg.LinAlgError:

            return None

        if not np.isfinite(newworld).all():
            return None

        return newworld, int(good.sum())

    def update(self, frame, boxes):

        if frame.shape[:2] != (1080, 1920):

            raise ValueError(
                "Play 03 calibration requires 1920x1080"
            )

        self.frames += 1

        gray, mask = self.prepare(
            frame,
            boxes
        )

        # Initialize the original calibration.

        if self.frames == 1:

            world = self.H @ np.diag([
                2.,
                2.,
                1.
            ])

            self.refs.append(
                (self.frames, gray, mask, world)
            )

            return self.H

        # Try the newest calibrated reference first.
        # Fall back to older references when necessary.

        for ref in reversed(self.refs):

            if self.frames - ref[0] > 12:
                continue

            result = self.estimate(
                ref,
                gray,
                mask
            )

            if result is None:
                continue

            world, self.inliers = result

            if ref[0] != self.frames - 1:
                self.fallbacks += 1

            if self.was_lost:
                self.recoveries += 1

            self.was_lost = False

            self.refs.append(
                (self.frames, gray, mask, world)
            )

            return world @ np.diag([
                .5,
                .5,
                1.
            ])

        # Calibration could not be recovered.

        self.failures += 1
        self.was_lost = True
        self.inliers = 0

        return None