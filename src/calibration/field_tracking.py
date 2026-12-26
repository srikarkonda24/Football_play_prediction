# Purpose: Estimate field boundaries, compensate for
# camera movement, and maintain player trajectories.
#
# Algorithms:
# - HSV color segmentation
# - Vertical stripe detection
# - Lucas-Kanade optical flow
# - RANSAC homography estimation
#
# Team and referee classification are now handled
# by roster.py.

from collections import deque

import cv2
import numpy as np


# ============================================================
# REFEREE FEATURE DETECTION
# ============================================================

def referee(crop):
    """
    Examine a person's uniform for referee characteristics.

    This function provides classification evidence.
    The final classification is handled by roster.py.
    """

    h, w = crop.shape[:2]

    # Ignore crops that are too small to classify.
    if h < 30 or w < 10:
        return None

    hsv = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2HSV
    )

    saturation = hsv[:, :, 1]
    brightness = hsv[:, :, 2]

    # Examine lower body for dark pants.
    legs = np.s_[
        int(0.53 * h):int(0.87 * h),
        w // 5:w - w // 5
    ]

    dark_ratio = (
        brightness[legs] < 100
    ).mean()

    if dark_ratio < 0.22:
        return False

    # Examine upper body.
    chest = np.s_[
        int(0.19 * h):int(0.47 * h),
        w // 6:w - w // 6
    ]

    gray = cv2.cvtColor(
        crop[chest],
        cv2.COLOR_BGR2GRAY
    )

    # Check for low-saturation colors.
    neutral_ratio = (
        saturation[chest] < 90
    ).mean()

    # Check for white jersey regions.
    white_ratio = (
        gray > 153
    ).mean()

    if neutral_ratio < 0.38 or white_ratio < 0.07:
        return False

    # Detect alternating black and white stripes.
    differences = np.diff(
        gray.astype(float),
        axis=1
    )

    hits = 0

    for row in differences:

        signs = np.sign(
            row[np.abs(row) > 18]
        )

        if np.count_nonzero(np.diff(signs)) >= 2:
            hits += 1

    return hits >= 0.22 * len(gray)


# ============================================================
# FIELD BOUNDARY DETECTION
# ============================================================

def boundaries(turf):
    """
    Estimate upper and lower sidelines using the
    distribution of green turf pixels.

    Boundaries are used for visualization and camera
    feature selection, not player exclusion.
    """

    h, w = turf.shape

    samples = []

    # Divide the image into vertical sections.
    for x in range(w // 20, w - w // 20, w // 12):

        density = turf[
            :, x:x + w // 12
        ].mean(axis=1)

        # Smooth turf density.
        smoothed = np.convolve(
            density,
            np.ones(5) / 5,
            "same"
        )

        rows = np.flatnonzero(
            smoothed > 0.55
        )

        if len(rows) < h * 0.16:
            continue

        # Find the largest continuous turf region.
        gaps = np.where(
            np.diff(rows) > h * 0.075
        )[0] + 1

        band = max(
            np.split(rows, gaps),
            key=len
        )

        samples.append((
            x + w // 24,
            band[0],
            band[-1]
        ))

    # Require sufficient evidence.
    if len(samples) < 5:
        return None

    x, top, bottom = np.array(samples).T

    def fit(y):

        points = np.float32(
            np.c_[x, y]
        )

        a, b, c, d = cv2.fitLine(
            points,
            cv2.DIST_L1,
            0,
            0.01,
            0.01
        ).ravel()

        # Avoid division by zero.
        if abs(a) < 1e-8:
            return None

        slope = b / a
        intercept = d - c * slope

        return np.array([
            slope,
            intercept
        ])

    # Fit upper and lower boundary lines.
    top_line = fit(top)
    bottom_line = fit(bottom)

    if top_line is None or bottom_line is None:
        return None

    lines = np.array([
        top_line,
        bottom_line
    ])

    # Reject unrealistic boundary slopes.
    if np.max(abs(lines[:, 0])) > 0.4:
        return None

    # Reject unrealistically narrow fields.
    edge_positions = lines @ [
        [0, w],
        [1, 1]
    ]

    if np.min(
        np.diff(edge_positions, axis=0)
    ) < 0.18 * h:
        return None

    return lines


# ============================================================
# CAMERA MOTION ESTIMATION
# ============================================================

def motion(old, new, mask, valid):
    """
    Estimate camera movement using stationary
    features near field markings.
    """

    # Find distinctive points on the field.
    pts = cv2.goodFeaturesToTrack(
        old,
        maxCorners=500,
        qualityLevel=0.008,
        minDistance=6,
        mask=mask
    )

    if pts is None or len(pts) < 12:
        return None

    # Track field features into the next frame.
    nxt, status, err = cv2.calcOpticalFlowPyrLK(
        old,
        new,
        pts,
        None,
        winSize=(21, 21),
        maxLevel=3
    )

    if nxt is None or status is None or err is None:
        return None

    # Remove unreliable feature matches.
    ok = (
        (status.ravel() == 1)
        & (err.ravel() < 22)
    )

    p = pts[ok, 0]
    q = nxt[ok, 0]

    h, w = old.shape

    x, y = np.rint(q).astype(int).T

    # Keep features near valid field markings.
    keep = valid[
        y.clip(0, h - 1),
        x.clip(0, w - 1)
    ] > 0

    p = p[keep]
    q = q[keep]

    if len(p) < 12:
        return None

    # Estimate perspective transformation.
    matrix, inliers = cv2.findHomography(
        p,
        q,
        cv2.RANSAC,
        2
    )

    if matrix is None or inliers is None:
        return None

    # Reject invalid transformations.
    if not np.isfinite(matrix).all():
        return None

    if abs(np.linalg.det(matrix)) < 1e-8:
        return None

    # Require enough reliable matches.
    if inliers.sum() < 12:
        return None

    if inliers.mean() < 0.5:
        return None

    good = p[inliers.ravel() == 1]

    # Ensure features are spread across the field.
    area = cv2.contourArea(
        cv2.convexHull(good)
    )

    if area < 0.06 * w * h:
        return None

    # Reject unrealistic camera jumps.
    corners = np.float32([
        [0, 0],
        [0, h],
        [w, h],
        [w, 0]
    ])

    warped = cv2.perspectiveTransform(
        corners[None],
        matrix
    )[0]

    if np.max(abs(warped - corners)) > 0.14 * w:
        return None

    return matrix


# ============================================================
# FIELD TRACKER
# ============================================================

class FieldTracker:

    def __init__(self, history=45):

        self.history = history

        # Previous frame information.
        self.prev = None
        self.mask = None

        # Player movement histories.
        self.paths = {}

        # Track inactivity counters.
        self.age = {}

        # Camera transformation reset counter.
        self.segment = 0

        # Initial identity homography.
        self.transform = np.eye(3)

        # Detected field boundaries.
        self.lines = None

    def update(self, frame, boxes):
        """
        Process camera motion and player trajectories.

        All valid tracked people are returned for
        classification by roster.py.
        """

        H, W = frame.shape[:2]

        # Downscale for faster processing.
        w = 960
        h = round(H * 960 / W)

        scale = np.array([
            w / W,
            h / H
        ])

        small = cv2.resize(
            frame,
            (w, h),
            interpolation=cv2.INTER_AREA
        )

        gray = cv2.cvtColor(
            small,
            cv2.COLOR_BGR2GRAY
        )

        hsv = cv2.cvtColor(
            small,
            cv2.COLOR_BGR2HSV
        )

        # ----------------------------------------------------
        # Detect green turf.
        # ----------------------------------------------------

        turf = cv2.inRange(
            hsv,
            (24, 42, 38),
            (93, 255, 255)
        )

        lines = boundaries(turf > 0)

        self.lines = None

        # Convert boundaries to original resolution.
        if lines is not None:

            self.lines = lines * [
                scale[0] / scale[1],
                1 / scale[1]
            ]

        # ----------------------------------------------------
        # Detect white field markings.
        # ----------------------------------------------------

        paint = cv2.inRange(
            hsv,
            (0, 0, 145),
            (179, 90, 255)
        )

        valid = cv2.dilate(
            paint,
            np.ones((9, 9), np.uint8)
        )

        # Keep white features near green turf.
        valid[turf == 0] = 0

        valid = cv2.dilate(
            valid,
            np.ones((7, 7), np.uint8)
        )

        # Use estimated boundaries for camera feature
        # selection only.
        if lines is not None:

            top, bottom = lines @ np.vstack((
                np.arange(w),
                np.ones(w)
            ))

            rows = np.arange(h)[:, None]

            valid[
                (rows < top + 3)
                | (rows > bottom - 3)
            ] = 0

        # ----------------------------------------------------
        # Remove moving people from camera estimation.
        # ----------------------------------------------------

        clean = {}

        for track_id, box in boxes.items():

            x, y, r, b = np.rint(
                box
            ).astype(int).clip(
                0,
                [W, H, W, H]
            )

            # Ignore invalid bounding boxes.
            if x >= r or y >= b:
                continue

            clean[track_id] = (x, y, r, b)

            # Convert bounding boxes to analysis resolution.
            a, c, d, e = np.rint(
                np.array(clean[track_id])
                * np.tile(scale, 2)
            ).astype(int)

            # Exclude people from optical flow estimation.
            cv2.rectangle(
                valid,
                (a - 4, c - 4),
                (d + 4, e + 4),
                0,
                -1
            )

        # ----------------------------------------------------
        # Estimate and compensate for camera movement.
        # ----------------------------------------------------

        if self.prev is not None:

            matrix = motion(
                self.prev,
                gray,
                self.mask,
                valid
            )

            if matrix is None:

                # Reset unreliable movement histories.
                self.segment += 1

                self.paths.clear()

                self.transform = np.eye(3)

            else:

                # Accumulate camera transformations.
                self.transform = (
                    matrix @ self.transform
                )

        # Store current frame for next iteration.
        self.prev = gray
        self.mask = valid

        # ----------------------------------------------------
        # Calculate inverse camera transformation.
        # ----------------------------------------------------

        try:

            inverse = np.linalg.inv(
                self.transform
            )

        except np.linalg.LinAlgError:

            self.segment += 1

            self.paths.clear()

            self.transform = np.eye(3)

            inverse = np.eye(3)

        output = {}

        # ----------------------------------------------------
        # Remove expired player tracks.
        # ----------------------------------------------------

        for track_id in list(self.age):

            self.age[track_id] += 1

            if self.age[track_id] > 15:

                self.age.pop(track_id)

                self.paths.pop(
                    track_id,
                    None
                )

        # ----------------------------------------------------
        # Process individual tracked people.
        # ----------------------------------------------------

        for track_id, (x, y, r, b) in clean.items():

            self.age[track_id] = 0

            # Estimated horizontal foot position.
            mid = (x + r) / 2

            # All valid tracks are preserved.
            #
            # Sideline exclusion is temporarily disabled.
            # Referee classification is handled by roster.py.
            # Team classification is handled by roster.py.

            # ------------------------------------------------
            # Convert foot positions to reference coordinates.
            # ------------------------------------------------

            point = inverse @ [
                mid * scale[0],
                b * scale[1],
                1
            ]

            # Handle invalid perspective coordinates.
            if (
                not np.isfinite(point).all()
                or abs(point[2]) < 1e-8
            ):

                foot = np.array(
                    [[round(mid), b]],
                    dtype=np.int32
                )

                output[track_id] = (
                    (x, y, r, b),
                    foot
                )

                continue

            # ------------------------------------------------
            # Maintain player movement history.
            # ------------------------------------------------

            path = self.paths.setdefault(
                track_id,
                deque(maxlen=self.history)
            )

            path.append(
                point[:2] / point[2]
            )

            # ------------------------------------------------
            # Project historical positions into camera view.
            # ------------------------------------------------

            trail = cv2.perspectiveTransform(
                np.array(path)[None],
                self.transform
            )[0]

            # Convert back to original video resolution.
            corrected_trail = np.rint(
                trail / scale
            ).astype(np.int32)

            output[track_id] = (
                (x, y, r, b),
                corrected_trail
            )

        return output