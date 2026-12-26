import cv2
import numpy as np


class FieldMapper:

    def __init__(self):

        # Known field landmarks in the original frame.
        pixels = np.float64([
            [132, 394],
            [180, 714],
            [453, 375],
            [548, 693],
            [763, 361],
            [1059, 344]
        ])

        # Corresponding real-world field coordinates in yards.
        #
        # X = distance from the goal line
        # Y = distance from the far sideline

        yards = np.float64([
            [20, 20],
            [20, 100 / 3],
            [15, 20],
            [15, 100 / 3],
            [10, 20],
            [5, 20]
        ])

        self.H, _ = cv2.findHomography(
            pixels,
            yards,
            0
        )

        if self.H is None:
            raise ValueError("Field calibration failed")

    def current_mapping(self, field, shape):

        h, w = shape[:2]

        # Stop mapping if camera tracking loses
        # its connection to the original frame.

        if field.segment != 0 or (w, h) != (1920, 1080):
            return None

        # Convert between original video resolution
        # and FieldTracker's analysis resolution.

        S = np.diag([
            960 / w,
            round(h * 960 / w) / h,
            1.0
        ])

        try:

            H = (
                self.H
                @ np.linalg.inv(S)
                @ np.linalg.inv(field.transform)
                @ S
            )

        except np.linalg.LinAlgError:

            return None

        return H if np.isfinite(H).all() else None

    def project(self, H, position):

        if H is None:
            return None

        p = H @ [
            position[0],
            position[1],
            1
        ]

        if not np.isfinite(p).all() or abs(p[2]) < 1e-8:
            return None

        x, y = p[:2] / p[2]

        # Reject coordinates outside physical field bounds.

        if not (-10 <= x <= 100 and 0 <= y <= 160 / 3):
            return None

        return float(x), float(y)