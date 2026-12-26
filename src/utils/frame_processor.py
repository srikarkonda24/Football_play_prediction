
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

# Purpose: Process football footage using pre-snap
# roster initialization and persistent team identities.

import cv2

from src.tracking.player_tracker import PlayerTracker
from src.calibration.field_tracking import FieldTracker
from src.classification.roster import Roster


class FrameProcessor:

    def __init__(self, debug=True):

        self.tracker = PlayerTracker()

        self.field = FieldTracker(history=45)

        self.roster = Roster()

        self.debug = debug

        self.players = []

    def process_frame(self, frame, frame_number):

        # ----------------------------------------------------
        # Detect and track people.
        # ----------------------------------------------------

        detections = self.tracker.track(frame)

        boxes = {
            player["track_id"]: player["bbox"]
            for player in detections
        }

        # ----------------------------------------------------
        # Camera motion compensation.
        # ----------------------------------------------------

        visible = self.field.update(
            frame,
            boxes
        )

        # ----------------------------------------------------
        # Pre-snap roster and team classification.
        # ----------------------------------------------------

        classifications = self.roster.classify(
            frame,
            visible
        )

        self.players = []

        for player in detections:

            track_id = player["track_id"]

            if track_id not in visible:
                continue

            if track_id in self.roster.refs:
                continue

            player["team"] = classifications.get(
                track_id,
                -1
            )

            self.players.append(player)

        # ----------------------------------------------------
        # Draw estimated field boundaries.
        # Visualization only.
        # ----------------------------------------------------

        if self.debug and self.field.lines is not None:

            right = frame.shape[1] - 1

            for slope, intercept in self.field.lines:

                cv2.line(
                    frame,
                    (0, round(intercept)),
                    (
                        right,
                        round(slope * right + intercept)
                    ),
                    (255, 255, 0),
                    2
                )

        # ----------------------------------------------------
        # Classification counters.
        # ----------------------------------------------------

        team_a_count = 0
        team_b_count = 0
        unknown_count = 0
        referee_count = 0

        # ----------------------------------------------------
        # Draw every tracked person.
        # ----------------------------------------------------

        for track_id, (box, trail) in visible.items():

            x1, y1, x2, y2 = map(int, box)

            team = classifications.get(
                track_id,
                -1
            )

            if track_id in self.roster.refs:

                referee_count += 1

                if not self.debug:
                    continue

                color = (0, 255, 255)

                label = f"REF-{track_id}"

            elif team == 0:

                team_a_count += 1

                color = (0, 0, 255)

                label = f"A-{track_id}"

            elif team == 1:

                team_b_count += 1

                color = (255, 0, 0)

                label = f"B-{track_id}"

            else:

                unknown_count += 1

                color = (255, 255, 255)

                label = f"?-{track_id}"

            # Draw trajectories for classified teams.
            if team in (0, 1) and len(trail) > 1:

                cv2.polylines(
                    frame,
                    [trail],
                    False,
                    color,
                    3
                )

            # Draw bounding box.
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # Draw team and player ID.
            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            # Draw estimated foot position.
            cv2.circle(
                frame,
                tuple(map(int, trail[-1])),
                5,
                color,
                -1
            )

        # ----------------------------------------------------
        # Determine current initialization status.
        # ----------------------------------------------------

        if frame_number < self.roster.initialization_frames:

            status = "INITIALIZING ROSTER"

        elif self.roster.centers is None:

            status = "INITIALIZATION FAILED"

        else:

            status = "TRACKING"

        # ----------------------------------------------------
        # Display debugging statistics.
        # ----------------------------------------------------

        labels = [
            f"Frame: {frame_number}",
            f"Status: {status}",
            f"Team A: {team_a_count}/11",
            f"Team B: {team_b_count}/11",
            f"Unknown: {unknown_count}",
            f"Referees: {referee_count}"
        ]

        if self.debug:

            labels.append(
                f"Raw tracks: {len(boxes)}"
            )

            labels.append(
                f"Locked IDs: {len(self.roster.locked)}"
            )

            labels.append(
                f"Camera resets: {self.field.segment}"
            )

        for index, label in enumerate(labels):

            cv2.putText(
                frame,
                label,
                (30, 35 + 35 * index),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2
            )

        return frame