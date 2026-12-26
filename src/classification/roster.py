
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

# Purpose: Establish pre-snap team assignments
# using multiple observations of each player.
#
# Algorithm:
# 1. Collect uniform features for 15 frames.
# 2. Calculate median uniform colors.
# 3. Identify likely referees.
# 4. Train K-means on remaining observations.
# 5. Apply team capacity constraints.
# 6. Preserve initial team assignments.

from collections import defaultdict, deque

import numpy as np

from sklearn.cluster import KMeans

from src.classification.team_classifier import TeamClassifier
from src.calibration.field_tracking import referee


class Roster(TeamClassifier):

    def __init__(self):

        super().__init__()

        # Current frame number.
        self.frame = 0

        # Number of initialization frames.
        self.initialization_frames = 15

        # Maximum players assigned to each team.
        self.max_players = 11

        # Store recent uniform observations.
        self.history = defaultdict(
            lambda: deque(maxlen=15)
        )

        # Confident initial team assignments.
        self.locked = {}

        # Current referee candidates.
        self.refs = {}

        # Learned team uniform centers.
        self.centers = None

    def classify(self, frame, visible):

        self.frame += 1

        self.refs.clear()

        features = {}

        # ----------------------------------------------------
        # Collect uniform features.
        # ----------------------------------------------------

        for track_id, (box, trail) in visible.items():

            x, y, r, b = map(int, box)

            crop = frame[y:b, x:r]

            feature = self.extract_features(
                frame,
                box
            )

            if feature is None:
                continue

            # Examine lower body.
            legs = crop[
                int(0.53 * len(crop)):
                int(0.85 * len(crop))
            ]

            # Require substantial dark clothing.
            dark_ratio = (
                legs.max(axis=2) < 100
            ).mean()

            # Combine dark pants and stripe evidence.
            striped = (
                dark_ratio > 0.32
                and bool(referee(crop))
            )

            self.history[track_id].append(
                (feature, striped)
            )

        # ----------------------------------------------------
        # Combine observations across frames.
        # ----------------------------------------------------

        for track_id in list(self.history):

            samples = self.history[track_id]

            # Require multiple observations.
            if len(samples) < 3:
                continue

            referee_votes = sum(
                stripe for _, stripe in samples
            )

            # Conservative referee classification.
            if referee_votes >= 0.75 * len(samples):

                if (
                    track_id in visible
                    and track_id not in self.locked
                ):

                    self.refs[track_id] = (
                        visible[track_id][0]
                    )

                continue

            # Median reduces the effect of noisy crops.
            features[track_id] = np.median(
                [
                    feature
                    for feature, _ in samples
                ],
                axis=0
            )

        # ----------------------------------------------------
        # Initialize teams at frame 15.
        # ----------------------------------------------------

        if self.frame == self.initialization_frames:

            if len(features) >= 6:

                model = KMeans(
                    n_clusters=2,
                    n_init=10,
                    random_state=42
                )

                training_data = np.array(
                    list(features.values())
                )

                labels = model.fit_predict(
                    training_data
                )

                counts = np.bincount(
                    labels,
                    minlength=2
                )

                # Reject extremely unbalanced clusters.
                if counts.min() >= 3:

                    self.centers = (
                        model.cluster_centers_
                    )

                    self.model = model

                    print(
                        "\n--- Roster Initialization ---"
                    )

                    print(
                        f"Training samples: {len(features)}"
                    )

                    print(
                        f"Team A cluster: {counts[0]}"
                    )

                    print(
                        f"Team B cluster: {counts[1]}"
                    )

            if self.centers is None:

                print(
                    "Roster initialization failed. "
                    "Check opening frames."
                )

        # ----------------------------------------------------
        # Default uncertain classification.
        # ----------------------------------------------------

        result = {
            track_id: -1
            for track_id in visible
        }

        # Continue collecting initialization data.
        if self.centers is None:
            return result

        # ----------------------------------------------------
        # Calculate team similarity.
        # ----------------------------------------------------

        candidates = []

        for track_id, feature in features.items():

            if track_id not in visible:
                continue

            if track_id in self.locked:
                continue

            distances = np.linalg.norm(
                self.centers - feature,
                axis=1
            )

            team = int(distances.argmin())

            nearest = distances[team]

            farthest = distances[1 - team]

            # Require a clear difference between teams.
            if nearest < 0.75 * farthest:

                confidence_ratio = (
                    nearest / farthest
                )

                candidates.append((
                    confidence_ratio,
                    team,
                    track_id
                ))

        # ----------------------------------------------------
        # Maintain existing roster assignments.
        # ----------------------------------------------------

        counts = [0, 0]

        for track_id in visible:

            if track_id in self.locked:

                team = self.locked[track_id]

                result[track_id] = team

                counts[team] += 1

        # ----------------------------------------------------
        # Apply maximum 11-player team constraint.
        # ----------------------------------------------------

        # Lower distance ratio means greater separation
        # between the two possible team assignments.
        for ratio, team, track_id in sorted(candidates):

            if counts[team] < self.max_players:

                result[track_id] = team

                counts[team] += 1

                # Preserve confident initial assignments.
                if self.frame == self.initialization_frames:

                    self.locked[track_id] = team

        # ----------------------------------------------------
        # Print initial roster results.
        # ----------------------------------------------------

        if self.frame == self.initialization_frames:

            print(
                f"Assigned Team A: {counts[0]}"
            )

            print(
                f"Assigned Team B: {counts[1]}"
            )

            print(
                f"Locked identities: {len(self.locked)}"
            )

            print(
                f"Referee candidates: {len(self.refs)}"
            )

            print(
                "-----------------------------\n"
            )

        return result