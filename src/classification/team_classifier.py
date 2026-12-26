# Purpose: Automatically classify football players
# into two teams using uniform colors.
#
# Algorithm: K-means clustering

import cv2
import numpy as np

from sklearn.cluster import KMeans
from collections import deque, Counter


class TeamClassifier:

    def __init__(self):

        self.model = None

        # Store uniform samples for initial training.
        self.samples = {}

        # Store classification history.
        self.team_history = {}

        # Minimum unique tracks before training.
        self.minimum_samples = 12

        # OpenCV uses BGR colors.
        self.colors = {
            0: (0, 0, 255),
            1: (255, 0, 0),
            -1: (255, 255, 255),
            -2: (0, 255, 255)
        }

    def extract_features(self, frame, bbox):

        x1, y1, x2, y2 = map(int, bbox)

        height, width = frame.shape[:2]

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(width, x2)
        y2 = min(height, y2)

        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return None

        h, w = crop.shape[:2]

        if h < 24 or w < 8:
            return None

        # Extract central jersey region.
        jersey = crop[
            int(h * 0.18):int(h * 0.48),
            int(w * 0.20):int(w * 0.80)
        ]

        # Extract pants region.
        pants = crop[
            int(h * 0.50):int(h * 0.75),
            int(w * 0.20):int(w * 0.80)
        ]

        jersey_color = self.get_uniform_color(jersey)
        pants_color = self.get_uniform_color(pants)

        if jersey_color is None or pants_color is None:
            return None

        # Combine jersey and pants colors.
        features = np.concatenate([
            jersey_color,
            pants_color
        ])

        return features

    def get_uniform_color(self, region):

        if region.size == 0:
            return None

        hsv = cv2.cvtColor(
            region,
            cv2.COLOR_BGR2HSV
        )

        # Remove green turf pixels.
        turf_mask = cv2.inRange(
            hsv,
            (24, 42, 38),
            (93, 255, 255)
        )

        # LAB represents color differences more
        # consistently than raw RGB values.
        lab = cv2.cvtColor(
            region,
            cv2.COLOR_BGR2LAB
        )

        pixels = lab[turf_mask == 0]

        if len(pixels) < 12:
            return None

        # Median reduces sensitivity to outliers.
        return np.median(
            pixels,
            axis=0
        ).astype(np.float32)

    def train(self):

        if self.model is not None:
            return

        if len(self.samples) < self.minimum_samples:
            return

        training_data = np.array(
            list(self.samples.values()),
            dtype=np.float32
        )

        model = KMeans(
            n_clusters=2,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(training_data)

        # Prevent training on an extremely
        # unbalanced set of uniform samples.
        counts = np.bincount(labels, minlength=2)

        if min(counts) < 3:
            return

        self.model = model

        print("\n--- Team Classification ---")
        print(f"Training samples: {len(training_data)}")
        print(f"Team A samples: {counts[0]}")
        print(f"Team B samples: {counts[1]}")
        print("K-Means training complete.")

    def classify(self, frame, visible):

        features_by_id = {}

        for track_id, (bbox, trail) in visible.items():

            features = self.extract_features(
                frame,
                bbox
            )

            if features is None:
                continue

            features_by_id[track_id] = features

            if self.model is None:
                self.samples[track_id] = features

        # Train once enough samples exist.
        self.train()

        classifications = {}

        for track_id in visible:

            history = self.team_history.setdefault(
                track_id,
                deque(maxlen=15)
            )

            features = features_by_id.get(track_id)

            if self.model is not None and features is not None:

                centers = self.model.cluster_centers_

                distances = np.linalg.norm(
                    centers - features,
                    axis=1
                )

                predicted_team = int(
                    np.argmin(distances)
                )

                nearest = distances[predicted_team]
                farthest = distances[1 - predicted_team]

                # Ignore ambiguous classifications.
                if nearest < 0.85 * farthest:
                    history.append(predicted_team)

            # Require multiple observations.
            if len(history) >= 3:

                majority, votes = Counter(
                    history
                ).most_common(1)[0]

                if votes / len(history) >= 0.60:
                    classifications[track_id] = majority
                else:
                    classifications[track_id] = -1

            else:
                classifications[track_id] = -1

        return classifications

    def get_color(self, team):

        return self.colors.get(
            team,
            (255, 255, 255)
        )