
"""
Offline football possession inference using
cached player trajectories and possession anchors.
"""

from math import hypot


MAX_SAME_ANCHOR_GAP = 0.5
MAX_OCCLUSION = 0.6

CLOSE_THRESHOLD = 0.65
SEPARATE_THRESHOLD = 0.9

CONTACT_GAP = 0.35
CONTEXT_SECONDS = 0.5


def normalized_distance(a, b):

    ax, ay, ax2, ay2 = a
    bx, by, bx2, by2 = b

    height = (
        (ay2 - ay) + (by2 - by)
    ) / 2

    if height <= 0:
        return float("inf")

    distance = hypot(
        (ax + ax2 - bx - bx2) / 2,
        (ay + ay2 - by - by2) / 2
    )

    return distance / height


def infer_possession(tracks, fps, anchors):

    if fps <= 0:
        raise ValueError("FPS must be positive")

    states = {}
    transfers = []

    ordered = sorted(anchors.items())

    # ==================================
    # STEP 1: Initialize possession anchors
    # ==================================

    for frame, identity in ordered:

        if (
            not 1 <= frame <= len(tracks)
            or identity not in tracks[frame - 1]
        ):

            raise ValueError(
                f"Invalid anchor: frame {frame}, "
                f"ID {identity}"
            )

        states[frame] = (
            identity,
            "manual anchor"
        )

    max_missing = int(
        MAX_OCCLUSION * fps
    )

    # ==================================
    # STEP 2: Handle temporary occlusions
    # ==================================

    def assign_span(first, last, identity, label):

        if last < first:
            return

        observed = [

            n

            for n in range(first, last + 1)

            if identity in tracks[n - 1]

        ]

        # Assign possession where the player
        # is actually tracked.

        for n in observed:

            states.setdefault(
                n,
                (identity, label)
            )

        # Preserve possession hypotheses
        # during short, bounded occlusions.

        for a, b in zip(observed, observed[1:]):

            missing = b - a - 1

            if 0 < missing <= max_missing:

                for n in range(a + 1, b):

                    states.setdefault(
                        n,
                        (
                            identity,
                            "inferred occluded"
                        )
                    )

    # ==================================
    # STEP 3: Analyze possession intervals
    # ==================================

    for (
        (first, old),
        (last, new)
    ) in zip(ordered, ordered[1:]):

        # Same carrier at both anchors.

        if old == new:

            if (
                (last - first) / fps
                <= MAX_SAME_ANCHOR_GAP
            ):

                assign_span(
                    first,
                    last,
                    old,
                    "inferred"
                )

            continue

        # ==================================
        # STEP 4: Detect potential interaction
        # ==================================

        distances = {}

        for n in range(first, last + 1):

            boxes = tracks[n - 1]

            if old in boxes and new in boxes:

                distances[n] = normalized_distance(
                    boxes[old],
                    boxes[new]
                )

        close = [

            n

            for n, dist in distances.items()

            if dist <= CLOSE_THRESHOLD

        ]

        if not close:
            continue

        # Group nearby observations into
        # candidate interaction periods.

        groups = [[close[0]]]

        max_contact_gap = max(
            1,
            int(CONTACT_GAP * fps)
        )

        for n in close[1:]:

            if (
                n - groups[-1][-1]
                <= max_contact_gap
            ):

                groups[-1].append(n)

            else:

                groups.append([n])

        # Multiple interactions are ambiguous.
        # Do not invent a possession transition.

        if len(groups) != 1:
            continue

        start = groups[0][0]
        end = groups[0][-1]

        context = max(
            1,
            int(CONTEXT_SECONDS * fps)
        )

        # Evidence of separation before contact.

        before = [

            n

            for n in distances

            if (
                start - context <= n < start

                and distances[n]
                >= SEPARATE_THRESHOLD
            )

        ]

        # Evidence of separation after contact.

        after = [

            n

            for n in distances

            if (
                end < n <= end + context

                and distances[n]
                >= SEPARATE_THRESHOLD
            )

        ]

        if not before or not after:
            continue

        left = max(before)
        right = min(after)

        if (right - left) / fps > 1.0:
            continue

        # ==================================
        # STEP 5: Record candidate transition
        # ==================================

        transfers.append({

            "from_id": old,

            "to_id": new,

            "first_uncertain": left + 1,

            "last_uncertain": right - 1,

            "closest_observed": min(
                distances,
                key=distances.get
            )

        })

        # Previous ball carrier.

        assign_span(
            first,
            left,
            old,
            "transition inferred"
        )

        # New ball carrier.

        assign_span(
            right,
            last,
            new,
            "transition inferred"
        )

    # Do not extrapolate beyond the final anchor.
    # Automatic play-end detection is not yet
    # implemented.

    return states, transfers
