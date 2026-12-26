
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from src.utils.source_paths import baseline_matches

import argparse
import json

from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from src.experiments.benchmark_team_classifier import sha, save, score


def stripe_vote(cv2, frame, bbox):

    h, w = frame.shape[:2]

    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1

    crop = frame[
        max(0, round(y1 + .22 * bh)):
        min(h, round(y1 + .60 * bh)),

        max(0, round(x1 + .18 * bw)):
        min(w, round(x1 + .82 * bw))
    ]

    if min(crop.shape[:2]) < 12:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    dark = (v < 95) & (s < 100)
    light = (v > 155) & (s < 65)

    # Look for repeated light and dark bands.
    if dark.mean() < .13 or light.mean() < .13:
        return False

    column = np.where(
        dark.mean(axis=0) >= .4,
        -1,
        np.where(
            light.mean(axis=0) >= .4,
            1,
            0
        )
    )

    bands = column[column != 0]

    if len(bands) < 6:
        return False

    return bool(
        np.count_nonzero(np.diff(bands)) >= 3
    )


def identify_roles(
    cv2,
    video,
    frames,
    field,
    temporal
):

    anchor = temporal["summary"][
        "automatic_anchor_frame"
    ]

    key = next(
        r for r in field["frames"]
        if r["frame"] == anchor
    )

    aw = key["analysis_width"]
    ah = key["analysis_height"]

    geom = {
        r["frame"]: r
        for r in temporal["frames"]
    }

    # Verify both geometry files share an anchor.
    H0 = np.asarray(
        key["H_pixel_to_relative_yards"],
        float
    )

    H1 = np.asarray(
        geom[anchor]["H_pixel_to_relative_yards"],
        float
    )

    H0 = H0 / np.linalg.norm(H0)
    H1 = H1 / np.linalg.norm(H1)

    if min(
        np.linalg.norm(H0 - H1),
        np.linalg.norm(H0 + H1)
    ) > 1e-6:

        raise ValueError(
            "Field and temporal anchors do not match"
        )

    stripes = defaultdict(list)
    sideline = defaultdict(list)

    cap = cv2.VideoCapture(str(video))

    try:

        if not cap.isOpened():
            raise RuntimeError("Cannot open video")

        for n, players in enumerate(frames, 1):

            ok, image = cap.read()

            if not ok:
                raise RuntimeError(
                    f"Video ended at frame {n}"
                )

            # Sample once every five frames.
            if (n - 1) % 5:
                continue

            sh, sw = image.shape[:2]

            row = geom[n]

            H = row.get(
                "H_pixel_to_relative_yards"
            )

            reliable = H is not None and (
                n == anchor
                or row.get("inliers", 0) >= 50
            )

            for p in players:

                identity = int(p["track_id"])

                vote = stripe_vote(
                    cv2,
                    image,
                    p["bbox"]
                )

                if vote is not None:
                    stripes[identity].append(vote)

                if reliable:

                    x, y = p["foot_position"]

                    q = np.asarray(H) @ [
                        x * aw / sw,
                        y * ah / sh,
                        1.
                    ]

                    if (
                        np.isfinite(q).all()
                        and abs(q[2]) > 1e-9
                    ):

                        x, y = q[:2] / q[2]

                        if (
                            abs(x) <= 120
                            and -30 <= y <= 160/3 + 30
                        ):

                            sideline[identity].append(

                                1 if (
                                    y < -2
                                    or y > 160/3 + 2
                                )

                                else -1 if (
                                    1 <= y <= 160/3 - 1
                                )

                                else 0
                            )

    finally:
        cap.release()

    roles = {}

    for identity in set(stripes) | set(sideline):

        s = stripes[identity]
        b = sideline[identity]

        # Require repeated referee-like appearances.
        if len(s) >= 3 and np.mean(s) >= .6:

            roles[identity] = "referee"

        # Require repeated evidence of being off-field.
        elif (
            len(b) >= 3
            and b.count(1) / len(b) >= .8
            and -1 not in b
        ):

            roles[identity] = "other"

    return roles


def pct(n, d):

    return round(100 * n / d, 2) if d else None


def role_metrics(rows, roles):

    known = [
        r for r in rows
        if r["label"] != "unknown"
    ]

    ref = [
        r for r in known
        if roles.get(r["track_id"]) == "referee"
    ]

    tp = sum(
        r["label"] == "referee"
        for r in ref
    )

    actual = sum(
        r["label"] == "referee"
        for r in known
    )

    return dict(

        referee_precision_percent=pct(
            tp, len(ref)
        ),

        referee_recall_percent=pct(
            tp, actual
        ),

        referee_true_positives=tp,

        referee_predictions=len(ref),

        active_players_filtered=sum(
            r["label"] in ("A", "B")
            and r["track_id"] in roles
            for r in known
        ),

        nonplayers_filtered=sum(
            r["label"] in ("referee", "other")
            and r["track_id"] in roles
            for r in known
        )
    )


def main():

    import cv2

    from src.reconstruction.reconstruct_play_auto import uniform_clusters

    parser = argparse.ArgumentParser()

    parser.add_argument("video", type=Path)
    parser.add_argument("cache", type=Path)

    args = parser.parse_args()

    source = sha(args.video)
    cache_hash = sha(args.cache)

    cache = json.loads(
        args.cache.read_text()
    )

    frames = cache["frames"]

    if cache["signature"]["video_sha256"] != source:

        raise ValueError("Wrong cache")

    stem = args.video.stem

    folder = Path(
        "benchmarks/team_classification"
    ) / (
        stem
        + "_"
        + source[:12]
        + "_"
        + cache_hash[:8]
    )

    baseline = json.loads(
        (folder / "experiment_A.json").read_text()
    )

    labels = json.loads(
        (folder / "labels.json").read_text()
    )

    # Verify the baseline and inputs have not changed.
    if (
        baseline["source_sha256"] != source

        or baseline["cache_sha256"] != cache_hash

        or not baseline_matches(baseline["baseline_source_sha256"])
    ):

        raise ValueError(
            "Baseline inputs or classifier changed"
        )

    field = json.loads(
        (
            Path("data/processed/field_geometry")
            / f"{stem}_geometry.json"
        ).read_text()
    )

    temporal = json.loads(
        (
            Path("benchmarks/auto_temporal_calibration_v2")
            / stem
            / "temporal_geometry.json"
        ).read_text()
    )

    if (
        temporal["summary"]["source_sha256"] != source

        or {
            r["frame"] for r in temporal["frames"]
        } != set(range(1, len(frames) + 1))
    ):

        raise ValueError(
            "Temporal geometry does not match video"
        )

    # Start benchmarking.
    start = perf_counter()

    roles = identify_roles(
        cv2,
        args.video,
        frames,
        field,
        temporal
    )

    # Remove probable non-players from clustering.
    eligible = [

        [
            p for p in frame
            if int(p["track_id"]) not in roles
        ]

        for frame in frames
    ]

    # EXACT same classifier from Experiment A.
    groups = uniform_clusters(
        cv2,
        args.video,
        eligible
    )

    seconds = perf_counter() - start

    # Human labels used ONLY for evaluation.
    rows = [

        dict(
            frame=f,
            track_id=int(p["track_id"]),
            label=labels[f"{f}:{i}"]
        )

        for f in baseline["sampled_frames"]

        for i, p in enumerate(frames[f-1])
    ]

    result = score(rows, groups)

    result.update(
        role_metrics(rows, roles)
    )

    result.update(

        experiment="B",

        source_sha256=source,

        cache_sha256=cache_hash,

        sampled_frames=baseline["sampled_frames"],

        classification_seconds=round(seconds, 3),

        classified_track_ids=len(groups),

        filtered_track_ids=len(roles),

        baseline_source_sha256=baseline[
            "baseline_source_sha256"
        ],

        note=(
            "Experimental fixed heuristics. "
            "Roles are guesses. "
            "No evaluation labels used for inference. "
            "Geometry reused. "
            "Timing includes both video passes, "
            "not prior calibration."
        )
    )

    save(
        folder / "experiment_B_roles.json",
        roles
    )

    save(
        folder / "experiment_B.json",
        result
    )

    print(json.dumps(result, indent=2))

    print(
        "Output:",
        folder / "experiment_B.json"
    )


if __name__ == "__main__":
    main()