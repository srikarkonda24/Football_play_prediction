
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from src.utils.source_paths import source_path

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np


KEYS = {
    ord("a"): "A",
    ord("b"): "B",
    ord("r"): "referee",
    ord("o"): "other",
    ord("u"): "unknown",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )
    tmp.replace(path)


def score(rows, groups):

    players = [
        r for r in rows
        if r["label"] in ("A", "B")
    ]

    assigned = [
        r for r in players
        if r["track_id"] in groups
    ]

    # Cluster numbers are arbitrary.
    # Allow one global swap per clip.
    options = [
        {0: "A", 1: "B"},
        {0: "B", 1: "A"}
    ]

    def correct(mapping):
        return sum(
            mapping.get(groups[r["track_id"]])
            == r["label"]
            for r in assigned
        )

    mapping = max(options, key=correct)
    n_correct = correct(mapping)

    refs = [
        r for r in rows
        if r["label"] == "referee"
    ]

    others = [
        r for r in rows
        if r["label"] == "other"
    ]

    def pct(n, d):
        return round(100 * n / d, 2) if d else None

    return dict(
        labeled_observations=len(rows),

        unknown_labels=sum(
            r["label"] == "unknown" for r in rows
        ),

        labeled_players=len(players),
        labeled_referees=len(refs),
        labeled_other=len(others),

        assigned_players=len(assigned),
        correct_players=n_correct,

        cluster_to_team=mapping,

        team_accuracy_percent=pct(
            n_correct, len(players)
        ),

        assigned_only_accuracy_percent=pct(
            n_correct, len(assigned)
        ),

        team_coverage_percent=pct(
            len(assigned), len(players)
        ),

        referees_assigned_team=sum(
            r["track_id"] in groups for r in refs
        ),

        others_assigned_team=sum(
            r["track_id"] in groups for r in others
        ),

        referee_precision_percent=None,

        referee_recall_percent=(
            0.0 if refs else None
        )
    )


def main():

    import cv2

    from src.reconstruction.reconstruct_play_auto import uniform_clusters

    parser = argparse.ArgumentParser()

    parser.add_argument("video", type=Path)
    parser.add_argument("cache", type=Path)

    args = parser.parse_args()

    source_hash = sha(args.video)
    cache_hash = sha(args.cache)

    cache = json.loads(
        args.cache.read_text(encoding="utf-8")
    )

    frames = cache["frames"]

    if (
        not frames
        or cache["signature"]["video_sha256"]
        != source_hash
    ):
        raise ValueError("Cache does not match video")

    # Five fixed sample frames across the clip.
    indices = sorted({
        min(
            len(frames) - 1,
            int((i + .5) * len(frames) / 5)
        )
        for i in range(5)
    })

    items = [
        (f, i, p)
        for f in indices
        for i, p in enumerate(frames[f])
    ]

    if not items:
        raise ValueError(
            "No detections in sampled frames"
        )

    folder = Path("benchmarks/team_classification") / (
        args.video.stem
        + "_"
        + source_hash[:12]
        + "_"
        + cache_hash[:8]
    )

    folder.mkdir(parents=True, exist_ok=True)

    path = folder / "labels.json"

    labels = {}

    if path.exists():
        labels = json.loads(
            path.read_text(encoding="utf-8")
        )

    position = next(
        (
            j
            for j, (f, i, p) in enumerate(items)
            if f"{f+1}:{i}" not in labels
        ),
        len(items)
    )

    cap = cv2.VideoCapture(str(args.video))

    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    images = {}

    try:

        for f in range(indices[-1] + 1):

            ok, frame = cap.read()

            if not ok:
                break

            if f in indices:
                images[f] = frame

    finally:
        cap.release()

    if set(images) != set(indices):
        raise RuntimeError(
            "Could not decode all sampled frames"
        )

    try:

        while position < len(items):

            f, i, p = items[position]

            frame = images[f]
            h, w = frame.shape[:2]

            x1, y1, x2, y2 = map(
                round, p["bbox"]
            )

            scale = min(
                1000 / w,
                620 / h,
                1
            )

            shown = cv2.resize(
                frame,
                (round(w * scale), round(h * scale))
            )

            a = (
                round(x1 * scale),
                round(y1 * scale)
            )

            b = (
                round(x2 * scale),
                round(y2 * scale)
            )

            cv2.rectangle(
                shown,
                a,
                b,
                (0, 255, 255),
                3
            )

            crop = frame[
                max(0, y1):min(h, y2),
                max(0, x1):min(w, x2)
            ]

            canvas = np.full(
                (
                    shown.shape[0] + 110,
                    shown.shape[1] + 240,
                    3
                ),
                25,
                np.uint8
            )

            canvas[
                :shown.shape[0],
                :shown.shape[1]
            ] = shown

            # Enlarged view of selected detection.
            if crop.size:

                ch, cw = crop.shape[:2]

                z = min(
                    220 / cw,
                    shown.shape[0] / ch
                )

                enlarged = cv2.resize(
                    crop,
                    (
                        max(1, round(cw * z)),
                        max(1, round(ch * z))
                    )
                )

                canvas[
                    :enlarged.shape[0],
                    shown.shape[1]:
                    shown.shape[1] + enlarged.shape[1]
                ] = enlarged

            key_id = f"{f+1}:{i}"

            lines = [
                (
                    f"Item {position+1}/{len(items)}"
                    f" | Frame {f+1}"
                    f" | ID {p['track_id']}"
                    f" | Saved: {labels.get(key_id, '-')}"
                ),

                (
                    "A = Team A   B = Team B   "
                    "R = referee   O = other   U = uncertain"
                ),

                (
                    "Backspace = previous observation"
                    "     Q = save & quit"
                )
            ]

            for j, line in enumerate(lines):

                cv2.putText(
                    canvas,
                    line,
                    (10, shown.shape[0] + 27 + j * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    .53,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

            cv2.imshow(
                "Blind team labels",
                canvas
            )

            key = cv2.waitKey(0) & 255

            if key == ord("q"):

                print(
                    f"Saved {len(labels)}/{len(items)} "
                    f"labels to {path}"
                )

                return

            if key in (8, 127):

                position = max(0, position - 1)

            elif key in KEYS:

                labels[key_id] = KEYS[key]

                save(path, labels)

                position += 1

    finally:
        cv2.destroyAllWindows()

    rows = [
        dict(
            frame=f + 1,
            track_id=int(p["track_id"]),
            label=labels[f"{f+1}:{i}"]
        )
        for f, i, p in items
    ]

    # Evaluate the EXISTING pipeline classifier.
    start = perf_counter()

    groups = uniform_clusters(
        cv2,
        args.video,
        frames
    )

    elapsed = perf_counter() - start

    result = score(rows, groups)

    result.update(

        experiment="A",

        source_sha256=source_hash,
        cache_sha256=cache_hash,

        sampled_frames=[f + 1 for f in indices],

        classification_seconds=round(elapsed, 3),

        classified_track_ids=len(groups),

        baseline_source_sha256=sha(
            source_path("reconstruct_play_auto.py")
        ),

        note=(
            "Conditional on sampled cached detections. "
            "No referee predictor. "
            "Unknown human labels excluded from class metrics. "
            "Team labels aligned once per clip."
        )
    )

    save(
        folder / "experiment_A.json",
        result
    )

    print(json.dumps(result, indent=2))

    print(
        "Output:",
        folder / "experiment_A.json"
    )


if __name__ == "__main__":
    main()