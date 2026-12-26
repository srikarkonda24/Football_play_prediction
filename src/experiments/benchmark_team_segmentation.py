
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from src.utils.source_paths import source_path

import argparse
import hashlib
import json
from collections import defaultdict, Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import scipy
import sklearn
import ultralytics

from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from ultralytics import YOLO

from src.experiments.benchmark_team_classifier import sha, score


METHODS = (
    "box_body",
    "mask_body",
    "box_torso",
    "mask_torso"
)

IOU_MIN = 0.50
MIN_PIXELS = 20


def match_boxes(cached, predicted):

    a = np.asarray(cached, dtype=float).reshape(-1, 4)
    b = np.asarray(predicted, dtype=float).reshape(-1, 4)

    if not len(a) or not len(b):
        return []

    wh = np.maximum(
        0,
        np.minimum(a[:, None, 2:], b[None, :, 2:])
        - np.maximum(a[:, None, :2], b[None, :, :2])
    )

    intersection = wh.prod(axis=2)

    area_a = np.maximum(
        0, a[:, 2:] - a[:, :2]
    ).prod(axis=1)

    area_b = np.maximum(
        0, b[:, 2:] - b[:, :2]
    ).prod(axis=1)

    union = (
        area_a[:, None]
        + area_b[None, :]
        - intersection
    )

    iou = intersection / np.maximum(union, 1e-9)

    value = np.where(
        iou >= IOU_MIN,
        min(len(a), len(b)) + 1 + iou,
        0
    )

    ii, jj = linear_sum_assignment(-value)

    return [
        (int(i), int(j), float(iou[i, j]))
        for i, j in zip(ii, jj)
        if iou[i, j] >= IOU_MIN
    ]


def feature(pixels):

    if len(pixels) < MIN_PIXELS:
        return None

    hist = np.concatenate([
        np.histogram(
            pixels[:, c],
            bins=16,
            range=(0, 256)
        )[0]
        for c in range(3)
    ])

    return np.sqrt(hist / hist.sum())


def four_features(lab, mask, bbox):

    h, w = lab.shape[:2]

    x1, y1, x2, y2 = map(float, bbox)

    def crops(torso):

        a, b, c, d = x1, y1, x2, y2

        if torso:

            a = x1 + .15 * (x2 - x1)
            c = x1 + .85 * (x2 - x1)

            b = y1 + .20 * (y2 - y1)
            d = y1 + .60 * (y2 - y1)

        a = max(0, round(a))
        c = min(w, round(c))

        b = max(0, round(b))
        d = min(h, round(d))

        if c <= a or d <= b:
            return None, None

        tile = lab[b:d, a:c]
        valid = mask[b:d, a:c]

        return (
            feature(tile.reshape(-1, 3)),
            feature(tile[valid])
        )

    return crops(False) + crops(True)


def cluster(tracks):

    ids = sorted(tracks)

    if len(ids) < 2:
        return {}

    X = np.stack([
        np.mean(tracks[i], axis=0)
        for i in ids
    ])

    X /= np.maximum(
        np.linalg.norm(X, axis=1, keepdims=True),
        1e-12
    )

    if len(np.unique(X, axis=0)) < 2:
        return {}

    memberships = KMeans(
        n_clusters=2,
        random_state=42,
        n_init=20
    ).fit_predict(X)

    return dict(zip(ids, map(int, memberships)))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("video", type=Path)
    parser.add_argument("cache", type=Path)

    parser.add_argument(
        "--no-role-filter",
        action="store_true"
    )

    args = parser.parse_args()

    started = perf_counter()

    source_hash = sha(args.video)
    cache_hash = sha(args.cache)

    cache = json.loads(
        args.cache.read_text(encoding="utf-8")
    )

    frames = cache["frames"]

    if (
        not frames
        or cache["signature"]["video_sha256"] != source_hash
    ):
        raise ValueError("Cache does not match video.")

    folder = Path("benchmarks/team_classification") / (
        args.video.stem
        + "_"
        + source_hash[:12]
        + "_"
        + cache_hash[:8]
    )

    baseline = json.loads(
        (folder / "experiment_A.json").read_text()
    )

    indices = [
        int(f) - 1
        for f in baseline["sampled_frames"]
    ]

    if (
        baseline["source_sha256"] != source_hash
        or baseline["cache_sha256"] != cache_hash
    ):

        raise ValueError(
            "Baseline does not match video/cache."
        )

    # Role filtering is optional.
    # Missing field calibration must not prevent
    # appearance-based team classification.

    roles_path = folder / "experiment_B_roles.json"

    if roles_path.is_file() and not args.no_role_filter:

        roles = {
            int(k): v
            for k, v in json.loads(
                roles_path.read_text()
            ).items()
        }

        role_hash = sha(roles_path)
        role_filter_mode = "B_filtered"

    else:

        roles = {}
        role_hash = None
        role_filter_mode = "unfiltered"

        print("WARNING: Running without role filtering.")

    print("Role filter mode:", role_filter_mode)

    print("Loading segmentation model...")

    t = perf_counter()

    model = YOLO("yolo11s-seg.pt")

    load_s = perf_counter() - t

    cap = cv2.VideoCapture(str(args.video))

    if not cap.isOpened():
        raise RuntimeError("Cannot open video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    features = {
        m: defaultdict(list)
        for m in METHODS
    }

    paired_keys = set()
    diagnostics = []

    try:

        for f in range(max(indices) + 1):

            ok, image = cap.read()

            if not ok:

                raise RuntimeError(
                    f"Video ended at frame {f + 1}"
                )

            if f not in indices:
                continue

            cached = frames[f]

            t = perf_counter()

            result = model.predict(
                image,
                imgsz=1280,
                conf=0.10,
                classes=[0],
                retina_masks=True,
                device="cpu",
                verbose=False
            )[0]

            pred_s = perf_counter() - t

            boxes = result.boxes.xyxy.cpu().numpy()

            matches = match_boxes(
                [x["bbox"] for x in cached],
                boxes
            )

            if result.masks is None:

                matches = []

            elif (
                tuple(result.masks.data.shape[1:])
                != image.shape[:2]
            ):

                raise RuntimeError(
                    "Masks are not aligned to source resolution."
                )

            lab = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2LAB
            )

            valid = 0

            t = perf_counter()

            for i, j, iou in matches:

                identity = int(cached[i]["track_id"])

                if identity in roles:
                    continue

                mask = (
                    result.masks.data[j]
                    .cpu()
                    .numpy() > 0.5
                )

                descriptors = four_features(
                    lab,
                    mask,
                    cached[i]["bbox"]
                )

                # Identical observations across all
                # four experimental methods.

                if any(v is None for v in descriptors):
                    continue

                for method, vec in zip(
                    METHODS, descriptors
                ):

                    features[method][identity].append(vec)

                paired_keys.add(f"{f + 1}:{i}")

                valid += 1

            diagnostics.append(
                dict(
                    frame=f + 1,
                    cached=len(cached),
                    masks=len(boxes),
                    iou_matches=len(matches),
                    common_crops=valid,
                    unassociated_masks=(
                        len(boxes) - len(matches)
                    ),
                    prediction_seconds=round(pred_s, 4),
                    extraction_seconds=round(
                        perf_counter() - t, 4
                    )
                )
            )

            print(
                f"Frame {f + 1}: "
                f"{valid}/{len(cached)} common crops | "
                f"{len(boxes)} masks | "
                f"{pred_s:.3f}s"
            )

    finally:

        cap.release()

    # Team clustering

    predictions = {}
    cluster_times = {}

    for method in METHODS:

        t = perf_counter()

        predictions[method] = cluster(
            features[method]
        )

        cluster_times[method] = round(
            perf_counter() - t, 4
        )

    # Load evaluation labels only after inference.
    # Human labels never participate in clustering.

    label_path = folder / "labels.json"

    labels = json.loads(
        label_path.read_text(encoding="utf-8")
    )

    rows = [
        dict(
            key=f"{f + 1}:{i}",
            frame=f + 1,
            track_id=int(x["track_id"]),
            label=labels[f"{f + 1}:{i}"]
        )
        for f in indices
        for i, x in enumerate(frames[f])
    ]

    paired = [
        r for r in rows
        if r["key"] in paired_keys
    ]

    counts = Counter(
        r["label"] for r in rows
    )

    paired_counts = Counter(
        r["label"] for r in paired
    )

    print()
    print("EXPERIMENT E RESULTS")
    print("Role filtering:", role_filter_mode)
    print("-" * 85)

    print(
        "Method          "
        "All players    "
        "Matched players   "
        "Coverage   "
        "Refs   Other"
    )

    scores = {}

    for method, groups in predictions.items():

        full = score(rows, groups)
        matched = score(paired, groups)

        scores[method] = dict(
            all_observations=full,
            matched_observations=matched
        )

        def fmt(v):

            return "N/A" if v is None else f"{v:.2f}%"

        print(
            f"{method:15} "
            f"{fmt(full['team_accuracy_percent']):14} "
            f"{fmt(matched['team_accuracy_percent']):17} "
            f"{fmt(full['team_coverage_percent']):10} "
            f"{full['referees_assigned_team']:6} "
            f"{full['others_assigned_team']:7}"
        )

    # Preserve each run independently.
    # Filtered and unfiltered results are distinguishable.

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output = folder / (
        f"experiment_E_{role_filter_mode}_{stamp}.json"
    )

    weights = Path(
        getattr(model, "ckpt_path", "")
        or "yolo11s-seg.pt"
    )

    record = dict(

        experiment="E",

        role_filter_mode=role_filter_mode,

        utc=stamp,

        source_sha256=source_hash,

        cache_sha256=cache_hash,

        labels_sha256=sha(label_path),

        roles_sha256=role_hash,

        script_sha256=sha(Path(__file__)),

        scoring_source_sha256=sha(
            source_path("benchmark_team_classifier.py")
        ),

        model="yolo11s-seg.pt",

        weights_sha256=(
            sha(weights)
            if weights.is_file()
            else None
        ),

        versions=dict(
            ultralytics=ultralytics.__version__,
            opencv=cv2.__version__,
            numpy=np.__version__,
            scipy=scipy.__version__,
            sklearn=sklearn.__version__
        ),

        settings=dict(
            imgsz=1280,
            conf=0.10,
            device="cpu",
            retina_masks=True,
            iou_min=IOU_MIN,
            bins_per_lab_channel=16,
            min_pixels=MIN_PIXELS,
            torso_x=[0.15, 0.85],
            torso_y=[0.20, 0.60],
            seed=42,
            kmeans_n_init=20
        ),

        video_fps=fps,

        cached_frames=len(frames),

        sampled_frames=[
            f + 1 for f in indices
        ],

        all_label_counts=dict(counts),

        matched_label_counts=dict(paired_counts),

        matched_active_players=int(
            paired_counts["A"]
            + paired_counts["B"]
        ),

        all_active_players=int(
            counts["A"] + counts["B"]
        ),

        model_load_seconds=round(load_s, 4),

        cluster_seconds=cluster_times,

        frame_diagnostics=diagnostics,

        scores=scores,

        predictions=predictions,

        common_crop_keys=sorted(paired_keys),

        total_seconds=round(
            perf_counter() - started, 4
        ),

        note=(
            "Paired crop comparison. "
            f"Role filter: {role_filter_mode}. "
            "All variants share matched samples. "
            "Unmatched cases retained in overall scoring. "
            "Per-track mean LAB histograms and K-means. "
            "Cluster labels aligned per evaluation subset. "
            "Not detector, mask or tracking accuracy. "
            "Not a reproduction of A/B."
        )
    )

    with output.open("x", encoding="utf-8") as fp:

        json.dump(record, fp, indent=2)

    print()

    print(
        f"Matched active players: "
        f"{record['matched_active_players']}/"
        f"{record['all_active_players']}"
    )

    print("Total runtime:", record["total_seconds"])

    print("Saved:", output)


if __name__ == "__main__":
    main()