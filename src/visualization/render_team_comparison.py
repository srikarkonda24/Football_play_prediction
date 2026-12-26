
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from src.utils.source_paths import baseline_matches

import argparse
import json

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ultralytics import YOLO

from src.experiments.benchmark_team_classifier import sha, score
from src.experiments.benchmark_team_segmentation import match_boxes
from src.reconstruction.reconstruct_play_auto import uniform_clusters


# OpenCV uses BGR colors.

COLORS = {
    "A": (240, 130, 20),
    "B": (45, 55, 245),
    "unknown": (175, 175, 175),
    "filtered": (0, 210, 240)
}


def team_for(track_id, groups, mapping, roles):

    if track_id in roles:
        return "filtered"

    return mapping.get(
        str(groups.get(track_id)),
        "unknown"
    )


def draw_box(image, box, identity, team):

    x1, y1, x2, y2 = map(round, box)

    color = COLORS[team]

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        3
    )

    label = f"{identity} {team}"

    point = (
        max(0, x1),
        max(18, y1 - 5)
    )

    cv2.putText(
        image,
        label,
        point,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        3,
        cv2.LINE_AA
    )

    cv2.putText(
        image,
        label,
        point,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        1,
        cv2.LINE_AA
    )


def header(panel, title, detail):

    h, w = panel.shape[:2]

    canvas = np.full(
        (h + 70, w, 3),
        25,
        np.uint8
    )

    canvas[70:] = panel

    cv2.putText(
        canvas,
        title,
        (12, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (245, 245, 245),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas,
        detail,
        (12, 53),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 200, 200),
        1,
        cv2.LINE_AA
    )

    return canvas


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("video", type=Path)
    parser.add_argument("cache", type=Path)

    parser.add_argument(
        "--experiment-e",
        type=Path
    )

    args = parser.parse_args()

    start = perf_counter()

    source = sha(args.video)
    cache_hash = sha(args.cache)

    cache = json.loads(
        args.cache.read_text(encoding="utf-8")
    )

    frames = cache["frames"]

    if cache["signature"]["video_sha256"] != source:

        raise ValueError(
            "Cache does not match video."
        )

    folder = Path("benchmarks/team_classification") / (
        f"{args.video.stem}_{source[:12]}_{cache_hash[:8]}"
    )

    # Load Experiment B.

    b_path = folder / "experiment_B.json"

    roles_path = folder / "experiment_B_roles.json"

    b = json.loads(
        b_path.read_text()
    )

    roles = {

        int(k): v

        for k, v in json.loads(
            roles_path.read_text()
        ).items()

    }

    # Load the most recent filtered Experiment E.

    e_path = args.experiment_e

    if e_path is None:

        candidates = sorted(
            folder.glob(
                "experiment_E_B_filtered_*.json"
            )
        )

        if not candidates:

            raise FileNotFoundError(
                "Run filtered Experiment E first."
            )

        e_path = candidates[-1]

    e = json.loads(
        e_path.read_text()
    )

    # Verify identical benchmark inputs.

    for report in (b, e):

        if (
            report["source_sha256"] != source
            or report["cache_sha256"] != cache_hash
        ):

            raise ValueError(
                "Benchmark source/cache mismatch."
            )

    if (
        e.get("role_filter_mode") != "B_filtered"
        or e["roles_sha256"] != sha(roles_path)
    ):

        raise ValueError(
            "B and E role filtering differ."
        )

    if not baseline_matches(b.get("baseline_source_sha256")):

        raise ValueError(
            "Original classifier source changed."
        )

    labels_path = folder / "labels.json"

    if e["labels_sha256"] != sha(labels_path):

        raise ValueError(
            "Evaluation labels changed."
        )

    labels = json.loads(
        labels_path.read_text()
    )

    rows = [

        dict(
            frame=f,
            track_id=int(p["track_id"]),
            label=labels[f"{f}:{i}"]
        )

        for f in b["sampled_frames"]

        for i, p in enumerate(frames[f - 1])

    ]

    if b["sampled_frames"] != e["sampled_frames"]:

        raise ValueError(
            "Benchmark sample frames differ."
        )

    # Recompute Experiment B team assignments.

    print("Recomputing Experiment B assignments...")

    t = perf_counter()

    eligible = [

        [
            p for p in frame
            if int(p["track_id"]) not in roles
        ]

        for frame in frames

    ]

    groups_b = uniform_clusters(
        cv2,
        args.video,
        eligible
    )

    b_scores = score(rows, groups_b)

    b_seconds = perf_counter() - t

    for key in (
        "correct_players",
        "assigned_players",
        "referees_assigned_team",
        "others_assigned_team"
    ):

        if b_scores[key] != b[key]:

            print(
                f"WARNING: Recomputed B differs on {key}: "
                f"{b_scores[key]} vs {b[key]}"
            )

    map_b = {
        str(k): v
        for k, v in b_scores["cluster_to_team"].items()
    }

    # Load Experiment E4 predictions.
    # Human labels align cluster colors for display only.

    groups_e = {

        int(k): v

        for k, v in e["predictions"]["mask_torso"].items()

    }

    map_e = e["scores"]["mask_torso"][
        "all_observations"
    ]["cluster_to_team"]

    print("Loading segmentation model...")

    model = YOLO("yolo11s-seg.pt")

    weights = Path(
        getattr(model, "ckpt_path", "")
        or "yolo11s-seg.pt"
    )

    if e.get("weights_sha256") and (
        not weights.is_file()
        or sha(weights) != e["weights_sha256"]
    ):

        raise ValueError(
            "Segmentation model weights changed."
        )

    cap = cv2.VideoCapture(str(args.video))

    if not cap.isOpened():

        raise RuntimeError(
            "Cannot open source video."
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or min(w, h) <= 0:

        cap.release()

        raise RuntimeError(
            "Invalid video metadata."
        )

    pw = 960

    ph = max(
        2,
        2 * round(h * pw / w / 2)
    )

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output = Path("data/processed") / (
        f"{args.video.stem}_B_vs_E_{stamp}.mp4"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (pw * 2, ph + 70)
    )

    if not writer.isOpened():

        cap.release()

        raise RuntimeError(
            "Cannot open comparison video writer."
        )

    stats = []
    mask_seconds = 0.0

    try:

        for f, detections in enumerate(frames, 1):

            ok, image = cap.read()

            if not ok:

                raise RuntimeError(
                    f"Video ended at frame {f}"
                )

            left = image.copy()
            right = image.copy()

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

            mask_seconds += perf_counter() - t

            boxes = result.boxes.xyxy.cpu().numpy()

            matches = {}

            if result.masks is not None:

                if (
                    tuple(result.masks.data.shape[1:])
                    != image.shape[:2]
                ):

                    raise RuntimeError(
                        "Mask and frame resolution differ."
                    )

                matches = {

                    i: j

                    for i, j, _ in match_boxes(
                        [p["bbox"] for p in detections],
                        boxes
                    )

                }

            # LEFT: Experiment B bounding boxes.
            # RIGHT: Experiment E segmentation masks.

            for i, player in enumerate(detections):

                identity = int(
                    player["track_id"]
                )

                team_b = team_for(
                    identity,
                    groups_b,
                    map_b,
                    roles
                )

                team_e = team_for(
                    identity,
                    groups_e,
                    map_e,
                    roles
                )

                if i in matches:

                    mask = (
                        result.masks.data[matches[i]]
                        .cpu()
                        .numpy() > 0.5
                    )

                    color = np.array(
                        COLORS[team_e]
                    )

                    right[mask] = (

                        right[mask] * 0.63
                        + color * 0.37

                    ).astype(np.uint8)

                    contours, _ = cv2.findContours(
                        mask.astype(np.uint8),
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE
                    )

                    cv2.drawContours(
                        right,
                        contours,
                        -1,
                        COLORS[team_e],
                        2
                    )

                draw_box(
                    left,
                    player["bbox"],
                    identity,
                    team_b
                )

            # Preserve rectangles on the segmented side.

            for player in detections:

                identity = int(
                    player["track_id"]
                )

                team_e = team_for(
                    identity,
                    groups_e,
                    map_e,
                    roles
                )

                draw_box(
                    right,
                    player["bbox"],
                    identity,
                    team_e
                )

            left = header(

                cv2.resize(left, (pw, ph)),

                "B | Role filter + original colors",

                f"Frame {f}/{len(frames)} | "
                "Blue A / Red B / Gray unknown / Yellow filtered"

            )

            right = header(

                cv2.resize(right, (pw, ph)),

                "E4 | Segmented torso colors + masks",

                "Sampled track labels replayed; unknown IDs stay gray"

            )

            comparison = np.hstack(
                (left, right)
            )

            writer.write(comparison)

            stats.append(
                dict(
                    frame=f,
                    cached=len(detections),
                    masks=len(boxes),
                    matches=len(matches)
                )
            )

            if f % 30 == 0:

                print(
                    f"Rendering {f}/{len(frames)}"
                )

    finally:

        writer.release()
        cap.release()

    # Preserve rendering metrics.

    metadata = dict(

        source_sha256=source,

        cache_sha256=cache_hash,

        roles_sha256=sha(roles_path),

        b_report=str(b_path),

        b_report_sha256=sha(b_path),

        e_report=str(e_path),

        e_report_sha256=sha(e_path),

        renderer_sha256=sha(Path(__file__)),

        b_recomputed_scores=b_scores,

        b_recompute_seconds=b_seconds,

        e_saved_scores=e["scores"]["mask_torso"],

        rendered_frames=len(stats),

        source_fps=fps,

        segmentation_render_seconds=mask_seconds,

        runtime_seconds=perf_counter() - start,

        frame_diagnostics=stats,

        video=str(output),

        note=(
            "Visualization only. B recomputed. "
            "E uses saved sampled track assignments. "
            "Human labels align display colors only. "
            "Additional per-frame masks are for display."
        )

    )

    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    print()

    print("Comparison video saved:", output)

    print(
        "Metrics saved:",
        output.with_suffix(".json")
    )


if __name__ == "__main__":
    main()