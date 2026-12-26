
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
from src.experiments.benchmark_team_roles import identify_roles, role_metrics


MODEL = "google/siglip-base-patch16-224"

MAX_CROPS = 5
BATCH = 8


def unit(x):

    return x / np.maximum(
        np.linalg.norm(
            x,
            axis=-1,
            keepdims=True
        ),
        1e-12
    )


def sample_crops(cv2, video, frames, roles):

    candidates = defaultdict(list)

    for f, players in enumerate(frames):

        if f % 5:
            continue

        for p in players:

            identity = int(p["track_id"])

            x1, y1, x2, y2 = p["bbox"]

            if (
                identity not in roles
                and x2 - x1 >= 8
                and y2 - y1 >= 16
            ):

                candidates[identity].append(
                    (f, p["bbox"])
                )

    selected = defaultdict(list)

    # Limit the number of observations per track.
    for identity, items in candidates.items():

        if len(items) >= 2:

            for i in np.linspace(
                0,
                len(items) - 1,
                min(MAX_CROPS, len(items))
            ).round().astype(int):

                f, bbox = items[i]

                selected[f].append(
                    (identity, bbox)
                )

    crops = []
    ids = []
    quality = []

    cap = cv2.VideoCapture(str(video))

    try:

        if not cap.isOpened():
            raise RuntimeError("Cannot open video")

        for f in range(len(frames)):

            ok, image = cap.read()

            if not ok:
                raise RuntimeError(
                    f"Video ended at frame {f+1}"
                )

            h, w = image.shape[:2]

            for identity, bbox in selected.get(f, []):

                x1, y1, x2, y2 = bbox

                bw = x2 - x1
                bh = y2 - y1

                a = max(
                    0, round(x1 + .10 * bw)
                )

                b = min(
                    w, round(x2 - .10 * bw)
                )

                c = max(0, round(y1))

                d = min(
                    h, round(y1 + .72 * bh)
                )

                if b - a < 6 or d - c < 12:
                    continue

                crop = image[c:d, a:b]

                gray = cv2.cvtColor(
                    crop,
                    cv2.COLOR_BGR2GRAY
                )

                gray = cv2.resize(
                    gray,
                    (48, 64)
                )

                # Save image quality features for
                # our future aggregation experiment.
                quality.append([

                    float(
                        crop.shape[0] * crop.shape[1]
                    ),

                    float(
                        cv2.Laplacian(
                            gray,
                            cv2.CV_64F
                        ).var()
                    )
                ])

                crops.append(

                    cv2.cvtColor(
                        crop,
                        cv2.COLOR_BGR2RGB
                    )
                )

                ids.append(identity)

    finally:
        cap.release()

    return (
        crops,
        np.asarray(ids, dtype=int),
        np.asarray(quality, dtype=float)
    )


def cluster(cv2, ids, vectors):

    unique = sorted(set(ids.tolist()))

    unique = [

        i for i in unique

        if np.count_nonzero(ids == i) >= 2
    ]

    if len(unique) < 4:
        return {}

    # All selected observations have equal weight.
    features = unit(

        np.stack([

            vectors[ids == i].mean(axis=0)

            for i in unique
        ])

    ).astype(np.float32)

    cv2.setRNGSeed(42)

    _, labels, centers = cv2.kmeans(

        features,
        2,
        None,

        (
            cv2.TERM_CRITERIA_EPS
            + cv2.TERM_CRITERIA_MAX_ITER,
            50,
            .0001
        ),

        5,

        cv2.KMEANS_PP_CENTERS
    )

    separation = np.linalg.norm(
        centers[0] - centers[1]
    )

    if (
        separation < 1e-6

        or min(
            np.bincount(
                labels.ravel(),
                minlength=2
            )
        ) < 2
    ):

        return {}

    groups = {}

    for identity, f, k in zip(
        unique,
        features,
        labels.ravel()
    ):

        k = int(k)

        d = np.linalg.norm(
            centers - f,
            axis=1
        )

        # Don't force uncertain team assignments.
        if d[1-k] - d[k] >= .15 * separation:

            groups[int(identity)] = k

    return groups


def main():

    import cv2
    import torch
    import transformers

    from transformers import (
        SiglipImageProcessor,
        SiglipVisionModel
    )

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

    previous = json.loads(
        (folder / "experiment_B.json").read_text()
    )

    frozen_roles = {

        int(k): v

        for k, v in json.loads(

            (
                folder / "experiment_B_roles.json"
            ).read_text()

        ).items()
    }

    for r in (baseline, previous):

        if (
            r["source_sha256"] != source

            or r["cache_sha256"] != cache_hash
        ):

            raise ValueError(
                "Benchmark input differs"
            )

    if (
        not baseline_matches(baseline["baseline_source_sha256"])
    ):

        raise ValueError(
            "Original classifier changed"
        )

    if (
        previous["sampled_frames"]
        != baseline["sampled_frames"]
    ):

        raise ValueError(
            "Experiment frames differ"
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
            r["frame"]
            for r in temporal["frames"]
        } != set(range(1, len(frames) + 1))
    ):

        raise ValueError("Wrong temporal geometry")

    # Repeat exactly the same role filtering.
    start = perf_counter()

    roles = identify_roles(
        cv2,
        args.video,
        frames,
        field,
        temporal
    )

    role_seconds = perf_counter() - start

    if roles != frozen_roles:

        raise ValueError(
            "Role filter changed since Experiment B"
        )

    # Load pretrained visual model.
    print(
        "Loading SigLIP "
        "(first run may download model weights)...",
        flush=True
    )

    t = perf_counter()

    processor = SiglipImageProcessor.from_pretrained(
        MODEL
    )

    model = SiglipVisionModel.from_pretrained(
        MODEL
    ).eval().to("cpu")

    model_load_seconds = perf_counter() - t

    # Extract visual embeddings.
    t = perf_counter()

    crops, ids, quality = sample_crops(

        cv2,
        args.video,
        frames,
        roles
    )

    if not crops:
        raise RuntimeError("No eligible crops")

    print(
        f"Embedding {len(crops)} crops on CPU...",
        flush=True
    )

    batches = []

    with torch.inference_mode():

        for i in range(0, len(crops), BATCH):

            inputs = processor(

                images=crops[i:i+BATCH],

                return_tensors="pt"
            )

            output = model(

                pixel_values=inputs["pixel_values"]
            )

            batches.append(

                output.last_hidden_state
                .mean(dim=1)
                .cpu()
                .numpy()
            )

            print(
                f"Embedded "
                f"{min(i+BATCH, len(crops))}"
                f"/{len(crops)}",
                flush=True
            )

    vectors = unit(

        np.concatenate(batches).astype(np.float32)
    )

    embedding_seconds = perf_counter() - t

    # Perform team clustering.
    t = perf_counter()

    groups = cluster(
        cv2,
        ids,
        vectors
    )

    clustering_seconds = perf_counter() - t

    classification_seconds = (
        role_seconds
        + embedding_seconds
        + clustering_seconds
    )

    # Cache embeddings for Experiment D.
    np.savez_compressed(

        folder / "experiment_C_embeddings.npz",

        ids=ids,

        vectors=vectors,

        quality=quality
    )

    # Human labels are only used for evaluation.
    labels = json.loads(
        (folder / "labels.json").read_text()
    )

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

        experiment="C",

        source_sha256=source,

        cache_sha256=cache_hash,

        sampled_frames=baseline["sampled_frames"],

        baseline_source_sha256=baseline[
            "baseline_source_sha256"
        ],

        roles_sha256=sha(
            folder / "experiment_B_roles.json"
        ),

        embeddings_sha256=sha(
            folder / "experiment_C_embeddings.npz"
        ),

        model=MODEL,

        model_revision=getattr(
            model.config,
            "_commit_hash",
            None
        ),

        transformers_version=transformers.__version__,

        torch_version=str(torch.__version__),

        device="cpu",

        max_crops_per_track=MAX_CROPS,

        embedding_crops=len(crops),

        classified_track_ids=len(groups),

        filtered_track_ids=len(roles),

        role_seconds=round(role_seconds, 3),

        embedding_seconds=round(embedding_seconds, 3),

        clustering_seconds=round(clustering_seconds, 3),

        classification_seconds=round(
            classification_seconds, 3
        ),

        model_load_seconds=round(
            model_load_seconds, 3
        ),

        note=(
            "Frozen B role filter. Equal-weight "
            "normalized embeddings and K-means. "
            "Sample cap and crop region also differ "
            "from B. Model load/download reported "
            "separately. No evaluation labels used "
            "for inference."
        )
    )

    save(
        folder / "experiment_C.json",
        result
    )

    print(json.dumps(result, indent=2))

    print(
        "Output:",
        folder / "experiment_C.json"
    )


if __name__ == "__main__":
    main()