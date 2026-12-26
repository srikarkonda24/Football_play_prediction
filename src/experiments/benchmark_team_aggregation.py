
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import argparse
import json

from pathlib import Path
from time import perf_counter

import numpy as np

from src.experiments.benchmark_team_classifier import sha, save, score
from src.experiments.benchmark_team_roles import role_metrics
from src.experiments.benchmark_team_embeddings import unit, cluster


def crop_weights(quality):

    # Image size and sharpness are quality indicators.
    q = np.maximum(quality, 0)

    # Normalize quality within each player's track.
    relative = q / np.maximum(
        q.max(axis=0),
        1e-12
    )

    weights = np.sqrt(
        relative[:, 0] * relative[:, 1]
    )

    # Prevent low-quality observations from
    # receiving completely zero weight.
    return np.maximum(.20, weights)


def weighted_cluster(cv2, ids, vectors, quality):

    unique = sorted(set(ids.tolist()))

    unique = [

        i for i in unique

        if np.count_nonzero(ids == i) >= 2
    ]

    if len(unique) < 4:
        return {}

    # New approach: weighted average instead
    # of treating every observation equally.
    means = []

    for i in unique:

        mask = ids == i

        weights = crop_weights(
            quality[mask]
        )

        representation = np.average(

            vectors[mask],

            axis=0,

            weights=weights
        )

        means.append(representation)

    features = unit(

        np.stack(means)

    ).astype(np.float32)

    # Same clustering settings as Experiment C.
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

        if d[1-k] - d[k] >= .15 * separation:

            groups[int(identity)] = k

    return groups


def main():

    import cv2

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

    folder = Path(
        "benchmarks/team_classification"
    ) / (

        args.video.stem

        + "_"

        + source[:12]

        + "_"

        + cache_hash[:8]
    )

    previous = json.loads(

        (folder / "experiment_C.json").read_text()
    )

    if (

        previous["source_sha256"] != source

        or previous["cache_sha256"] != cache_hash
    ):

        raise ValueError(
            "Experiment C inputs changed"
        )

    roles_file = folder / "experiment_B_roles.json"

    embedding_file = (
        folder / "experiment_C_embeddings.npz"
    )

    # Ensure neither roles nor embeddings changed.
    if (

        sha(roles_file) != previous["roles_sha256"]

        or sha(embedding_file)
        != previous["embeddings_sha256"]
    ):

        raise ValueError(
            "Role filter or embeddings changed since C"
        )

    roles = {

        int(k): v

        for k, v in json.loads(
            roles_file.read_text()
        ).items()
    }

    labels = json.loads(

        (folder / "labels.json").read_text()
    )

    rows = [

        dict(

            frame=f,

            track_id=int(p["track_id"]),

            label=labels[f"{f}:{i}"]
        )

        for f in previous["sampled_frames"]

        for i, p in enumerate(frames[f-1])
    ]

    # Load existing embeddings.
    # No neural network inference needed.
    t = perf_counter()

    with np.load(
        embedding_file,
        allow_pickle=False
    ) as data:

        ids = data["ids"]

        vectors = data["vectors"]

        quality = data["quality"]

    load_seconds = perf_counter() - t

    if (

        ids.ndim != 1

        or vectors.ndim != 2

        or len(ids) != len(vectors)

        or quality.shape != (len(ids), 2)

        or len(ids) != previous["embedding_crops"]

        or not np.isfinite(vectors).all()

        or not np.isfinite(quality).all()
    ):

        raise ValueError(
            "Invalid cached embeddings"
        )

    # Reproduce Experiment C as a control.
    control = score(

        rows,

        cluster(cv2, ids, vectors)
    )

    for key in (

        "correct_players",

        "assigned_players",

        "team_accuracy_percent",

        "referees_assigned_team",

        "others_assigned_team"
    ):

        if control[key] != previous[key]:

            raise ValueError(

                f"C control did not reproduce: {key}"
            )

    # Run Experiment D.
    t = perf_counter()

    groups = weighted_cluster(

        cv2,

        ids,

        vectors,

        quality
    )

    aggregation_seconds = perf_counter() - t

    result = score(rows, groups)

    result.update(

        role_metrics(rows, roles)
    )

    result.update(

        experiment="D",

        source_sha256=source,

        cache_sha256=cache_hash,

        sampled_frames=previous["sampled_frames"],

        roles_sha256=previous["roles_sha256"],

        embeddings_sha256=previous["embeddings_sha256"],

        embedding_crops=len(ids),

        classified_track_ids=len(groups),

        filtered_track_ids=len(roles),

        cache_load_seconds=round(
            load_seconds, 3
        ),

        weighted_aggregation_seconds=round(
            aggregation_seconds, 3
        ),

        cached_classification_seconds=round(

            load_seconds + aggregation_seconds,

            3
        ),

        estimated_uncached_classification_seconds=round(

            previous["role_seconds"]

            + previous["embedding_seconds"]

            + aggregation_seconds,

            3
        ),

        note=(

            "C reproduced before D. "

            "Same crops, embeddings, role filter "

            "and K-means. "

            "Size/sharpness weighted mean only. "

            "Uncached runtime is estimated using "

            "C stage times, excludes model loading; "

            "cached runtime is measured."
        )
    )

    save(

        folder / "experiment_D.json",

        result
    )

    print(json.dumps(result, indent=2))

    print(

        "Output:",

        folder / "experiment_D.json"
    )


if __name__ == "__main__":

    main()