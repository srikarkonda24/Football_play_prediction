"""Integrated E4 reconstruction candidate; original pipeline stays unchanged."""

# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from src.utils.source_paths import source_path


import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from ultralytics import YOLO

from src.reconstruction.reconstruct_play_auto import map_tracks, viewport, uniform_clusters
from src.experiments.benchmark_team_roles import identify_roles, role_metrics
from src.experiments.benchmark_team_classifier import sha, score
from src.experiments.benchmark_team_segmentation import match_boxes, four_features, cluster


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ==========================================================
# E4 TEAM CLASSIFICATION
# ==========================================================

def classify(video, frames, roles, indices):

    start = perf_counter()

    model = YOLO("yolo11s-seg.pt")

    load_seconds = perf_counter() - start

    features = defaultdict(list)
    diagnostics = []

    cap = cv2.VideoCapture(str(video))

    try:

        if not cap.isOpened():
            raise RuntimeError("Cannot open source")

        for i in range(max(indices) + 1):

            ok, image = cap.read()

            if not ok:
                raise RuntimeError(f"Video ended at frame {i+1}")

            if i not in indices:
                continue

            t = perf_counter()

            result = model.predict(
                image,
                imgsz=1280,
                conf=.10,
                classes=[0],
                retina_masks=True,
                device="cpu",
                verbose=False
            )[0]

            inference = perf_counter() - t

            boxes = result.boxes.xyxy.cpu().numpy()

            matches = match_boxes(
                [p["bbox"] for p in frames[i]],
                boxes
            )

            if result.masks is None:

                matches = []

            elif tuple(result.masks.data.shape[1:]) != image.shape[:2]:

                raise RuntimeError(
                    "Mask dimensions differ from source"
                )

            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

            valid = 0
            t = perf_counter()

            for a, b, _ in matches:

                player = frames[i][a]

                identity = int(player["track_id"])

                if identity in roles:
                    continue

                mask = result.masks.data[b].cpu().numpy() > .5

                vectors = four_features(
                    lab,
                    mask,
                    player["bbox"]
                )

                if any(v is None for v in vectors):
                    continue

                # E4 = segmented torso
                features[identity].append(vectors[3])

                valid += 1

            diagnostics.append(dict(
                frame=i+1,
                cached=len(frames[i]),
                masks=len(boxes),
                matched=len(matches),
                valid=valid,
                prediction_seconds=inference,
                extraction_seconds=perf_counter()-t
            ))

            print(
                f"E4 frame {i+1}: {valid} valid crops",
                flush=True
            )

    finally:

        cap.release()

    t = perf_counter()

    groups = cluster(features)

    return groups, dict(

        model_load_seconds=load_seconds,

        clustering_seconds=perf_counter()-t,

        classification_seconds=perf_counter()-start,

        samples_per_track={
            k:len(v) for k,v in features.items()
        },

        frame_diagnostics=diagnostics,

        weights_sha256=sha(Path(model.ckpt_path))
        if getattr(model, "ckpt_path", None)
        and Path(model.ckpt_path).is_file()
        else None

    )


# ==========================================================
# VIDEO RECONSTRUCTION
# ==========================================================

def render(
    video,
    path,
    frames,
    obs,
    geometry,
    groups,
    roles,
    fps
):

    W, H, GH = 1080, 608, 660

    colors = {
        0:(240,130,20),
        1:(45,55,245),
        -1:(155,155,155)
    }

    yellow = (0,210,240)

    cap = cv2.VideoCapture(str(video))

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (W, H+GH)
    )

    view = viewport(obs)

    history = defaultdict(list)

    def color(k):

        if k in roles:
            return yellow

        return colors[groups.get(k,-1)]

    def text(img,s,xy,scale=.52,c=(45,45,45)):

        cv2.putText(
            img,
            str(s),
            xy,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            c,
            1,
            cv2.LINE_AA
        )

    try:

        if not cap.isOpened() or not writer.isOpened():

            raise RuntimeError(
                "Cannot open render input/output"
            )

        for n, players in enumerate(frames, 1):

            ok, image = cap.read()

            if not ok:
                raise RuntimeError(f"Video ended at frame {n}")

            h,w = image.shape[:2]

            z = min(W/w,H/h)

            rw,rh = round(w*z),round(h*z)

            ox,oy = (W-rw)//2,(H-rh)//2

            raw = np.zeros((H,W,3),np.uint8)

            raw[oy:oy+rh,ox:ox+rw] = cv2.resize(
                image,
                (rw,rh)
            )

            # Draw classified player boxes.

            for player in players:

                k = int(player["track_id"])

                x1,y1,x2,y2 = player["bbox"]

                a = (
                    round(ox+x1*z),
                    round(oy+y1*z)
                )

                b = (
                    round(ox+x2*z),
                    round(oy+y2*z)
                )

                cv2.rectangle(
                    raw,
                    a,
                    b,
                    color(k),
                    2
                )

                text(
                    raw,
                    k,
                    (a[0],max(15,a[1]-4)),
                    .45,
                    color(k)
                )

            # Create top-down reconstruction.

            g = np.full((GH,W,3),250,np.uint8)

            text(
                g,
                f"PLAY RECONSTRUCTION | Frame {n}/{len(frames)}",
                (24,30),
                .8
            )

            text(
                g,
                f"{len(obs[n])} mapped / "
                f"{len(players)} detections | "
                f"{geometry[n]['status']}",
                (24,57)
            )

            if view is None:

                text(
                    g,
                    "No reliable field geometry",
                    (24,300),
                    .8
                )

            else:

                lo,hi = view

                scale = min(
                    900/(hi[0]-lo[0]),
                    500/(hi[1]-lo[1])
                )

                x0 = (
                    W-scale*(hi[0]-lo[0])
                )/2

                y0 = 85+(
                    500-scale*(hi[1]-lo[1])
                )/2

                def xy(p):

                    return (

                        round(
                            x0+(hi[0]-p[0])*scale
                        ),

                        round(
                            y0+(p[1]-lo[1])*scale
                        )

                    )

                # Five-yard grid.

                for x in np.arange(
                    lo[0],
                    hi[0]+.1,
                    5
                ):

                    a = xy((x,lo[1]))
                    b = xy((x,hi[1]))

                    cv2.line(
                        g,
                        a,
                        b,
                        (215,220,225),
                        1
                    )

                    text(
                        g,
                        f"{x:g}",
                        (b[0]-12,b[1]+18),
                        .42
                    )

                for y in np.arange(
                    lo[1],
                    hi[1]+.1,
                    5
                ):

                    a = xy((hi[0],y))
                    b = xy((lo[0],y))

                    cv2.line(
                        g,
                        a,
                        b,
                        (215,220,225),
                        1
                    )

                    text(
                        g,
                        f"{y:g}",
                        (a[0]-32,a[1]+4),
                        .42
                    )

                # Accumulate valid trajectories.

                for k,p in obs[n].items():

                    history[k].append((n,p))

                for k,points in history.items():

                    for a,b in zip(
                        points,
                        points[1:]
                    ):

                        if b[0] == a[0]+1:

                            cv2.line(
                                g,
                                xy(a[1]),
                                xy(b[1]),
                                color(k),
                                1
                            )

                # Draw current player positions.

                for k,p in obs[n].items():

                    q = xy(p)

                    cv2.circle(
                        g,
                        q,
                        6,
                        color(k),
                        -1
                    )

                    text(
                        g,
                        k,
                        (q[0]+8,q[1]-5),
                        .42
                    )

            text(
                g,
                "Relative yards | Blue/red = arbitrary clusters | "
                "Gray = unknown | Yellow = role guess",
                (24,620)
            )

            text(
                g,
                "Team names and possession NOT inferred",
                (24,644)
            )

            writer.write(
                np.vstack((raw,g))
            )

    finally:

        cap.release()
        writer.release()


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def main():

    p = argparse.ArgumentParser(
        description=__doc__
    )

    p.add_argument("video",type=Path)

    p.add_argument("--cache",type=Path)

    p.add_argument(
        "--reuse-geometry",
        action="store_true"
    )

    p.add_argument(
        "--classifier",
        choices=("e4","original"),
        default="e4"
    )

    p.add_argument(
        "--team-stride",
        type=int,
        default=0,
        help="0 = original five sample frames; "
             "positive = also sample every N frames"
    )

    args = p.parse_args()

    if args.team_stride < 0:

        p.error("--team-stride cannot be negative")

    start = perf_counter()

    video = args.video.resolve(strict=True)

    root = Path.cwd()


    stamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    out = (
        root
        / "benchmarks"
        / "integrated_e4"
        / f"{video.stem}_{args.classifier}_{stamp}"
    )

    out.mkdir(
        parents=True,
        exist_ok=False
    )

    save(
        out/"run_config.json",
        dict(
            video=str(video),
            classifier=args.classifier,
            cache=str(args.cache) if args.cache else None,
            reuse_geometry=args.reuse_geometry,
            team_stride=args.team_stride,
            utc=stamp
        )
    )

    print("Run folder:",out,flush=True)

    # ======================================================
    # STAGE 1: PLAYER TRACKING
    # ======================================================

    cap = cv2.VideoCapture(str(video))

    try:

        if not cap.isOpened():

            raise RuntimeError("Cannot open video")

        count = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = cap.get(cv2.CAP_PROP_FPS)

        sw = cap.get(cv2.CAP_PROP_FRAME_WIDTH)

        sh = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

        if min(count,fps,sw,sh) <= 0:

            raise ValueError("Invalid video metadata")

        if args.cache is None:

            from src.tracking.cached_player_tracker import CachedPlayerTracker

            tracker = CachedPlayerTracker(
                video,
                count
            )

            for n in range(count):

                ok,image = cap.read()

                if not ok:

                    raise RuntimeError(
                        f"Video ended at frame {n+1}"
                    )

                tracker.track(image)

            tracker.finish()

            cache_path = Path(
                tracker.path
            ).resolve()

        else:

            cache_path = args.cache.resolve(strict=True)

    finally:

        cap.release()

    cache = read(cache_path)

    source_hash = sha(video)

    cache_hash = sha(cache_path)

    frames = cache["frames"]

    if (
        len(frames)!=count
        or cache["signature"]["video_sha256"]!=source_hash
    ):

        raise ValueError(
            "Cache does not match video"
        )

    tracking_seconds = perf_counter()-start

    t = perf_counter()

    # ======================================================
    # STAGE 2: FIELD CALIBRATION
    # ======================================================

    # Fresh geometry runs are isolated from original benchmarks.

    geo_root = root if args.reuse_geometry else out

    field_path = (
        geo_root
        / "data"
        / "processed"
        / "field_geometry"
        / f"{video.stem}_geometry.json"
    )

    temporal_path = (
        geo_root
        / "benchmarks"
        / "auto_temporal_calibration_v2"
        / video.stem
        / "temporal_geometry.json"
    )

    def run(script,*arguments):

        subprocess.run(
            [
                sys.executable,
                str(source_path(script)),
                *map(str,arguments)
            ],
            cwd=geo_root,
            check=True
        )

    if not args.reuse_geometry:

        run(
            "auto_field_calibration_test.py",
            video,
            "--samples",
            5
        )

        run(
            "auto_field_geometry.py",
            geo_root
            / "benchmarks"
            / "auto_field_markings"
            / video.stem
            / "candidates.json"
        )

    field = read(field_path)

    anchors = [
        r for r in field["frames"]
        if r["status"]=="relative_candidate"
    ]

    if anchors:

        if not args.reuse_geometry:

            run(
                "auto_temporal_calibration_v2.py",
                video,
                field_path,
                "--cache",
                cache_path
            )

        temporal = read(temporal_path)

        geometry = {
            int(r["frame"]):r
            for r in temporal["frames"]
        }

        if (
            temporal["summary"]["source_sha256"]!=source_hash
            or set(geometry)!=set(range(1,count+1))
        ):

            raise ValueError(
                "Geometry does not match video"
            )

        anchor = next(
            r for r in anchors
            if r["frame"]==
            temporal["summary"]["automatic_anchor_frame"]
        )

        aw = anchor["analysis_width"]

        ah = anchor["analysis_height"]

    else:

        temporal = None

        geometry = {

            n:{
                "status":"unmapped",
                "H_pixel_to_relative_yards":None
            }

            for n in range(1,count+1)

        }

        aw,ah = sw,sh

    geometry_seconds = perf_counter()-t

    # ======================================================
    # STAGE 3: ROLE FILTERING
    # ======================================================

    t = perf_counter()

    roles = identify_roles(
        cv2,
        video,
        frames,
        field,
        temporal
    ) if temporal else {}

    role_seconds = perf_counter()-t

    if not temporal:

        print(
            "WARNING: No geometry anchor; no role filter."
        )

    # ======================================================
    # STAGE 4: TEAM CLASSIFICATION
    # ======================================================

    indices = {

        min(
            count-1,
            int((i+.5)*count/5)
        )

        for i in range(5)

    }

    eval_indices = sorted(indices)

    if args.team_stride:

        indices.update(
            range(0,count,args.team_stride)
        )

    if args.classifier=="e4":

        groups,details = classify(
            video,
            frames,
            roles,
            indices
        )

    else:

        t = perf_counter()

        groups = uniform_clusters(

            cv2,

            video,

            [

                [

                    p for p in f

                    if int(p["track_id"]) not in roles

                ]

                for f in frames

            ]

        )

        details = {
            "classification_seconds":perf_counter()-t
        }

    # Freeze predictions before accessing evaluation labels.

    save(

        out/"predictions.json",

        {
            "groups":groups,
            "roles":roles,
            "source_sha256":source_hash,
            "cache_sha256":cache_hash
        }

    )

    # ======================================================
    # STAGE 5: PLAY RECONSTRUCTION
    # ======================================================

    obs = map_tracks(
        frames,
        geometry,
        aw,
        ah,
        sw,
        sh
    )

    t = perf_counter()

    render(
        video,
        out/"reconstruction.mp4",
        frames,
        obs,
        geometry,
        groups,
        roles,
        fps
    )

    render_seconds = perf_counter()-t

    # ======================================================
    # STAGE 6: EXPORT TRACKING DATA
    # ======================================================

    with (out/"tracks.csv").open(
        "x",
        newline="",
        encoding="utf-8"
    ) as f:

        w = csv.writer(f)

        w.writerow([

            "frame",

            "track_id",

            "cluster",

            "role_guess",

            "x_relative_yd",

            "y_relative_yd"

        ])

        for n,players in enumerate(frames,1):

            for player in players:

                k = int(player["track_id"])

                w.writerow([

                    n,

                    k,

                    groups.get(k,-1),

                    roles.get(k,"unknown"),

                    *obs[n].get(k,("",""))

                ])

    # ======================================================
    # STAGE 7: BENCHMARK RESULTS
    # ======================================================

    total = sum(map(len,frames))

    assigned = sum(

        int(p["track_id"]) in groups

        for f in frames

        for p in f

    )

    mapped = sum(map(len,obs.values()))

    summary = dict(

        source_sha256=source_hash,

        cache_sha256=cache_hash,

        script_sha256=sha(Path(__file__)),

        classifier=args.classifier,

        dependency_hashes={

            name:sha(source_path(name))

            for name in (

                "reconstruct_play_auto.py",

                "benchmark_team_roles.py",

                "benchmark_team_segmentation.py",

                "benchmark_team_classifier.py"

            )

        },

        settings=dict(

            model="yolo11s-seg.pt",

            imgsz=1280,

            conf=.10,

            device="cpu",

            retina_masks=True,

            match_iou=.50,

            team_stride=args.team_stride

        ),

        reused_geometry=args.reuse_geometry,

        field_sha256=sha(field_path),

        temporal_sha256=sha(temporal_path)
        if temporal else None,

        role_filter="B_heuristics"
        if temporal else "unfiltered",

        frames=count,

        fps=fps,

        source_seconds=count/fps,

        detections=total,

        assigned_observations=assigned,

        assignment_coverage_percent=(
            100*assigned/max(1,total)
        ),

        mapped_observations=mapped,

        calibrated_frames=sum(

            r["H_pixel_to_relative_yards"] is not None

            for r in geometry.values()

        ),

        classified_track_ids=len(groups),

        filtered_track_ids=len(roles),

        sampled_frames=[

            i+1 for i in sorted(indices)

        ] if args.classifier=="e4" else None,

        tracking_or_cache_seconds=tracking_seconds,

        geometry_seconds=geometry_seconds,

        role_seconds=role_seconds,

        render_seconds=render_seconds,

        details=details

    )

    # ======================================================
    # STAGE 8: EVALUATE AGAINST GROUND TRUTH
    # ======================================================

    folder = (

        root

        / "benchmarks"

        / "team_classification"

        / f"{video.stem}_{source_hash[:12]}_{cache_hash[:8]}"

    )

    label_path = folder/"labels.json"

    if label_path.is_file():

        labels = read(label_path)

        rows = [

            dict(

                frame=i+1,

                track_id=int(x["track_id"]),

                label=labels.get(f"{i+1}:{j}")

            )

            for i in eval_indices

            for j,x in enumerate(frames[i])

        ]

        if all(

            r["label"] in (

                "A",

                "B",

                "referee",

                "other",

                "unknown"

            )

            for r in rows

        ) and rows:

            summary["evaluation"] = score(
                rows,
                groups
            )

            summary["evaluation"].update(
                role_metrics(rows,roles)
            )

            summary["labels_sha256"] = sha(
                label_path
            )

        else:

            summary["evaluation"] = (
                "Incomplete labels; skipped"
            )

    else:

        summary["evaluation"] = (
            "No labels; accuracy not measured"
        )

    summary["total_seconds"] = (
        perf_counter()-start
    )

    summary["processing_fps"] = (
        count/summary["total_seconds"]
    )

    summary["seconds_per_video_second"] = (
        summary["total_seconds"]/(count/fps)
    )

    summary["note"] = (
        "Cluster IDs are arbitrary; scores use one "
        "clip-global alignment. Coverage is not "
        "detection or tracking accuracy."
    )

    save(
        out/"summary.json",
        summary
    )

    print(
        json.dumps(summary,indent=2)
    )

    print(
        "Video:",
        out/"reconstruction.mp4"
    )


if __name__=="__main__":

    main()