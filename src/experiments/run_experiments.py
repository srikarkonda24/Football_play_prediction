
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

# Purpose: Automatically benchmark detection configurations
# against manually annotated ground truth.

import csv
import json
import time
from datetime import datetime
from pathlib import Path

import cv2

from src.detection.player_detector import PlayerDetector
from src.evaluation.evaluate_detection import match_predictions, calculate_metrics


EXPERIMENTS = [
    {
        "name": "YOLO11x_1280",
        "model": "yolo11x.pt",
        "confidence": 0.30,
        "imgsz": 1280
    },
    {
        "name": "YOLO11x_1600",
        "model": "yolo11x.pt",
        "confidence": 0.30,
        "imgsz": 1600
    },
    {
        "name": "YOLO11x_1920",
        "model": "yolo11x.pt",
        "confidence": 0.30,
        "imgsz": 1920
    }
]

GROUND_TRUTH_DIR = Path(
    "data/processed/segmentation_ground_truth"
)

FRAMES_DIR = Path("data/processed/evaluation_frames")

IOU_THRESHOLD = 0.50


def load_dataset():
    dataset = []

    for file in sorted(GROUND_TRUTH_DIR.glob("*.json")):
        with open(file, "r", encoding="utf-8") as f:
            annotation = json.load(f)

        image_name = Path(annotation["image"]).name
        frame = cv2.imread(str(FRAMES_DIR / image_name))

        if frame is None:
            raise ValueError(f"Cannot load {image_name}")

        dataset.append({
            "image": image_name,
            "frame": frame,
            "boxes": annotation["boxes"]
        })

    if not dataset:
        raise ValueError("No ground truth annotations found.")

    return dataset


def run_experiment(config, dataset):
    print(f"\nRunning {config['name']}...")

    detector = PlayerDetector(
        model_path=config["model"],
        confidence=config["confidence"],
        imgsz=config["imgsz"]
    )

    # Warm up the model before measuring performance.
    detector.detect(dataset[0]["frame"])

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_time = 0
    matched_ious = []
    frame_results = []

    for sample in dataset:
        start = time.perf_counter()

        predictions = detector.detect(sample["frame"])

        elapsed = time.perf_counter() - start
        total_time += elapsed

        tp, fp, fn, ious = match_predictions(
            predictions,
            sample["boxes"],
            IOU_THRESHOLD
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

        matched_ious.extend(ious)

        precision, recall, f1 = calculate_metrics(tp, fp, fn)

        frame_results.append({
            "experiment": config["name"],
            "image": sample["image"],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "detection_ms": elapsed * 1000
        })

        print(
            f"{sample['image']} | "
            f"TP: {tp} | FP: {fp} | FN: {fn} | "
            f"Recall: {recall:.2%}"
        )

    precision, recall, f1 = calculate_metrics(
        total_tp, total_fp, total_fn
    )

    mean_iou = (
        sum(matched_ious) / len(matched_ious)
        if matched_ious else 0
    )

    result = {
        "experiment": config["name"],
        "model": config["model"],
        "imgsz": config["imgsz"],
        "confidence": config["confidence"],
        "iou_threshold": IOU_THRESHOLD,
        "frames": len(dataset),
        "ground_truth": total_tp + total_fn,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": mean_iou,
        "detection_fps": len(dataset) / total_time,
        "average_detection_ms": (
            total_time / len(dataset)
        ) * 1000
    }

    return result, frame_results


def save_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)


def main():
    dataset = load_dataset()

    print(f"Loaded {len(dataset)} annotated frames")
    print(
        f"Ground truth players: "
        f"{sum(len(s['boxes']) for s in dataset)}"
    )

    results = []
    all_frame_results = []

    for config in EXPERIMENTS:
        result, frame_results = run_experiment(
            config, dataset
        )

        results.append(result)
        all_frame_results.extend(frame_results)

    print("\n========== EXPERIMENT RESULTS ==========")

    for result in results:
        print(f"\nExperiment: {result['experiment']}")
        print(f"Precision: {result['precision']:.2%}")
        print(f"Recall: {result['recall']:.2%}")
        print(f"F1 Score: {result['f1']:.2%}")
        print(f"Mean IoU: {result['mean_iou']:.2%}")
        print(f"Detection FPS: {result['detection_fps']:.2f}")
        print(
            f"Detection time: "
            f"{result['average_detection_ms']:.2f} ms"
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    output_dir = Path("benchmarks/experiments") / timestamp
    output_dir.mkdir(parents=True, exist_ok=False)

    save_csv(output_dir / "summary.csv", results)

    save_csv(
        output_dir / "per_frame.csv",
        all_frame_results
    )

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()