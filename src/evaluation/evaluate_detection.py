
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

# Purpose: Evaluate player detection accuracy against ground truth
# Algorithm: Load annotations -> run YOLO -> calculate IoU
# -> match predictions -> calculate accuracy metrics -> export CSV

import cv2
import json
import csv

from pathlib import Path
from src.detection.player_detector import PlayerDetector


def calculate_iou(box_a, box_b):

    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])

    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = (
        (box_a[2] - box_a[0]) *
        (box_a[3] - box_a[1])
    )

    area_b = (
        (box_b[2] - box_b[0]) *
        (box_b[3] - box_b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


def calculate_metrics(tp, fp, fn):

    precision = tp / (tp + fp) if tp + fp else 0

    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return precision, recall, f1


def match_predictions(predictions, ground_truth, threshold=0.5):

    matched = set()

    true_positives = 0
    false_positives = 0

    matched_ious = []

    predictions = sorted(
        predictions,
        key=lambda detection: detection["confidence"],
        reverse=True
    )

    for prediction in predictions:

        best_iou = 0
        best_index = None

        for index, actual_box in enumerate(ground_truth):

            if index in matched:
                continue

            iou = calculate_iou(
                prediction["bbox"],
                actual_box
            )

            if iou > best_iou:
                best_iou = iou
                best_index = index

        if best_iou >= threshold and best_index is not None:

            matched.add(best_index)

            true_positives += 1

            matched_ious.append(best_iou)

        else:

            false_positives += 1

    false_negatives = len(ground_truth) - len(matched)

    return (
        true_positives,
        false_positives,
        false_negatives,
        matched_ious
    )


def main():

    image_dir = Path(
        "data/processed/evaluation_frames"
    )

    annotation_dir = Path(
        "data/processed/segmentation_ground_truth"
    )

    output_dir = Path("benchmarks")

    output_dir.mkdir(exist_ok=True)

    annotation_files = sorted(
        annotation_dir.glob("*.json")
    )

    if not annotation_files:
        raise FileNotFoundError("No annotations found.")

    detector = PlayerDetector(
        model_path="yolo11n.pt",
        confidence=0.30
    )

    total_tp = 0
    total_fp = 0
    total_fn = 0

    all_ious = []
    results = []

    for annotation_file in annotation_files:

        with open(annotation_file, "r") as file:
            annotation = json.load(file)

        image_path = image_dir / annotation["image"]

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Cannot read {image_path}")

        ground_truth = annotation["boxes"]

        if len(ground_truth) != annotation["player_count"]:
            raise ValueError(
                f"Incorrect annotation count: {annotation_file}"
            )

        predictions = detector.detect(image)

        tp, fp, fn, ious = match_predictions(
            predictions,
            ground_truth,
            threshold=0.5
        )

        precision, recall, f1 = calculate_metrics(
            tp, fp, fn
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

        all_ious.extend(ious)

        mean_iou = sum(ious) / len(ious) if ious else 0

        results.append({
            "frame": annotation["image"],
            "ground_truth": len(ground_truth),
            "predictions": len(predictions),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "mean_matched_iou": mean_iou
        })

        print(
            f"{annotation['image']} | "
            f"TP: {tp} | FP: {fp} | FN: {fn} | "
            f"Recall: {recall:.2%}"
        )

    precision, recall, f1 = calculate_metrics(
        total_tp,
        total_fp,
        total_fn
    )

    mean_iou = (
        sum(all_ious) / len(all_ious)
        if all_ious else 0
    )

    print("\n========== DETECTION REPORT ==========")

    print("Model: YOLO11n")
    print("Confidence threshold: 0.30")
    print("IoU threshold: 0.50")
    print("Inference image size: 640")

    print(f"Frames evaluated: {len(results)}")
    print(f"Ground truth players: {total_tp + total_fn}")
    print(f"Total predictions: {total_tp + total_fp}")

    print(f"True positives: {total_tp}")
    print(f"False positives: {total_fp}")
    print(f"False negatives: {total_fn}")

    print(f"Precision: {precision:.2%}")
    print(f"Recall: {recall:.2%}")
    print(f"F1 Score: {f1:.2%}")
    print(f"Mean matched IoU: {mean_iou:.2%}")

    csv_path = output_dir / "v0.2_detection_baseline.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {csv_path}")


if __name__ == "__main__":
    main()