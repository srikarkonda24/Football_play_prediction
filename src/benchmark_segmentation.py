import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()

    cap = cv2.VideoCapture(str(args.video))

    if not cap.isOpened():
        raise RuntimeError("Could not open video")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0 or args.samples <= 0:
        raise ValueError("Invalid frame or sample count")

    sample_count = min(args.samples, total)

    samples = {
        int((i + 0.5) * total / sample_count) + 1
        for i in range(sample_count)
    }

    out = (
        Path("benchmarks/segmentation_preview")
        / args.video.stem
    )

    out.mkdir(parents=True, exist_ok=True)

    print("Loading segmentation model...")
    model = YOLO("yolo11s-seg.pt")

    timings = []
    frame_number = 0

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        frame_number += 1

        if frame_number not in samples:
            continue

        start = time.perf_counter()

        result = model.predict(
            frame,
            imgsz=1280,
            conf=0.10,
            classes=[0],
            retina_masks=True,
            device="cpu",
            verbose=False
        )[0]

        elapsed = time.perf_counter() - start
        timings.append(elapsed)

        # Original footage with boxes and masks.
        overlay = result.plot(labels=False, conf=False)

        # Preserve original player pixels only.
        isolated = np.zeros_like(frame)

        if result.masks is not None:
            masks = result.masks.data.cpu().numpy()

            combined = np.any(masks > 0.5, axis=0)

            isolated[combined] = frame[combined]

            mask_count = len(masks)
        else:
            mask_count = 0

        # Save both visualizations.
        filename = f"frame_{frame_number:04d}"

        cv2.imwrite(
            str(out / f"{filename}_overlay.png"),
            overlay
        )

        cv2.imwrite(
            str(out / f"{filename}_isolated.png"),
            isolated
        )

        print(
            f"Frame {frame_number} | "
            f"Masks: {mask_count} | "
            f"Runtime: {elapsed:.3f}s"
        )

        if frame_number >= max(samples):
            break

    cap.release()

    if timings:
        print(f"Average seconds/frame: {np.mean(timings):.3f}")
        print(f"Processed samples: {len(timings)}")

    print(f"Output: {out}")


if __name__ == "__main__":
    main()