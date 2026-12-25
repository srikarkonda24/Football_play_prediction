# Purpose: Test interactive player segmentation using MobileSAM
# Algorithm: Load image -> generate image embeddings ->
# receive user clicks -> predict mask -> display segmentation

import cv2
import numpy as np

from time import perf_counter
from ultralytics.models.sam import Predictor as SAMPredictor


IMAGE_PATH = "data/processed/evaluation_frames/frame_0001.png"

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

height, width = image.shape[:2]

display_width = 1400
display_height = round(height * display_width / width)

points = []
labels = []

preview = image.copy()

print("Loading MobileSAM...")

predictor = SAMPredictor(
    overrides={
        "model": "mobile_sam.pt",
        "task": "segment",
        "mode": "predict",
        "imgsz": 1024,
        "device": "cpu",
        "verbose": False
    }
)

start = perf_counter()

predictor.set_image(image)

print(f"Image setup time: {perf_counter() - start:.2f}s")


def predict_mask():
    global preview

    preview = image.copy()

    if not points:
        return

    start = perf_counter()

    results = predictor(
        points=[points],
        labels=[labels]
    )

    elapsed = perf_counter() - start

    print(f"Prediction time: {elapsed * 1000:.2f} ms")

    if results[0].masks is None or len(results[0].masks) == 0:
        print("No mask detected")
        return

    mask = results[0].masks.data[0].cpu().numpy()

    mask = cv2.resize(
        mask.astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    overlay = image.copy()

    overlay[mask > 0] = (0, 255, 0)

    preview = cv2.addWeighted(
        image, 0.55,
        overlay, 0.45,
        0
    )

    if np.any(mask):
        x, y, w, h = cv2.boundingRect(mask)

        cv2.rectangle(
            preview,
            (x, y),
            (x + w - 1, y + h - 1),
            (0, 255, 255),
            2
        )

    for point, label in zip(points, labels):
        color = (255, 0, 0) if label == 1 else (0, 0, 255)

        cv2.circle(
            preview,
            tuple(point),
            6,
            color,
            -1
        )


def mouse_callback(event, x, y, flags, param):

    original_x = int(x * width / display_width)
    original_y = int(y * height / display_height)

    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([original_x, original_y])
        labels.append(1)
        predict_mask()

    elif event == cv2.EVENT_RBUTTONDOWN and points:
        points.append([original_x, original_y])
        labels.append(0)
        predict_mask()


window = "MobileSAM Player Segmentation"

cv2.namedWindow(window)
cv2.setMouseCallback(window, mouse_callback)

print("Left click: Include")
print("Right click: Exclude")
print("U: Undo | R: Reset | Q: Quit")

while True:
    display = cv2.resize(
        preview,
        (display_width, display_height)
    )

    cv2.imshow(window, display)

    key = cv2.waitKey(20) & 0xFF

    if key == ord("r"):
        points.clear()
        labels.clear()
        preview = image.copy()

    elif key == ord("u") and points:
        points.pop()
        labels.pop()
        predict_mask()

    elif key == ord("q"):
        break

predictor.reset_image()
cv2.destroyAllWindows()