# Purpose: Detect people in football footage using YOLO.
# Allows configurable model size, confidence and inference resolution.

from ultralytics import YOLO


class PlayerDetector:
    def __init__(
        self,
        model_path="yolo11n.pt",
        confidence=0.30,
        imgsz=640
    ):
        self.model_path = model_path
        self.confidence = confidence
        self.imgsz = imgsz

        self.model = YOLO(model_path)

    def detect(self, frame):
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            classes=[0],
            imgsz=self.imgsz,
            device="cpu",
            verbose=False
        )

        detections = []

        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            confidence = box.conf[0].item()

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "confidence": confidence
            })

        return detections