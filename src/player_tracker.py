# Purpose: Track individual people across consecutive
# football video frames using YOLO and ByteTrack.

from ultralytics import YOLO


class PlayerTracker:
    def __init__(
        self,
        model_path="yolo11s.pt",
        confidence=0.10,
        imgsz=1280
    ):
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.imgsz = imgsz

    def track(self, frame):
        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=self.confidence,
            imgsz=self.imgsz,
            device="cpu",
            verbose=False
        )

        tracked_players = []

        boxes = results[0].boxes

        if boxes is None or boxes.id is None:
            return tracked_players

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            track_id = int(box.id[0].item())

            confidence = box.conf[0].item()

            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            foot_x = center_x
            foot_y = y2

            tracked_players.append({
                "track_id": track_id,
                "bbox": [x1, y1, x2, y2],
                "confidence": confidence,
                "center": (center_x, center_y),
                "foot_position": (foot_x, foot_y)
            })

        return tracked_players