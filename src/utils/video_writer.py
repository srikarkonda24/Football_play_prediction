# Purpose: Export processed frames into a new video
# Algorithm: Initialize video writer -> write frames -> release resources

import cv2
from pathlib import Path


class VideoWriter:
    def __init__(self, output_path, fps, width, height):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        self.writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps,
            (width, height)
        )

        if not self.writer.isOpened():
            raise ValueError(f"Unable to create video: {output_path}")

    def write_frame(self, frame):
        self.writer.write(frame)

    def release(self):
        self.writer.release()