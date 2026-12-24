# Purpose: imports football footage and extracts individual frames

#Algo
#Opens video file -> validates video opened successfully -> extracts video metadata -> reads individual frames

import cv2


class VideoReader:
    def __init__(self, video_path):
        self.cap = cv2.VideoCapture(str(video_path))

        if not self.cap.isOpened():
            raise ValueError(f"Unable to open video: {video_path}")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def read_frame(self):
        return self.cap.read()

    def release(self):
        self.cap.release()