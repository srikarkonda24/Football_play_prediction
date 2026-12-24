# Purpose: Process individual video frames
# Algorithm: Receive frame -> overlay frame number -> return frame

import cv2


class FrameProcessor:
    def process_frame(self, frame, frame_number):
        cv2.putText(
            frame,
            f"Frame: {frame_number}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

        return frame