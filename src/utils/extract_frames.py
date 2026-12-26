
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

# Purpose: Extract representative frames for accuracy evaluation
# Algorithm: Select evenly spaced frames -> read video
# -> save selected frames as individual images

import cv2
import numpy as np
from pathlib import Path

from src.utils.video_reader import VideoReader


def extract_frames(video_path, output_dir, num_frames=20):
    reader = VideoReader(video_path)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        frame_indices = set(
            np.linspace(
                1,
                reader.total_frames,
                num_frames,
                dtype=int
            )
        )

        frame_number = 0
        saved_count = 0

        while True:
            success, frame = reader.read_frame()

            if not success:
                break

            frame_number += 1

            if frame_number in frame_indices:
                filename = output_dir / f"frame_{frame_number:04d}.png"

                if not cv2.imwrite(str(filename), frame):
                    raise RuntimeError(f"Failed to save {filename}")

                saved_count += 1
                print(f"Saved {filename}")

        print(f"\nExtracted {saved_count} frames")

    finally:
        reader.release()


if __name__ == "__main__":
    extract_frames(
        "data/raw/play_01.mp4",
        "data/processed/evaluation_frames"
    )