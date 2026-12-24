# Purpose: Coordinate the video processing pipeline
# Algorithm: Read frame -> process frame -> write frame -> repeat
# Measure total execution time, throughput and average frame time

from video_reader import VideoReader
from video_writer import VideoWriter
from frame_processor import FrameProcessor
from time import perf_counter


def main():
    input_path = "data/raw/play_01.mp4"
    output_path = "data/processed/play_01_processed.mp4"

    start_time = perf_counter()

    reader = VideoReader(input_path)
    writer = None
    processor = FrameProcessor()
    frame_count = 0

    try:
        writer = VideoWriter(
            output_path,
            reader.fps,
            reader.width,
            reader.height
        )

        while True:
            success, frame = reader.read_frame()

            if not success:
                break

            frame_count += 1

            processed_frame = processor.process_frame(
                frame, frame_count
            )

            writer.write_frame(processed_frame)

    finally:
        reader.release()

        if writer is not None:
            writer.release()

    elapsed_time = perf_counter() - start_time

    if frame_count == 0:
        raise RuntimeError("No frames were processed")

    processing_fps = frame_count / elapsed_time
    average_frame_time = (elapsed_time / frame_count) * 1000

    print("\n--- Performance Report ---")
    print(f"Resolution: {reader.width} x {reader.height}")
    print(f"Source FPS: {reader.fps}")
    print(f"Frames processed: {frame_count}")
    print(f"Execution time: {elapsed_time:.2f} seconds")
    print(f"Processing FPS: {processing_fps:.2f}")
    print(f"Average frame time: {average_frame_time:.2f} ms")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()