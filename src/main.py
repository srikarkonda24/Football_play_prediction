
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

# Purpose: Coordinate the video processing pipeline
# Algorithm: Read frame -> process frame -> write frame -> repeat
# Measure total execution time, throughput and average frame time

from src.utils.video_reader import VideoReader
from src.utils.video_writer import VideoWriter
from src.utils.frame_processor import FrameProcessor
from time import perf_counter
from pathlib import Path


def main():

    # Change this variable to test different plays.
    play_name = "play_03"

    input_path = f"data/raw/{play_name}.mp4"
    output_path = f"data/processed/{play_name}_processed.mp4"

    # Verify input video exists.
    if not Path(input_path).is_file():
        raise FileNotFoundError(
            f"Video not found: {input_path}"
        )

    # Ensure output directory exists.
    Path("data/processed").mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n--- Starting Video Analysis ---")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")

    start_time = perf_counter()

    reader = VideoReader(input_path)
    writer = None
    frame_count = 0

    try:

        processor = FrameProcessor()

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
                frame,
                frame_count
            )

            writer.write_frame(processed_frame)

            # Display progress every 30 frames.
            if frame_count % 30 == 0:

                elapsed = perf_counter() - start_time

                current_fps = frame_count / elapsed

                print(
                    f"Frames processed: {frame_count} | "
                    f"Elapsed: {elapsed:.2f}s | "
                    f"FPS: {current_fps:.2f}"
                )

    finally:

        reader.release()

        if writer is not None:
            writer.release()

    elapsed_time = perf_counter() - start_time

    if frame_count == 0:
        raise RuntimeError("No frames were processed")

    processing_fps = frame_count / elapsed_time

    average_frame_time = (
        elapsed_time / frame_count
    ) * 1000

    video_duration = frame_count / reader.fps

    print("\n--- Performance Report ---")
    print(f"Video: {play_name}")
    print(f"Resolution: {reader.width} x {reader.height}")
    print(f"Source FPS: {reader.fps}")
    print(f"Video duration: {video_duration:.2f} seconds")
    print(f"Frames processed: {frame_count}")
    print(f"Execution time: {elapsed_time:.2f} seconds")
    print(f"Processing FPS: {processing_fps:.2f}")
    print(f"Average frame time: {average_frame_time:.2f} ms")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()