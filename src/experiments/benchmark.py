
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

# Purpose: Benchmark video processing performance
# Algorithm: Warm up -> run multiple trials -> collect metrics
# -> calculate statistics -> export results

import csv
import statistics
import psutil

from pathlib import Path
from time import perf_counter

from src.utils.video_reader import VideoReader
from src.utils.video_writer import VideoWriter
from src.utils.frame_processor import FrameProcessor


def run_benchmark(input_path, output_path):
    process = psutil.Process()

    frame_count = 0
    peak_memory = 0

    read_time = 0
    process_time = 0
    write_time = 0

    start_time = perf_counter()

    reader = VideoReader(input_path)
    processor = FrameProcessor()
    writer = None

    try:
        writer = VideoWriter(
            output_path,
            reader.fps,
            reader.width,
            reader.height
        )

        while True:
            start = perf_counter()
            success, frame = reader.read_frame()
            read_time += perf_counter() - start

            if not success:
                break

            frame_count += 1

            start = perf_counter()
            processed_frame = processor.process_frame(
                frame, frame_count
            )
            process_time += perf_counter() - start

            start = perf_counter()
            writer.write_frame(processed_frame)
            write_time += perf_counter() - start

            memory = process.memory_info().rss / 1_000_000
            peak_memory = max(peak_memory, memory)

    finally:
        reader.release()

        if writer is not None:
            writer.release()

    elapsed_time = perf_counter() - start_time

    if frame_count == 0:
        raise RuntimeError("No frames processed")

    return {
        "frames": frame_count,
        "execution_time_s": elapsed_time,
        "processing_fps": frame_count / elapsed_time,
        "average_frame_ms": elapsed_time / frame_count * 1000,
        "read_time_s": read_time,
        "process_time_s": process_time,
        "write_time_s": write_time,
        "sampled_peak_ram_mb": peak_memory
    }


def main():
    input_path = "data/raw/play_01.mp4"
    output_path = "data/processed/benchmark_output.mp4"

    num_runs = 5
    results = []

    print("Performing warm-up run...")
    run_benchmark(input_path, output_path)

    for i in range(num_runs):
        print(f"Running benchmark {i + 1}/{num_runs}")

        result = run_benchmark(input_path, output_path)
        results.append(result)

    print("\n--- Benchmark Summary ---")

    for metric in results[0]:
        values = [result[metric] for result in results]

        print(f"\n{metric}")
        print(f"Mean: {statistics.mean(values):.2f}")
        print(f"Median: {statistics.median(values):.2f}")
        print(f"Std Dev: {statistics.stdev(values):.2f}")

    Path("benchmarks").mkdir(exist_ok=True)

    csv_path = "benchmarks/v0.1_baseline.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {csv_path}")


if __name__ == "__main__":
    main()