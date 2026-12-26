
# Package entry-point compatibility (direct invocation and python -m).
if not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import hashlib
import inspect
import json
import os

from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.tracking.player_tracker import PlayerTracker


def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


class CachedPlayerTracker:

    def __init__(self, video_path, expected_frames):

        self.expected_frames = int(expected_frames)

        if self.expected_frames <= 0:
            raise ValueError("Cannot determine source frame count")

        video_path = Path(video_path)

        cache_dir = Path("data/cache")
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Identify the existing model configuration.

        params = inspect.signature(
            PlayerTracker
        ).parameters

        weights = Path(
            params["model_path"].default
        )

        if not weights.is_file():

            raise FileNotFoundError(
                f"Expected local tracker weights: {weights}"
            )

        package_root = Path(
            find_spec("ultralytics").origin
        ).parent

        tracker_yaml = (
            package_root / "cfg/trackers/bytetrack.yaml"
        )

        if not tracker_yaml.is_file():

            raise FileNotFoundError(
                f"Cannot locate ByteTrack configuration: "
                f"{tracker_yaml}"
            )

        local_yaml = Path("bytetrack.yaml")

        # Identify exactly which video and tracking
        # configuration generated the cached results.

        signature = {
            "schema": 1,
            "video_sha256": file_hash(video_path),

            "tracker_sha256": file_hash(
                inspect.getfile(PlayerTracker)
            ),

            "weights_sha256": file_hash(weights),

            "bytetrack_sha256": file_hash(tracker_yaml),

            "local_bytetrack_sha256": (
                file_hash(local_yaml)
                if local_yaml.is_file()
                else None
            ),

            "ultralytics_version": version("ultralytics"),
            "torch_version": version("torch"),
            "frames": self.expected_frames
        }

        self.signature = signature

        key = hashlib.sha256(
            json.dumps(
                signature,
                sort_keys=True
            ).encode("utf-8")
        ).hexdigest()[:20]

        self.path = (
            cache_dir / f"{video_path.stem}_{key}.json"
        )

        self.index = 0
        self.frames = []
        self.tracker = None
        self.cache_hit = False

        # Check whether compatible cached results exist.

        if self.path.exists():

            try:

                data = json.loads(
                    self.path.read_text(encoding="utf-8")
                )

                if (
                    data["signature"] == self.signature

                    and len(data["frames"])
                    == self.expected_frames

                    and all(
                        isinstance(f, list)
                        for f in data["frames"]
                    )
                ):

                    self.frames = data["frames"]

                    self.cache_hit = True

            except (OSError, ValueError, KeyError, TypeError):

                print("Invalid cache. Rebuilding.")

        if self.cache_hit:

            print(f"TRACK CACHE HIT: {self.path}")

        else:

            print(
                "TRACK CACHE MISS: running YOLO + ByteTrack"
            )

            self.tracker = PlayerTracker()

    def track(self, frame):

        if self.index >= self.expected_frames:

            raise RuntimeError(
                "More frames than expected; check source"
            )

        if self.cache_hit:

            results = self.frames[self.index]

        else:

            results = self.tracker.track(frame)

            results = json.loads(
                json.dumps(results, allow_nan=False)
            )

            self.frames.append(results)

        self.index += 1

        return results

    def finish(self):

        if self.index != self.expected_frames:

            raise RuntimeError(
                "Incomplete video run; no cache saved "
                f"({self.index}/{self.expected_frames} frames)"
            )

        if self.cache_hit:

            print(
                f"Replayed {self.index} cached frames"
            )

            return

        # Only save completed tracking runs.

        tmp = None

        try:

            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                suffix=".tmp",
                delete=False
            ) as file:

                tmp = Path(file.name)

                json.dump(
                    {
                        "signature": self.signature,
                        "frames": self.frames
                    },
                    file,
                    allow_nan=False,
                    separators=(",", ":")
                )

            os.replace(tmp, self.path)

        finally:

            if tmp is not None and tmp.exists():

                tmp.unlink()

        print(
            f"Saved {self.index} tracked frames: "
            f"{self.path}"
        )