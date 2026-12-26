"""Run existing experiments while preserving pre/post metrics and terminal output.

Run from the project root: python -m src.evaluation.run_logged --help
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from src.utils.source_paths import ROOT, PATHS, source_path

HISTORY = ROOT / "benchmarks" / "history"
# No videos/model weights: existing video paths remain untouched.
SCAN = ("benchmarks", "data/processed", "data/ground_truth", "data/training", "runs")
EXT = {".json", ".csv", ".tsv", ".txt", ".md", ".jsonl"}

def utc():
    return datetime.now(timezone.utc).isoformat()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def git_revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None

def snapshot():
    """Content-addressed raw files; never overwrite a version or scan own output."""
    result = {}
    blobs = HISTORY / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    for dirname in SCAN:
        for p in sorted((ROOT / dirname).rglob("*")):
            if not p.is_file() or p.is_symlink() or HISTORY in p.parents or p.suffix.lower() not in EXT:
                continue
            data = p.read_bytes()
            key = digest(data)
            blob = blobs / key
            if not blob.exists():
                with blob.open("xb") as stream:
                    stream.write(data)
            elif digest(blob.read_bytes()) != key:
                raise RuntimeError(f"Corrupt archive: {blob}")
            result[p.relative_to(ROOT).as_posix()] = {"sha256": key, "size_bytes": len(data)}
    return result

def code_fingerprints():
    return {p.relative_to(ROOT).as_posix(): digest(p.read_bytes())
            for p in sorted((ROOT / "src").rglob("*.py"))}

def input_fingerprints(args):
    result = {}
    for value in args:
        p = Path(value)
        if p.is_file():
            h = hashlib.sha256()
            with p.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            result[value] = {"sha256": h.hexdigest(), "size_bytes": p.stat().st_size}
    return result

def new_run():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = HISTORY / "runs" / stamp
    folder.mkdir(parents=True, exist_ok=False)
    return folder

def numeric(obj, prefix=""):
    # Index scalar fields in JSON reports, not gigantic per-frame arrays.
    # Arrays and CSV retain every value in the immutable raw blob.
    if isinstance(obj, dict):
        for key, val in obj.items():
            yield from numeric(val, f"{prefix}.{key}" if prefix else key)
    elif type(obj) in (int, float):
        yield prefix, obj

def report():
    HISTORY.mkdir(parents=True, exist_ok=True)
    run_rows, file_rows, metrics_rows = [], [], []
    seen = set()
    for folder in sorted((HISTORY / "runs").glob("*")):
        meta_path = folder / "run.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        run_rows.append([folder.name, meta.get("started"), meta.get("status"), meta.get("script"), meta.get("exit_code"), meta.get("elapsed_seconds"), meta.get("git_commit"), str(folder.relative_to(ROOT))])
        for phase in ("before", "after"):
            manifest = folder / f"{phase}.json"
            if not manifest.exists():
                continue
            for path, info in json.loads(manifest.read_text(encoding="utf-8")).items():
                sha = info["sha256"]
                file_rows.append([folder.name, phase, path, sha, info["size_bytes"], f"blobs/{sha}"])
                if (path, sha) in seen:
                    continue
                seen.add((path, sha))
                stem = Path(path).stem.lower()
                if not path.endswith(".json") or not (stem.startswith(("experiment_", "summary")) or any(t in stem for t in ("reconstruction", "baseline", "metrics", "comparison", "b_vs_e"))):
                    continue
                try:
                    obj = json.loads((HISTORY / "blobs" / sha).read_text(encoding="utf-8-sig"))
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(obj, dict):
                    continue
                for key, value in numeric(obj):
                    metrics_rows.append([folder.name, path, sha, obj.get("source_sha256", ""), obj.get("cache_sha256", ""), key, value])
    for name, header, rows in (
        ("run_index.csv", ["run_id", "started_utc", "status", "script", "exit_code", "elapsed_seconds", "git_commit", "run_folder"], run_rows),
        ("artifact_index.csv", ["run_id", "phase", "original_path", "sha256", "size_bytes", "blob_path_relative_to_history"], file_rows),
        ("metric_index.csv", ["first_seen_run", "original_path", "artifact_sha256", "source_sha256", "cache_sha256", "metric", "value"], metrics_rows),
    ):
        path = HISTORY / name
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        os.replace(tmp, path)
    print(f"History: {len(run_rows)} runs, {len(seen)} distinct path/file versions, {len(metrics_rows)} indexed JSON numbers")
    print(HISTORY)

def run(script, args, archive=False):
    HISTORY.mkdir(parents=True, exist_ok=True)
    lock = HISTORY / ".active.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit("History is locked. Finish the other run first; if it crashed, inspect the lock before removing it.")
    with os.fdopen(fd, "w") as f:
        f.write(str(os.getpid()))
    folder = None
    child = None
    meta = {}
    rc = 1
    start = time.perf_counter()
    try:
        folder = new_run()
        meta = dict(started=utc(), status="running", script=script, args=args,
                    git_commit=git_revision(), source_hashes=code_fingerprints(),
                    inputs=input_fingerprints(args), python=sys.version)
        write_json(folder / "run.json", meta)
        write_json(folder / "before.json", snapshot())
        if archive:
            rc = 0
        else:
            cmd = [sys.executable, "-u", str(source_path(script)), *args]
            with (folder / "terminal.log").open("w", encoding="utf-8") as log:
                child = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING":"utf-8"})
                assert child.stdout is not None
                for line in child.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                rc = child.wait()
    except KeyboardInterrupt:
        if child and child.poll() is None:
            child.terminate()
            child.wait()
        rc = 130
    except Exception as exc:
        if child and child.poll() is None:
            child.terminate()
            child.wait()
        if folder:
            (folder / "logger_error.txt").write_text(repr(exc), encoding="utf-8")
        print(f"Logging/run error: {exc}", file=sys.stderr)
        rc = 1
    finally:
        try:
            if folder:
                try:
                    write_json(folder / "after.json", snapshot())
                except Exception as exc:
                    meta["snapshot_error"] = repr(exc)
                    rc = rc or 1
                meta.update(status=("archived" if archive else "success") if rc == 0 else "failed",
                            exit_code=rc, ended=utc(), elapsed_seconds=time.perf_counter()-start)
                write_json(folder / "run.json", meta)
                report()
        finally:
            lock.unlink(missing_ok=True)
    return rc

def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["archive", "report", "run"])
    p.add_argument("script", nargs="?")
    p.add_argument("args", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.action == "archive":
        return run("historical_import", [], archive=True)
    if a.action == "report":
        report()
        return 0
    if not a.script:
        p.error("run requires script filename")
    name = Path(a.script).name
    if not name.endswith(".py"):
        name += ".py"
    if name not in PATHS:
        p.error(f"Unknown original script name: {name}")
    return run(name, a.args)

if __name__ == "__main__":
    raise SystemExit(main())
