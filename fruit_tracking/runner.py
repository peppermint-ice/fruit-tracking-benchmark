"""Run tracking jobs and store one result file per (method, settings, take).

A job = one method with one settings combination on a list of takes. Each job runs in its own process
(author codes change global state and some share package names), and the tracker is rebuilt for every take,
so state never crosses takes.

Result file  <work>/runs/<run_name>/<method>/<settings_id>/<take>.json
    {"method", "settings", "settings_id", "take", "production", "device",
     "identities": {observation key: identity or null}, "record": {...}, "seconds", "frames", "versions"}

A take whose result file exists is skipped, so an interrupted batch continues where it stopped.
Results are written atomically (temporary file, then rename): a killed job never leaves a half file.

Resource limits (config/compute.yaml):
  - numerical libraries single-threaded inside each job; parallelism = number of jobs ≤ max_cores
  - a job starts only if the machine keeps `keep_free_ram_gib` free after reserving the job's memory
  - jobs run at nice 10
  - the whole batch should run inside a memory-capped systemd unit (see scripts/README in the repository)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .config import REPO, compute, methods, paths, work_dir


def settings_id(settings: dict) -> str:
    text = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def result_path(run_name: str, method: str, settings: dict, take: str) -> Path:
    return paths()["work"] / "runs" / run_name / method / settings_id(settings) / f"{take}.json"


def _write_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":")))
    temporary.replace(path)


# ----------------------------------------------------------------------------------------- inside a job process

def track_take(method: str, settings: dict, take_name: str, device: str, production: bool) -> dict:
    """Track one take; return the result payload."""
    import numpy as np
    from .data import Take, TakeId
    from .methods import build
    from .methods.base import TakeInfo

    started = time.monotonic()
    take_id = TakeId.parse(take_name)
    with Take(take_id) as take:
        info = TakeInfo(name=take_name, width=take.width, height=take.height, frames=take.frames,
                        device=device, plant=take_id.plant, production=production)
        tracker = build(method, settings, info)
        identities: dict[str, str | None] = {o["key"]: None for o in take.observations}
        try:
            if getattr(tracker, "offline", False):
                identities.update(tracker.track_all(take.frames))
            else:
                for frame in take.frames:
                    image = take.image(frame) if tracker.needs_image else None
                    masks = take.masks(frame) if tracker.needs_masks else None
                    assigned = tracker.update(frame, image, masks)
                    n = len(frame["observations"])
                    if any(not 0 <= j < n for j in assigned):
                        raise ValueError(f"{method} returned a detection index outside the frame")
                    for j, identity in assigned.items():
                        identities[frame["observations"][j]["key"]] = str(identity)
                renamed = tracker.finish()
                if renamed:
                    identities = {k: (renamed.get(v, v) if v is not None else None) for k, v in identities.items()}
        finally:
            tracker.close()
        record = tracker.record
    return {"method": method, "settings": settings, "settings_id": settings_id(settings), "take": take_name,
            "production": production, "device": device, "identities": identities, "record": _jsonable(record),
            "frames": len(take.frames), "seconds": time.monotonic() - started, "versions": _versions(np)}


def run_job(job: dict) -> None:
    """Process entry: run every take of the job that has no result yet."""
    for take in job["takes"]:
        path = result_path(job["run"], job["method"], job["settings"], take)
        if path.exists():
            continue
        payload = track_take(job["method"], job["settings"], take, job.get("device", "cpu"), job.get("production", False))
        _write_atomic(path, payload)
        print(f"{job['method']} {settings_id(job['settings'])} {take}: {payload['frames']} frames, {payload['seconds']:.1f} s", flush=True)


def _jsonable(value):
    return json.loads(json.dumps(value, default=str))


def _versions(np) -> dict:
    import importlib.metadata
    result = {"python": sys.version.split()[0], "numpy": np.__version__}
    for package in ("torch", "opencv-python", "opencv-python-headless", "ultralytics", "ultrack", "scipy", "filterpy"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return result


# ----------------------------------------------------------------------------------------- scheduling jobs locally

def _available_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    raise RuntimeError("Cannot read MemAvailable")


def _python_for(method: str) -> str:
    table = compute()["python"]
    return str(paths()["data_root"] / table.get(method, table["default"]))


def _job_memory(method: str) -> float:
    table = compute()["local"]["job_memory_gib"]
    return float(table.get(method, table["default"]))


def run_local(jobs: list[dict], cores: int | None = None, log: Path | None = None) -> list[dict]:
    """Run jobs as separate processes within the CPU and memory limits. Returns failed jobs (never silent)."""
    limits = compute()["local"]
    cores = min(cores or limits["max_cores"], limits["max_cores"])
    pending = [j for j in jobs if any(not result_path(j["run"], j["method"], j["settings"], t).exists() for t in j["takes"])]
    running: list[tuple[subprocess.Popen, dict, float, float]] = []    # process, job, memory GiB, start time
    failed: list[dict] = []
    job_folder = work_dir("jobs")
    log = log or job_folder / "jobs.log"
    environment = {**os.environ, "PYTHONPATH": str(REPO), "CUDA_VISIBLE_DEVICES": "", "MPLBACKEND": "Agg",
                   **{k: str(limits["threads_per_job"]) for k in
                      ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}
    print(f"{len(pending)} jobs to run on at most {cores} cores", flush=True)
    with log.open("a") as out:
        while pending or running:
            for entry in list(running):
                process, job = entry[0], entry[1]
                if process.poll() is not None:
                    running.remove(entry)
                    if process.returncode:
                        failed.append({**job, "exit_code": process.returncode})
                        print(f"FAILED {job['method']} {settings_id(job['settings'])} (exit {process.returncode}); see {log}", flush=True)
            while pending and len(running) < cores:
                job = pending[0]
                need = _job_memory(job["method"])
                # Jobs started in the last 20 s may not have allocated their memory yet: reserve it for them.
                starting = sum(m for _, _, m, t in running if time.monotonic() - t < 20)
                if _available_gib() - starting - need < limits["keep_free_ram_gib"]:
                    break                       # wait until memory is free
                pending.pop(0)
                file = job_folder / f"{job['method']}_{settings_id(job['settings'])}_{len(pending)}.json"
                file.write_text(json.dumps(job))
                command = ["nice", "-n", str(limits["nice"]), _python_for(job["method"]), "-m", "fruit_tracking.runner", "--job", str(file)]
                process = subprocess.Popen(command, cwd=REPO, env=environment, stdout=out, stderr=subprocess.STDOUT)
                running.append((process, job, need, time.monotonic()))
            time.sleep(1)
    return failed


def run_sequential(jobs: list[dict], after_each=None) -> list[dict]:
    """Run jobs one at a time, each in its own process (Colab GPU). Returns failed jobs."""
    failed = []
    environment = {**os.environ, "PYTHONPATH": str(REPO), "MPLBACKEND": "Agg"}
    folder = work_dir("jobs")
    for number, job in enumerate(jobs, 1):
        if all(result_path(job["run"], job["method"], job["settings"], t).exists() for t in job["takes"]):
            continue
        file = folder / f"{job['method']}_{settings_id(job['settings'])}.json"
        file.write_text(json.dumps(job))
        print(f"[{number}/{len(jobs)}] {job['method']} {settings_id(job['settings'])}", flush=True)
        run = subprocess.run([sys.executable, "-m", "fruit_tracking.runner", "--job", str(file)], cwd=REPO, env=environment)
        if run.returncode:
            failed.append({**job, "exit_code": run.returncode})
            print(f"FAILED {job['method']} {settings_id(job['settings'])} (exit {run.returncode})", flush=True)
        if after_each:
            after_each()
    return failed


def write_queue(jobs: list[dict], name: str) -> Path:
    """Write GPU jobs as files for the Colab notebook (one job per file, run in name order, one at a time)."""
    folder = work_dir("queue", name)
    for number, job in enumerate(jobs):
        (folder / f"{number:05d}_{job['method']}_{settings_id(job['settings'])}.json").write_text(json.dumps(job))
    print(f"{len(jobs)} GPU jobs written to {folder}")
    return folder


def report_failures(failed: list[dict]) -> None:
    """Failed jobs are listed and stored; nothing is skipped silently."""
    if not failed:
        print("All jobs finished.")
        return
    path = work_dir("jobs") / "failed.json"
    path.write_text(json.dumps(failed, indent=1))
    print(f"{len(failed)} jobs FAILED (listed in {path}); their takes have no result and are reported as missing.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one job file (used by run_local and by the Colab notebook).")
    parser.add_argument("--job", type=Path, required=True)
    job = json.loads(parser.parse_args().job.read_text())
    if job["method"] not in methods():
        raise SystemExit(f"Unknown method {job['method']}")
    run_job(job)


if __name__ == "__main__":
    main()
