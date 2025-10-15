"""Local GPU scheduler. Tracks GPU availability and runs jobs with proper GPU pinning."""
from __future__ import annotations

import os
import socket
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue
from typing import Callable, Optional

from .config import ExperimentConfig, SweepConfig
from .tracking import ExperimentStore


def detect_gpus() -> list[int]:
    """Return list of available GPU indices via nvidia-smi. Empty list if no GPUs."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode != 0:
            return []
        return [int(line.strip()) for line in r.stdout.splitlines() if line.strip()]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []


@dataclass
class ScheduledJob:
    run_id: str
    config: ExperimentConfig
    gpu_ids: list[int]

    def env(self) -> dict[str, str]:
        e = dict(os.environ)
        if self.gpu_ids:
            e["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, self.gpu_ids))
        return e


class GPUPool:
    """Thread-safe pool of GPU indices."""

    def __init__(self, gpu_ids: list[int]):
        self._available = list(gpu_ids)
        self._cv = threading.Condition()

    def acquire(self, n: int, timeout: Optional[float] = None) -> list[int]:
        with self._cv:
            start = time.monotonic()
            while len(self._available) < n:
                remaining = None if timeout is None else (timeout - (time.monotonic() - start))
                if remaining is not None and remaining <= 0:
                    raise TimeoutError(f"could not acquire {n} GPUs within {timeout}s")
                self._cv.wait(timeout=remaining)
            gpus = [self._available.pop(0) for _ in range(n)]
            return gpus

    def release(self, gpu_ids: list[int]) -> None:
        with self._cv:
            self._available.extend(gpu_ids)
            self._available.sort()
            self._cv.notify_all()


class Scheduler:
    """Runs a queue of ExperimentConfigs across local GPUs with concurrency equal to GPU count."""

    def __init__(
        self,
        store: ExperimentStore,
        gpu_ids: list[int] | None = None,
        max_concurrent: int | None = None,
        on_job_done: Optional[Callable[[ScheduledJob, int], None]] = None,
    ):
        self.store = store
        detected = detect_gpus()
        self.gpu_ids = gpu_ids if gpu_ids is not None else (detected if detected else [0])
        self.pool = GPUPool(self.gpu_ids)
        # If no real GPUs, we can still run CPU jobs concurrently — cap by user config
        self.max_concurrent = max_concurrent or max(len(self.gpu_ids), 1)
        self.on_job_done = on_job_done
        self.hostname = socket.gethostname()

    def submit_all(self, configs: list[ExperimentConfig], run_prefix: str | None = None) -> list[str]:
        """Run all configs. Returns list of run_ids (order matches configs)."""
        jobs: list[ScheduledJob] = []
        for cfg in configs:
            run_id = f"{run_prefix or cfg.name}_{uuid.uuid4().hex[:8]}"
            jobs.append(ScheduledJob(run_id=run_id, config=cfg, gpu_ids=[]))

        # A small thread pool mirroring max_concurrent
        results: dict[str, int] = {}
        q: Queue[ScheduledJob] = Queue()
        for j in jobs:
            q.put(j)

        def worker():
            while True:
                try:
                    j = q.get_nowait()
                except Exception:
                    return
                try:
                    exit_code = self._run_one(j)
                    results[j.run_id] = exit_code
                finally:
                    q.task_done()

        threads = []
        for _ in range(self.max_concurrent):
            t = threading.Thread(target=worker, daemon=True)
            t.start()
            threads.append(t)
        q.join()
        for t in threads:
            t.join(timeout=1.0)

        return [j.run_id for j in jobs]

    def _run_one(self, job: ScheduledJob) -> int:
        cfg = job.config
        n_gpus = cfg.resources.gpus
        gpu_ids = self.pool.acquire(n_gpus) if n_gpus > 0 else []
        try:
            job.gpu_ids = gpu_ids

            # Render artifacts_dir with run_id
            art_dir = Path(cfg.artifacts_dir.format(name=cfg.name, run_id=job.run_id))
            art_dir.mkdir(parents=True, exist_ok=True)

            self.store.register_run(
                run_id=job.run_id,
                name=cfg.name,
                config=cfg.model_dump(),
                command=cfg.command,
                artifacts_dir=str(art_dir),
                gpu_ids=gpu_ids,
                hostname=self.hostname,
            )
            self.store.set_status(job.run_id, "running")

            # Build command: {cfg} placeholder is substituted with a temp params file
            params_file = art_dir / "params.json"
            import json
            params_file.write_text(json.dumps(cfg.params, indent=2))
            command_str = cfg.command.replace("{cfg}", str(params_file)) \
                                     .replace("{artifacts_dir}", str(art_dir))

            env = job.env()

            # Run it
            log_file = art_dir / "stdout.log"
            with log_file.open("w") as f:
                proc = subprocess.run(
                    command_str, cwd=cfg.workdir, env=env, shell=True,
                    stdout=f, stderr=subprocess.STDOUT,
                )
            exit_code = proc.returncode
            if exit_code == 0:
                self.store.set_status(job.run_id, "succeeded", exit_code=0)
            else:
                self.store.set_status(
                    job.run_id, "failed", exit_code=exit_code,
                    error=f"exit code {exit_code}; see {log_file}",
                )
            if self.on_job_done:
                self.on_job_done(job, exit_code)
            return exit_code
        except Exception as e:
            self.store.set_status(job.run_id, "failed", error=str(e))
            return -1
        finally:
            if gpu_ids:
                self.pool.release(gpu_ids)
