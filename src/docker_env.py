"""Docker container wrapper. Builds a `docker run` command for reproducible envs."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import List

from .config import DockerConfig


def docker_available() -> bool:
    return shutil.which("docker") is not None


def build_docker_command(
    docker: DockerConfig,
    inner_command: str,
    workdir: str | Path,
    extra_env: dict[str, str] | None = None,
    gpu_ids: List[int] | None = None,
) -> list[str]:
    """Build a `docker run` command that executes `inner_command` inside the container."""
    cmd = ["docker", "run", "--rm"]

    # GPUs
    if gpu_ids:
        cmd += ["--gpus", f"device={','.join(map(str, gpu_ids))}"]

    # Network
    cmd += ["--network", docker.network]

    # Environment variables
    env = {**docker.env, **(extra_env or {})}
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]

    # Mounts (host:container)
    for m in docker.mounts:
        cmd += ["-v", m]

    # Workdir inside container
    cmd += ["-w", "/workspace"]

    # Mount current workdir at /workspace
    cmd += ["-v", f"{Path(workdir).resolve()}:/workspace"]

    # Extra args (e.g. --shm-size)
    cmd += list(docker.args)

    # Image and inner command
    cmd += [docker.image, "sh", "-c", inner_command]
    return cmd
