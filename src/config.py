"""YAML-backed experiment config with sweep expansion."""
from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any, Dict, List

import yaml
from pydantic import BaseModel, Field, field_validator


class DockerConfig(BaseModel):
    image: str
    args: List[str] = Field(default_factory=list)
    env: Dict[str, str] = Field(default_factory=dict)
    mounts: List[str] = Field(default_factory=list)  # host:container
    gpus: int = 1
    network: str = "bridge"


class ResourceConfig(BaseModel):
    gpus: int = 1
    cpu_cores: int = 4
    memory_gb: int = 16


class ExperimentConfig(BaseModel):
    """Single-experiment (non-sweep) config."""
    name: str
    description: str = ""
    command: str              # `python train.py --cfg {cfg}` etc
    workdir: str = "."
    resources: ResourceConfig = Field(default_factory=ResourceConfig)
    docker: DockerConfig | None = None
    params: Dict[str, Any] = Field(default_factory=dict)
    artifacts_dir: str = "runs/{name}/{run_id}"

    @field_validator("command")
    @classmethod
    def command_nonempty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("command must be non-empty")
        return v


class SweepConfig(BaseModel):
    """A sweep over an ExperimentConfig — generates a list of concrete experiments."""
    base: ExperimentConfig
    sweep: Dict[str, List[Any]] = Field(default_factory=dict)

    def expand(self) -> List[ExperimentConfig]:
        """Return one ExperimentConfig per grid combination."""
        if not self.sweep:
            return [self.base]

        keys = list(self.sweep.keys())
        values = [self.sweep[k] for k in keys]
        out: List[ExperimentConfig] = []
        for combo in product(*values):
            params = {**self.base.params}
            for k, v in zip(keys, combo):
                params[k] = v
            # Append sweep-ids to the experiment name
            suffix = "_".join(f"{k}={v}" for k, v in zip(keys, combo))
            sub = self.base.model_copy(update={
                "name": f"{self.base.name}__{suffix}",
                "params": params,
            })
            out.append(sub)
        return out


def load_experiment_config(path: str | Path) -> SweepConfig | ExperimentConfig:
    """Load a YAML config. If it has a `sweep:` key, return SweepConfig; else ExperimentConfig."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if "sweep" in raw or "base" in raw:
        if "base" in raw:
            return SweepConfig(**raw)
        return SweepConfig(base=ExperimentConfig(**{k: v for k, v in raw.items() if k != "sweep"}),
                           sweep=raw["sweep"])
    return ExperimentConfig(**raw)
