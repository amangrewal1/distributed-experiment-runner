import tempfile
from pathlib import Path

import yaml

from src.config import ExperimentConfig, SweepConfig, load_experiment_config


def test_experiment_config_basic():
    cfg = ExperimentConfig(name="test", command="python x.py", params={"lr": 1e-3})
    assert cfg.name == "test"
    assert cfg.resources.gpus == 1
    assert cfg.params["lr"] == 1e-3


def test_sweep_expansion():
    base = ExperimentConfig(name="test", command="python x.py", params={"seed": 0})
    sweep = SweepConfig(base=base, sweep={"lr": [1e-3, 1e-4], "batch": [32, 64]})
    expanded = sweep.expand()
    assert len(expanded) == 4  # 2x2
    names = {e.name for e in expanded}
    assert all("lr=" in n and "batch=" in n for n in names)


def test_empty_sweep_returns_single():
    base = ExperimentConfig(name="test", command="python x.py")
    sweep = SweepConfig(base=base, sweep={})
    assert len(sweep.expand()) == 1


def test_load_config_file(tmp_path):
    cfg_file = tmp_path / "x.yaml"
    cfg_file.write_text(yaml.safe_dump({
        "base": {"name": "demo", "command": "echo hi"},
        "sweep": {"seed": [0, 1, 2]},
    }))
    obj = load_experiment_config(cfg_file)
    assert isinstance(obj, SweepConfig)
    assert len(obj.expand()) == 3
