import json
import tempfile
from pathlib import Path

from src.tracking import ExperimentStore


def test_register_and_fetch_run():
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "test.db"
        store = ExperimentStore(db)
        store.register_run(
            run_id="r1",
            name="exp",
            config={"lr": 1e-3},
            command="python x.py",
            artifacts_dir=str(Path(td) / "artifacts"),
            gpu_ids=[0, 1],
            hostname="testbox",
        )
        got = store.get_run("r1")
        assert got["name"] == "exp"
        assert got["status"] == "pending"
        assert got["gpu_ids"] == "0,1"


def test_metrics_and_summarize():
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "test.db"
        store = ExperimentStore(db)
        for rid in ["a", "b", "c"]:
            store.register_run(rid, "exp", {}, "cmd", td)
            store.set_status(rid, "succeeded", exit_code=0)
            store.log_metric(rid, "acc", 0.85 + 0.01 * (ord(rid) - ord("a")))
        s = store.summarize(["a", "b", "c"])
        assert s["runs"] == 3
        assert "acc" in s
        assert s["acc"]["mean"] > 0.85


def test_list_runs_filter():
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "test.db"
        store = ExperimentStore(db)
        store.register_run("r1", "mlp_lr1", {}, "cmd", td)
        store.register_run("r2", "mlp_lr2", {}, "cmd", td)
        store.register_run("r3", "cnn_lr1", {}, "cmd", td)
        found = store.list_runs(name_prefix="mlp_")
        assert len(found) == 2
