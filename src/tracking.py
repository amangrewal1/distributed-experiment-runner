"""SQLite-backed experiment tracking: runs, metrics, artifacts."""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at REAL NOT NULL,
    ended_at REAL,
    exit_code INTEGER,
    gpu_ids TEXT,
    hostname TEXT,
    command TEXT,
    artifacts_dir TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS metrics (
    run_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value REAL NOT NULL,
    step INTEGER,
    wall_time REAL NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);
CREATE INDEX IF NOT EXISTS idx_metrics_run ON metrics(run_id);
CREATE TABLE IF NOT EXISTS artifacts (
    run_id TEXT NOT NULL,
    name TEXT NOT NULL,
    path TEXT NOT NULL,
    size_bytes INTEGER,
    registered_at REAL NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);
"""


@dataclass
class Run:
    run_id: str
    name: str
    config_json: str
    status: str  # pending | running | succeeded | failed
    started_at: float
    ended_at: Optional[float] = None
    exit_code: Optional[int] = None
    gpu_ids: Optional[str] = None
    hostname: Optional[str] = None
    command: Optional[str] = None
    artifacts_dir: Optional[str] = None
    error: Optional[str] = None


class ExperimentStore:
    def __init__(self, db_path: str | Path = "experiments.db"):
        self.db_path = str(db_path)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def register_run(
        self,
        run_id: str,
        name: str,
        config: dict,
        command: str,
        artifacts_dir: str,
        gpu_ids: list[int] | None = None,
        hostname: str | None = None,
    ) -> Run:
        now = time.time()
        run = Run(
            run_id=run_id,
            name=name,
            config_json=json.dumps(config),
            status="pending",
            started_at=now,
            command=command,
            artifacts_dir=artifacts_dir,
            gpu_ids=",".join(map(str, gpu_ids or [])) if gpu_ids else None,
            hostname=hostname,
        )
        with self._conn() as c:
            c.execute(
                """INSERT OR REPLACE INTO runs
                   (run_id, name, config_json, status, started_at, ended_at, exit_code,
                    gpu_ids, hostname, command, artifacts_dir, error)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run.run_id, run.name, run.config_json, run.status,
                    run.started_at, run.ended_at, run.exit_code,
                    run.gpu_ids, run.hostname, run.command,
                    run.artifacts_dir, run.error,
                ),
            )
        return run

    def set_status(self, run_id: str, status: str, exit_code: int | None = None,
                   error: str | None = None) -> None:
        with self._conn() as c:
            c.execute(
                "UPDATE runs SET status = ?, ended_at = ?, exit_code = ?, error = ? "
                "WHERE run_id = ?",
                (status, time.time(), exit_code, error, run_id),
            )

    def log_metric(self, run_id: str, key: str, value: float, step: int | None = None) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO metrics (run_id, key, value, step, wall_time) VALUES (?, ?, ?, ?, ?)",
                (run_id, key, float(value), step, time.time()),
            )

    def register_artifact(self, run_id: str, name: str, path: str) -> None:
        p = Path(path)
        size = p.stat().st_size if p.exists() else None
        with self._conn() as c:
            c.execute(
                "INSERT INTO artifacts (run_id, name, path, size_bytes, registered_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (run_id, name, str(p), size, time.time()),
            )

    def list_runs(self, name_prefix: str | None = None, limit: int = 50) -> list[dict]:
        q = "SELECT * FROM runs"
        params = []
        if name_prefix:
            q += " WHERE name LIKE ?"
            params.append(f"{name_prefix}%")
        q += " ORDER BY started_at DESC LIMIT ?"
        params.append(limit)
        with self._conn() as c:
            return [dict(r) for r in c.execute(q, params)]

    def get_run(self, run_id: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            return dict(r) if r else None

    def get_metrics(self, run_id: str) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT key, value, step, wall_time FROM metrics "
                "WHERE run_id = ? ORDER BY wall_time", (run_id,),
            )]

    def summarize(self, run_ids: list[str]) -> dict:
        """Aggregate final metrics across a list of runs."""
        import statistics
        rows = []
        for rid in run_ids:
            metrics = self.get_metrics(rid)
            final = {}
            for m in metrics:
                final[m["key"]] = m["value"]  # last write wins
            rows.append({"run_id": rid, **final})
        if not rows:
            return {"runs": 0}
        keys = set()
        for r in rows:
            keys.update(k for k in r if k != "run_id")
        summary = {"runs": len(rows)}
        for k in keys:
            vals = [r[k] for r in rows if k in r]
            if vals:
                summary[k] = {
                    "mean": statistics.mean(vals),
                    "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
                    "min": min(vals),
                    "max": max(vals),
                    "n": len(vals),
                }
        return summary
