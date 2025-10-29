"""Minimal sample experiment: fits a tiny model and writes metrics.

Invoked by the runner as:
  python examples/sample_experiment/train.py --cfg params.json --out artifacts_dir/

Writes metrics.json and a final checkpoint stub.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = json.loads(Path(args.cfg).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    epochs = int(cfg.get("epochs", 3))
    lr = float(cfg.get("lr", 1e-3))
    hidden = int(cfg.get("hidden", 64))

    print(f"[sample-experiment] epochs={epochs} lr={lr} hidden={hidden}")
    time.sleep(0.2)

    # Fake training: loss decreases, accuracy increases
    metrics = {"loss": [], "acc": []}
    random.seed(hash((lr, hidden)) & 0xFFFFFFFF)
    base_loss = 1.0 + 0.1 * math.log(1.0 / max(lr, 1e-6))
    for ep in range(epochs):
        loss = base_loss * math.exp(-0.3 * ep) + random.uniform(-0.05, 0.05)
        acc = 0.85 + 0.02 * ep + 0.01 * math.log1p(hidden / 64) + random.uniform(-0.01, 0.01)
        acc = min(max(acc, 0), 1)
        metrics["loss"].append(loss)
        metrics["acc"].append(acc)
        print(f"  epoch {ep+1}: loss={loss:.4f} acc={acc:.4f}")

    (out / "metrics.json").write_text(json.dumps({
        "final_loss": metrics["loss"][-1],
        "final_acc": metrics["acc"][-1],
        "history": metrics,
    }, indent=2))
    (out / "checkpoint.pt").write_text("fake-checkpoint")

    print(f"[sample-experiment] wrote {out}/metrics.json")


if __name__ == "__main__":
    main()
