"""Command-line interface for the experiment runner."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from .config import ExperimentConfig, SweepConfig, load_experiment_config
from .scheduler import Scheduler, detect_gpus
from .tracking import ExperimentStore

console = Console()


@click.group()
@click.option("--db", default="experiments.db", help="SQLite experiment DB path")
@click.pass_context
def cli(ctx, db):
    """xrun: launch, track, and aggregate ML experiments."""
    ctx.ensure_object(dict)
    ctx.obj["store"] = ExperimentStore(db)
    ctx.obj["db"] = db


@cli.command()
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--max-concurrent", type=int, default=None,
              help="Max parallel jobs (default = #GPUs)")
@click.option("--gpu-ids", default=None, help="Comma-separated GPU indices to use")
@click.option("--dry-run", is_flag=True, help="Print planned jobs without running")
@click.pass_context
def run(ctx, config_path, max_concurrent, gpu_ids, dry_run):
    """Launch an experiment (or sweep) from a YAML config."""
    cfg_obj = load_experiment_config(config_path)
    if isinstance(cfg_obj, SweepConfig):
        configs = cfg_obj.expand()
    else:
        configs = [cfg_obj]

    console.print(f"[bold]Planned {len(configs)} experiment(s) from {config_path}:[/bold]")
    for c in configs:
        console.print(f"  • [cyan]{c.name}[/cyan]  params={c.params}")

    if dry_run:
        return

    gpu_list = [int(x) for x in gpu_ids.split(",")] if gpu_ids else None
    scheduler = Scheduler(
        store=ctx.obj["store"],
        gpu_ids=gpu_list,
        max_concurrent=max_concurrent,
    )
    console.print(f"[dim]GPUs available: {scheduler.gpu_ids}  "
                  f"max_concurrent: {scheduler.max_concurrent}[/dim]")

    run_ids = scheduler.submit_all(configs)
    console.print(f"\n[green]Completed {len(run_ids)} runs.[/green]")
    for rid in run_ids:
        r = ctx.obj["store"].get_run(rid)
        if r:
            status_color = "green" if r["status"] == "succeeded" else "red"
            console.print(f"  {rid}  [[{status_color}]{r['status']}[/{status_color}]]  "
                          f"exit={r['exit_code']}")


@cli.command(name="list")
@click.option("--name", default=None, help="Filter by name prefix")
@click.option("--limit", type=int, default=20)
@click.pass_context
def list_runs(ctx, name, limit):
    """List recent runs."""
    runs = ctx.obj["store"].list_runs(name_prefix=name, limit=limit)
    if not runs:
        console.print("[dim]No runs found.[/dim]")
        return

    t = Table(title=f"Recent runs ({len(runs)})")
    t.add_column("run_id", style="cyan")
    t.add_column("name")
    t.add_column("status")
    t.add_column("exit", justify="right")
    t.add_column("GPUs")

    for r in runs:
        color = {"succeeded": "green", "failed": "red", "running": "yellow"}.get(r["status"], "white")
        t.add_row(
            r["run_id"][:16] + "…" if len(r["run_id"]) > 16 else r["run_id"],
            r["name"][:40],
            f"[{color}]{r['status']}[/{color}]",
            str(r["exit_code"]) if r["exit_code"] is not None else "—",
            r["gpu_ids"] or "—",
        )
    console.print(t)


@cli.command()
@click.argument("run_id")
@click.pass_context
def show(ctx, run_id):
    """Show details (config + metrics) for a single run."""
    r = ctx.obj["store"].get_run(run_id)
    if not r:
        console.print(f"[red]No run found: {run_id}[/red]")
        sys.exit(1)

    console.print(f"[bold]Run {r['run_id']}[/bold]  ({r['name']})")
    console.print(f"  status:    {r['status']}")
    console.print(f"  exit_code: {r['exit_code']}")
    console.print(f"  command:   {r['command']}")
    console.print(f"  GPUs:      {r['gpu_ids']}")
    console.print(f"  artifacts: {r['artifacts_dir']}")
    console.print(f"  config:")
    console.print(json.dumps(json.loads(r['config_json']), indent=2))

    metrics = ctx.obj["store"].get_metrics(run_id)
    if metrics:
        console.print(f"\n[bold]Metrics ({len(metrics)}):[/bold]")
        for m in metrics[-20:]:
            console.print(f"  {m['key']}@{m['step']}: {m['value']:.4f}")


@cli.command()
@click.option("--name", required=True, help="Experiment name (or prefix)")
@click.pass_context
def summarize(ctx, name):
    """Aggregate metrics across all runs with a given name prefix."""
    runs = ctx.obj["store"].list_runs(name_prefix=name, limit=1000)
    if not runs:
        console.print("[dim]No runs found.[/dim]")
        return
    run_ids = [r["run_id"] for r in runs if r["status"] == "succeeded"]
    summary = ctx.obj["store"].summarize(run_ids)
    console.print(json.dumps(summary, indent=2))


@cli.command()
def gpus():
    """Print detected GPU indices (via nvidia-smi)."""
    detected = detect_gpus()
    if detected:
        console.print(f"Detected GPUs: {detected}")
    else:
        console.print("[yellow]No GPUs detected (nvidia-smi absent or no devices). "
                      "Jobs will run on CPU.[/yellow]")


def main():
    cli(obj={})


if __name__ == "__main__":
    main()
