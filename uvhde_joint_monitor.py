"""Lightweight minute-by-minute monitor for the joint Cobaya pipeline."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import traceback

import pandas as pd
import yaml

from uvhde_joint_results import read_cobaya_table


def model_status(run_dir: Path, model: str) -> dict:
    prefix = run_dir / model
    status = {
        "model": model,
        "phase": "not_started",
        "running_marker": (run_dir / f"{model}.running").is_file(),
        "done_marker": (run_dir / f"{model}.done").is_file(),
        "converged": False,
        "Rminus1": None,
        "Rminus1_cl": None,
        "acceptance_rate": None,
        "N": None,
        "progress_timestamp": None,
    }
    if status["done_marker"]:
        status["phase"] = "done"
    elif status["running_marker"]:
        marker = (run_dir / f"{model}.running").read_text()
        status["phase"] = "minimizing" if "minimizing" in marker else "sampling"

    progress_path = prefix.with_suffix(".progress")
    if progress_path.is_file():
        progress = read_cobaya_table(progress_path)
        if not progress.empty:
            last = progress.iloc[-1]
            status.update(
                {
                    "Rminus1": float(last.Rminus1),
                    "Rminus1_cl": (
                        float(last.Rminus1_cl)
                        if pd.notna(last.Rminus1_cl)
                        else None
                    ),
                    "acceptance_rate": float(last.acceptance_rate),
                    "N": float(last.N),
                    "progress_timestamp": str(last.timestamp),
                }
            )
    checkpoint_path = prefix.with_suffix(".checkpoint")
    if checkpoint_path.is_file():
        checkpoint = yaml.safe_load(checkpoint_path.read_text())
        mcmc = checkpoint.get("sampler", {}).get("mcmc", {})
        status["converged"] = bool(mcmc.get("converged", False))
        if mcmc.get("Rminus1_last") is not None:
            status["Rminus1"] = float(mcmc["Rminus1_last"])
        status["checkpoint_mtime_utc"] = datetime.fromtimestamp(
            checkpoint_path.stat().st_mtime, timezone.utc
        ).isoformat()
    return status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--finalize-if-ready", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    status = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "models": {
            model: model_status(run_dir, model) for model in ("uvhde", "lcdm")
        },
        "pipeline_done": (run_dir / "pipeline.done").is_file(),
        "results_ready": (run_dir / "SCIENTIFIC_REPORT.md").is_file(),
        "results_failed": (run_dir / "results.failed").is_file(),
    }

    ready = all(item["done_marker"] for item in status["models"].values())
    if (
        args.finalize_if_ready
        and ready
        and not status["results_ready"]
        and not status["results_failed"]
    ):
        log_path = run_dir / "results.log"
        with log_path.open("w") as log:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("uvhde_joint_results.py")),
                    "--run-dir",
                    str(run_dir),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        status["results_returncode"] = completed.returncode
        if completed.returncode != 0:
            (run_dir / "results.failed").write_text(
                f"Finalizer failed with code {completed.returncode}; see results.log\n"
            )
            status["results_failed"] = True
        else:
            status["results_ready"] = True

    destination = run_dir / "monitor_status.json"
    temporary = run_dir / "monitor_status.json.tmp"
    temporary.write_text(json.dumps(status, indent=2) + "\n")
    temporary.replace(destination)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
