"""Cross-seed DR2 UV-HDE and LCDM minimizations."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
from cobaya.run import run

from run_uvhde_joint_mcmc import build_info

ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "chains" / "uvhde_joint_dr2"
BASE_PARAMS = ("H0", "ombh2", "omch2", "tau", "ln10As", "ns", "Msn")


def read_bestfit(model: str) -> dict[str, float]:
    path = RUN_DIR / f"{model}_min.bestfit.txt"
    with path.open() as handle:
        header = handle.readline().lstrip("#").split()
    frame = pd.read_csv(path, sep=r"\s+", names=header, skiprows=1)
    if frame.empty:
        raise RuntimeError(f"Empty best-fit file: {path}")
    row = frame.iloc[-1]
    return {
        name: float(row[name])
        for name in header
        if name in row.index and name not in {"weight", "minuslogpost"}
        and pd.notna(row[name])
    }


def minimize_from(target: str, source: str) -> None:
    source_values = read_bestfit(source)
    os.environ["UVHDE_MODEL"] = target
    os.environ["UVHDE_SAMPLER"] = "minimize"
    os.environ["UVHDE_IGNORE_PRIOR"] = "true"
    os.environ["UVHDE_MINIMIZE_MAX_EVALS"] = os.environ.get(
        "UVHDE_MINIMIZE_MAX_EVALS", "2000"
    )
    os.environ["UVHDE_RESUME"] = "false"
    os.environ["UVHDE_CHAIN_OUTPUT"] = str(
        RUN_DIR / f"{target}_cross_seed_from_{source}"
    )

    info = build_info()
    for name in BASE_PARAMS:
        if name not in info["params"] or name not in source_values:
            raise RuntimeError(f"Cross-seeding parameter missing: {name}")
        info["params"][name]["ref"] = float(source_values[name])
    for name, value in source_values.items():
        if name in info["params"] and name not in BASE_PARAMS:
            info["params"][name]["ref"] = value

    print(
        f"Cross-seed {target}: starting from {source} best-fit "
        f"(source chi2_total={source_values['chi2_total']:.6f})"
    )
    run(info, resume=False, force=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--max-evals", type=int, default=100000)
    parser.add_argument("--best-of", type=int, default=5)
    parser.add_argument("target_model", nargs="?")
    parser.add_argument("source_model", nargs="?")
    args = parser.parse_args()
    if args.max_evals <= 0:
        raise SystemExit("--max-evals must be a positive integer")
    os.environ["UVHDE_MINIMIZE_MAX_EVALS"] = str(args.max_evals)
    os.environ["UVHDE_BEST_OF"] = str(args.best_of)
    if args.target_model and args.source_model:
        if args.target_model not in {"uvhde", "lcdm"} or args.source_model not in {"uvhde", "lcdm"}:
            raise SystemExit("Models must be uvhde or lcdm")
        minimize_from(args.target_model, args.source_model)
        return
    if args.target_model or args.source_model:
        raise SystemExit(
            "Usage: cross_seed_uvhde_joint.py [--max-evals N] [target-model source-model]"
        )
    if len(sys.argv) == 3:
        # Retained only for compatibility with direct programmatic invocation.
        minimize_from(sys.argv[1], sys.argv[2])
        return
    if len(sys.argv) != 1:
        raise SystemExit(
            "Usage: cross_seed_uvhde_joint.py [target-model source-model]"
        )
    minimize_from("lcdm", "uvhde")
    minimize_from("uvhde", "lcdm")


if __name__ == "__main__":
    main()
