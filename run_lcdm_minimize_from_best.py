"""Minimize LCDM starting from the global best LCDM MCMC sample."""
from __future__ import annotations

import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import yaml
from cobaya.run import run

from run_uvhde_joint_mcmc import build_info

ROOT = Path("/mnt/d/DVCH13-1")
RUN = ROOT / "chains" / "uvhde_joint_full"
COVMAT = RUN / "lcdm_final.covmat"
if not COVMAT.is_file():
    COVMAT = RUN / "uvhde_final.covmat"
OUTPUT = RUN / "lcdm_min"


def read_table(path: Path) -> pd.DataFrame:
    with path.open() as handle:
        header = handle.readline().lstrip("#").split()
    return pd.read_csv(path, sep=r"\s+", names=header, skiprows=1)


def main() -> None:
    paths = sorted(RUN.glob("lcdm.*.txt"), key=lambda p: int(p.stem.rsplit(".", 1)[1]))
    if len(paths) != 4:
        raise RuntimeError(f"Expected 4 LCDM chains, found {len(paths)}")
    best = None
    for path in paths:
        frame = read_table(path)
        index = frame["chi2_total"].idxmin()
        row = frame.loc[index]
        value = float(row["chi2_total"])
        if best is None or value < best[0]:
            best = (value, path, int(index), row, list(frame.columns))
    value, path, index, row, columns = best
    sampled = columns[2:36]
    best_data = {
        "sampled": {name: float(row[name]) for name in sampled},
        "chi2_total": value,
        "chi2_planck": float(row["chi2_planck"]),
        "chi2_late": float(row["chi2_late"]),
        "chain": path.name,
        "row_index": index,
    }
    best_path = RUN / "lcdm_best_sample.yaml"
    best_path.write_text(yaml.safe_dump(best_data, sort_keys=False))
    print("LCDM best sample", best_data)

    os.environ["UVHDE_MODEL"] = "lcdm"
    os.environ["UVHDE_SAMPLER"] = "minimize"
    os.environ["UVHDE_IGNORE_PRIOR"] = "true"
    os.environ["UVHDE_CHAIN_OUTPUT"] = str(OUTPUT)
    info = build_info()
    info["sampler"] = {
        "minimize": {
            "ignore_prior": True,
            "covmat": str(COVMAT),
            "max_evals": int(os.environ.get("UVHDE_MINIMIZE_MAX_EVALS", "100000")),
        }
    }
    for name, start in best_data["sampled"].items():
        if name not in info["params"]:
            raise RuntimeError(f"Best sample parameter missing from input: {name}")
        info["params"][name]["ref"] = float(start)
    run(info, resume=False, force=True)
    minimum = OUTPUT.with_suffix(".minimum.txt")
    bestfit = OUTPUT.with_suffix(".bestfit.txt")
    if minimum.is_file():
        shutil.copyfile(minimum, bestfit)
        print("wrote", bestfit)


if __name__ == "__main__":
    main()
