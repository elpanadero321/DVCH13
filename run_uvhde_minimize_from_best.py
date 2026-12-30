"""Minimize UV-HDE starting from the global best MCMC sample."""
from __future__ import annotations

import os
from pathlib import Path
import shutil

import yaml
from cobaya.run import run

from run_uvhde_joint_mcmc import build_info

ROOT = Path("/mnt/d/DVCH13-1")
RUN = ROOT / "chains" / "uvhde_joint_full"
BEST = RUN / "uvhde_best_sample.yaml"
COVMAT = RUN / "uvhde_final.covmat"
OUTPUT = RUN / "uvhde_min"


def main() -> None:
    best = yaml.safe_load(BEST.read_text())
    os.environ["UVHDE_MODEL"] = "uvhde"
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
    for name, value in best["sampled"].items():
        if name not in info["params"]:
            raise RuntimeError(f"Best sample parameter missing from input: {name}")
        info["params"][name]["ref"] = float(value)
    print("Starting UV-HDE minimization from", BEST)
    print("output", OUTPUT)
    print("start chi2_total", best["chi2_total"])
    run(info, resume=False, force=True)
    minimum = OUTPUT.with_suffix(".minimum.txt")
    bestfit = OUTPUT.with_suffix(".bestfit.txt")
    if minimum.is_file():
        shutil.copyfile(minimum, bestfit)
        print("wrote", bestfit)


if __name__ == "__main__":
    main()
