"""Run resumable four-chain UV-HDE/LCDM joint Cobaya sampling.

Planck TT/TE/EE + low-l + lowE + lensing, DESI DR2, Pantheon+ and CC are
always evaluated together. New output prefixes are mandatory by default so
that historical checkpoints cannot be overwritten accidentally.
"""
from __future__ import annotations

import inspect
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import yaml
from cobaya.run import run

from run_dvch_cobaya_lcdm import (
    OFFICIAL_FIXED,
    OFFICIAL_EXTRA_PRIOR_SZ,
    OFFICIAL_PRIORS_NORM,
    OFFICIAL_PRIORS_UNIFORM,
)
from uvhde_joint_likelihood import BASE_NAMES, joint_loglike

ROOT = Path(__file__).resolve().parent
REQUIRED_ENV = (
    "DVCH_CAMB_ROOT",
    "DVCH_CLIK_EGG",
    "DVCH_PLANCK_LIKELIHOOD",
    "DVCH_PLANCK_LOWL",
    "DVCH_PLANCK_LOWE",
    "DVCH_PLANCK_LENSING",
)


def build_info() -> dict:
    missing = [name for name in REQUIRED_ENV if not os.environ.get(name)]
    if missing:
        raise SystemExit(f"Missing required environment variables: {missing}")
    model = os.environ.get("UVHDE_MODEL", "uvhde").lower()
    if model not in {"uvhde", "lcdm"}:
        raise SystemExit("UVHDE_MODEL must be 'uvhde' or 'lcdm'")

    import clik  # type: ignore
    import clik.hpy as hpy  # type: ignore

    likelihood_path = Path(os.environ["DVCH_PLANCK_LIKELIHOOD"])
    likelihood = clik.clik(str(likelihood_path))
    check = np.asarray(hpy.File(str(likelihood_path), "r")["clik/check_param"][:])
    nuisance_names = tuple(likelihood.extra_parameter_names)
    if check.shape != (7527 + len(nuisance_names),):
        raise ValueError(f"Unexpected Planck check vector: {check.shape}")

    info = yaml.safe_load((ROOT / "uvhde_joint.yaml").read_text())
    info["likelihood"]["uvhde_joint"]["external"] = joint_loglike
    joint_loglike.__signature__ = inspect.Signature(
        [
            inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for name in BASE_NAMES + nuisance_names
        ]
    )

    for index, name in enumerate(nuisance_names):
        value = float(check[7527 + index])
        if name in OFFICIAL_PRIORS_NORM:
            loc, scale = OFFICIAL_PRIORS_NORM[name]
            info["params"][name] = {
                "prior": {"dist": "norm", "loc": loc, "scale": scale},
                "ref": {"dist": "norm", "loc": loc, "scale": scale},
            }
        elif name in OFFICIAL_PRIORS_UNIFORM:
            lo, hi, ref_loc, ref_scale = OFFICIAL_PRIORS_UNIFORM[name]
            info["params"][name] = {
                "prior": {"dist": "uniform", "min": lo, "max": hi},
                "ref": {"dist": "norm", "loc": ref_loc, "scale": ref_scale},
            }
        elif name in OFFICIAL_FIXED:
            info["params"][name] = {"value": OFFICIAL_FIXED[name]}
        else:
            info["params"][name] = {"value": value}
    if {"ksz_norm", "A_sz"}.issubset(set(nuisance_names)):
        info.setdefault("prior", {})["SZ"] = OFFICIAL_EXTRA_PRIOR_SZ

    sampler = os.environ.get("UVHDE_SAMPLER", "mcmc").lower()
    if sampler == "minimize":
        try:
            max_evals = int(os.environ.get("UVHDE_MINIMIZE_MAX_EVALS", "100000"))
            best_of = int(os.environ.get("UVHDE_BEST_OF", "5"))
        except ValueError as error:
            raise SystemExit("UVHDE_MINIMIZE_MAX_EVALS and UVHDE_BEST_OF must be positive integers") from error
        if max_evals <= 0:
            raise SystemExit("UVHDE_MINIMIZE_MAX_EVALS must be a positive integer")
        if best_of <= 0:
            raise SystemExit("UVHDE_BEST_OF must be a positive integer")
        info["sampler"] = {
            "minimize": {
                "ignore_prior": os.environ.get(
                    "UVHDE_IGNORE_PRIOR", "true"
                ).lower()
                == "true",
                "max_evals": max_evals,
                "best_of": best_of,
                "override_bobyqa": {
                    "seek_global_minimum": True,
                    "objfun_has_noise": True,
                    "rhoend": 1.0e-4,
                },
            }
        }
    elif sampler == "mcmc":
        mcmc = info["sampler"]["mcmc"]
        mcmc["max_samples"] = int(os.environ.get("UVHDE_MAX_SAMPLES", "1000000"))
        mcmc["Rminus1_stop"] = float(os.environ.get("UVHDE_RMINUS1_STOP", "0.01"))
        mcmc["output_every"] = os.environ.get("UVHDE_OUTPUT_EVERY", "60s")
        mcmc["learn_proposal"] = os.environ.get(
            "UVHDE_LEARN_PROPOSAL", "true"
        ).lower() == "true"
        mcmc["seed"] = int(
            os.environ.get("UVHDE_CHAIN_SEED", "7301" if model == "uvhde" else "7302")
        )
        covmat = os.environ.get("UVHDE_COVMAT", str(ROOT / "dvch_prod_wide.covmat"))
        if covmat and Path(covmat).is_file():
            mcmc["covmat"] = covmat
    else:
        raise SystemExit("UVHDE_SAMPLER must be 'mcmc' or 'minimize'")

    output = os.environ.get("UVHDE_CHAIN_OUTPUT")
    if not output:
        raise SystemExit("UVHDE_CHAIN_OUTPUT is required; refusing a shared default")
    output_path = Path(output)
    protected = {
        ROOT / "uvhde_mcmc_checkpoint.h5",
        ROOT / "lcdm_mcmc_checkpoint.h5",
    }
    if output_path in protected:
        raise SystemExit("Refusing to overwrite a protected historical checkpoint")
    archived_dr1_run = (ROOT / "chains" / "uvhde_joint_full").resolve()
    resolved_output = output_path.resolve()
    if resolved_output == archived_dr1_run or archived_dr1_run in resolved_output.parents:
        raise SystemExit(
            "The active likelihood uses DESI DR2; refusing to resume or overwrite "
            "the archived DESI DR1 chains."
        )
    info["output"] = output
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-evals",
        type=int,
        default=int(os.environ.get("UVHDE_MINIMIZE_MAX_EVALS", "100000")),
    )
    parser.add_argument(
        "--best-of",
        type=int,
        default=int(os.environ.get("UVHDE_BEST_OF", "5")),
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.max_evals <= 0:
        raise SystemExit("--max-evals must be a positive integer")
    if args.best_of <= 0:
        raise SystemExit("--best-of must be a positive integer")
    os.environ["UVHDE_MINIMIZE_MAX_EVALS"] = str(args.max_evals)
    os.environ["UVHDE_BEST_OF"] = str(args.best_of)
    resume = os.environ.get("UVHDE_RESUME", "true").lower() == "true"
    info = build_info()
    if "sampler" in info and "minimize" in info["sampler"]:
        print("Effective minimize config:", info["sampler"]["minimize"])
    run(info, debug=args.debug, resume=resume, force=not resume)


if __name__ == "__main__":
    main()
