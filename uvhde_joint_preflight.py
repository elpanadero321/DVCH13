"""Non-sampling smoke test for the full UV-HDE/LCDM joint likelihood."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import brentq

import dvch_vs_lcdm_real as late_data
from uvhde_joint_likelihood import C_KMS, UVHDEJointLikelihood

ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "chains" / "uvhde_joint_full"
FIDUCIAL = {
    "H0": 67.36,
    "ombh2": 0.02237,
    "omch2": 0.12,
    "tau": 0.054,
    "ln10As": 3.044,
    "ns": 0.965,
    "Msn": -19.42,
}


def run_one(model: str) -> dict:
    started = time.time()
    likelihood = UVHDEJointLikelihood(model)
    likelihood.initialize()
    highl = likelihood._components[0]
    names = tuple(highl.extra_parameter_names)
    check = likelihood._check_vectors[0]
    nuisance = {
        name: float(check[-len(names) + index])
        for index, name in enumerate(names)
    }
    logp, derived = likelihood.evaluate(**FIDUCIAL, **nuisance)
    if not np.isfinite(logp):
        raise RuntimeError(f"{model}: non-finite joint log-likelihood")
    required = {"Om", "sigma8", "S8", "rd", "chi2_planck", "chi2_total"}
    if not required.issubset(derived):
        raise RuntimeError(f"{model}: missing derived parameters {required - set(derived)}")
    if not all(np.isfinite(derived[name]) for name in required):
        raise RuntimeError(f"{model}: non-finite derived parameters: {derived}")

    report = {
        "model": model,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": time.time() - started,
        "logp_joint": float(logp),
        "derived": {name: float(value) for name, value in derived.items()},
        "planck_components": len(likelihood._components),
        "pantheon_points": int(len(likelihood._sne[0])),
        "bao_observables": int(sum(len(row[2]) for row in late_data.desi_data)),
        "cc_points": int(len(late_data.cc_data)),
    }

    if model == "uvhde":
        cosmo = likelihood._reference_cosmo
        if cosmo is None or likelihood._reference_density_fractions is None:
            raise RuntimeError("UV-HDE reference background was not retained")
        omega_m, omega_r = likelihood._reference_density_fractions
        params = likelihood.params_for(
            FIDUCIAL["H0"],
            FIDUCIAL["ombh2"],
            FIDUCIAL["omch2"],
            FIDUCIAL["tau"],
            FIDUCIAL["ln10As"],
            FIDUCIAL["ns"],
        )
        results = likelihood._camb.get_results(params)
        z = np.array([0.0, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0, 1089.92])
        e2_camb = (
            np.asarray(results.h_of_z(z), dtype=float) * C_KMS / FIDUCIAL["H0"]
        ) ** 2
        e2_exact = cosmo.E2_classical(z)
        relative = e2_camb / e2_exact - 1.0
        report["background_check"] = {
            "Omega_m0": omega_m,
            "Omega_r0": omega_r,
            "z": z.tolist(),
            "E2_camb": e2_camb.tolist(),
            "E2_exact": e2_exact.tolist(),
            "relative_difference": relative.tolist(),
            "max_abs_z_le_10": float(np.max(np.abs(relative[z <= 10.0]))),
            "max_abs_all": float(np.max(np.abs(relative))),
        }
        report["w_cross_fiducial_density"] = float(
            brentq(lambda value: float(cosmo.w_eff(value)) + 1.0, 0.0, 2.0)
        )
        print("UV-HDE CAMB vs exact E^2:")
        for zi, rel in zip(z, relative):
            print(f"  z={zi:8.2f}  relative difference={rel:+.6e}")
        if report["background_check"]["max_abs_z_le_10"] > 1.0e-3:
            raise RuntimeError("CAMB and exact UV-HDE differ by more than 0.1% at z<=10")
        if report["background_check"]["max_abs_all"] > 5.0e-3:
            raise RuntimeError("CAMB and exact UV-HDE differ by more than 0.5%")

    print(f"\n[{model}] joint smoke test")
    print(f"  logp = {logp:.8f}")
    for name in sorted(derived):
        print(f"  {name:14s} = {derived[name]:.8f}")
    print(f"  runtime = {report['runtime_seconds']:.2f} s")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("uvhde", "lcdm", "both"), default="both")
    args = parser.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    models = ("uvhde", "lcdm") if args.model == "both" else (args.model,)
    for model in models:
        report = run_one(model)
        destination = OUTDIR / f"preflight_{model}.json"
        destination.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
