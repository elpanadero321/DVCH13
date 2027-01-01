"""Verify the UV-HDE background and DA are actually entering CAMB."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from uvhde_joint_likelihood import UVHDEJointLikelihood

ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "chains" / "uvhde_joint_dr2"
OUT = RUN_DIR / "model_in_camb_check.json"


def read_bestfit(model: str) -> dict[str, float]:
    path = RUN_DIR / f"{model}_min.bestfit.txt"
    with path.open() as handle:
        header = handle.readline().lstrip("#").split()
    import pandas as pd

    frame = pd.read_csv(path, sep=r"\s+", names=header, skiprows=1)
    row = frame.iloc[-1]
    return {name: float(row[name]) for name in header if name in row}


def run_check() -> dict:
    model = "uvhde"
    point = read_bestfit(model)
    likelihood = UVHDEJointLikelihood(model)
    likelihood.initialize()
    params = likelihood.params_for(
        point["H0"],
        point["ombh2"],
        point["omch2"],
        point["tau"],
        point["ln10As"],
        point["ns"],
    )
    results = likelihood._camb.get_results(params)
    background = likelihood._reference_background
    if background is None:
        raise RuntimeError("UV-HDE reference background was not retained")

    z = np.unique(
        np.concatenate(
            (
                np.linspace(0.0, 10.0, 101),
                np.geomspace(10.0, 1.0e4, 200),
            )
        )
    )
    h_camb = np.asarray(results.h_of_z(z), dtype=float) * 299792.458
    z_table = 1.0 / np.asarray(background["a"]) - 1.0
    e2_exact = np.interp(
        z, z_table[::-1], np.asarray(background["e2"])[::-1]
    )
    h_exact = point["H0"] * np.sqrt(e2_exact)
    h_rel = h_camb / h_exact - 1.0

    derived = results.get_derived_params()
    zstar = float(derived.get("zstar"))
    dm_camb = float(results.comoving_radial_distance(zstar))
    dm_model, _ = quad(
        lambda zp: 299792.458 / float(
            point["H0"]
            * np.sqrt(
                np.interp(
                    zp,
                    z_table[::-1],
                    np.asarray(background["e2"])[::-1],
                )
            )
        ),
        0.0,
        zstar,
        epsabs=1.0e-7,
        epsrel=1.0e-7,
    )
    da_camb = dm_camb / (1.0 + zstar)
    da_model = dm_model / (1.0 + zstar)
    da_rel = da_camb / da_model - 1.0

    report = {
        "model": model,
        "dark_energy_model": "ppf",
        "cs2": "assumed = 1",
        "perturbation_prescription": "CAMB PPF with tabulated w(a)",
        "bestfit_file": str(RUN_DIR / f"{model}_min.bestfit.txt"),
        "zstar": zstar,
        "max_h_relative_difference_z_le_1e4": float(np.max(np.abs(h_rel))),
        "da_camb_Mpc": da_camb,
        "da_model_Mpc": da_model,
        "da_relative_difference": float(da_rel),
        "h_relative_by_z": {
            str(float(zv)): float(h_rel[np.argmin(np.abs(z - zv))])
            for zv in (0.0, 1.0, 10.0, 100.0, 1000.0, 1089.921463429195, 1.0e4)
        },
        "h_check_passes": bool(np.max(np.abs(h_rel)) < 1.0e-3),
        "da_check_passes": bool(abs(da_rel) < 1.0e-3),
        "verdict": (
            "MODEL_PASSES_CAMB_BACKGROUND_AND_DA"
            if np.max(np.abs(h_rel)) < 1.0e-3 and abs(da_rel) < 1.0e-3
            else "INVALID_OR_NOT_VERIFIED"
        ),
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_check()
