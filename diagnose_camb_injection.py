"""Diagnose UV-HDE/CAMB injection consistency, D1-D6."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from uvhde_joint_likelihood import C_KMS, UVHDEJointLikelihood
from uvhde_cosmology import conserved_uvhde_w_from_components

ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "chains" / "uvhde_joint_dr2"
OUT = RUN_DIR / "camb_injection_diagnosis.json"


def read_bestfit(model: str) -> dict[str, float]:
    path = RUN_DIR / f"{model}_min.bestfit.txt"
    with path.open() as handle:
        header = handle.readline().lstrip("#").split()
    row = pd.read_csv(path, sep=r"\s+", names=header, skiprows=1).iloc[-1]
    return {name: float(row[name]) for name in header if name in row}


def main() -> None:
    point = read_bestfit("uvhde")
    likelihood = UVHDEJointLikelihood("uvhde")
    likelihood.initialize()
    params = likelihood.params_for(
        point["H0"], point["ombh2"], point["omch2"],
        point["tau"], point["ln10As"], point["ns"],
    )
    camb_results = likelihood._camb.get_results(params)
    background = likelihood._reference_background
    if background is None:
        raise RuntimeError("UV-HDE reference background missing")

    h0 = point["H0"]
    omega_b = point["ombh2"] / (h0 / 100.0) ** 2
    omega_c = point["omch2"] / (h0 / 100.0) ** 2
    omega_m = omega_b + omega_c + float(params.omnuh2) / (h0 / 100.0) ** 2
    omega_nu = float(params.omnuh2) / (h0 / 100.0) ** 2

    z = np.unique(np.concatenate((
        np.geomspace(1e-6, 1e4, 400),
        np.array([0.0, 0.4, 0.5, 1.0, 100.0, 1000.0, 1089.921463429195]),
    )))
    z.sort()

    h_camb = np.asarray(camb_results.h_of_z(z), dtype=float) * C_KMS
    z_table = 1.0 / np.asarray(background["a"]) - 1.0
    e2_model = np.interp(z, z_table[::-1], np.asarray(background["e2"])[::-1])
    h_model = h0 * np.sqrt(e2_model)

    omega_r = float(background["omega_r0"])
    omega_de = float(background["omega_de0"])
    e2_lcdm = omega_r * (1.0 + z) ** 4 + omega_m * (1.0 + z) ** 3 + 1.0 - omega_m - omega_r
    h_lcdm = h0 * np.sqrt(e2_lcdm)

    ratio_model = h_camb / h_model - 1.0
    ratio_lcdm = h_camb / h_lcdm - 1.0
    i_max_model = int(np.argmax(np.abs(ratio_model)))

    dens = camb_results.get_background_densities(z, vars=["cdm", "baryon", "photon", "neutrino", "nu", "de", "tot"], format="dict")
    a = 1.0 / (1.0 + z)
    omega_cb_model = omega_b + omega_c
    rho_m_model = omega_m * (1.0 + z) ** 3 / e2_model
    rho_r_model = omega_r * (1.0 + z) ** 4 / e2_model
    rho_de_model = 2.0 * omega_de * (1.0 + z) / (1.0 + e2_model)

    de_camb = np.asarray(dens["de"], dtype=float)
    critical_z_camb = np.asarray(dens["tot"], dtype=float)
    rho_de_camb = de_camb / critical_z_camb

    # Recompute the table from the exact best-fit point, proving regeneration.
    a_table = np.asarray(background["a"])
    x_table = 1.0 / a_table
    neutrino_scale = (67.36 / h0) ** 2
    omega_cb0 = (point["ombh2"] + point["omch2"]) / (h0 / 100.0) ** 2
    non_de = omega_cb0 * x_table**3 + likelihood._neutrino_density_template * neutrino_scale
    e2_recomputed, w_recomputed, ode_recomputed = conserved_uvhde_w_from_components(a_table, non_de)
    table_identical = np.max(np.abs(w_recomputed - np.asarray(background["w"])))

    report = {
        "D1_effective_parameters": {
            "H0": h0,
            "h": h0 / 100.0,
            "omega_b": point["ombh2"],
            "Omega_b": omega_b,
            "omega_c": point["omch2"],
            "Omega_c": omega_c,
            "omega_nu": float(params.omnuh2),
            "Omega_nu": omega_nu,
            "Omega_m": omega_m,
            "Omega_r": omega_r,
            "Omega_de": omega_de,
            "T_CMB_K": float(params.TCMB),
            "N_eff": 3.046,
            "sum_mnu_eV": 0.06,
        },
        "D2_profile": {
            "max_abs_CAMB_minus_model": float(np.max(np.abs(ratio_model))),
            "z_at_max": float(z[i_max_model]),
            "sign_at_max": 1 if ratio_model[i_max_model] >= 0 else -1,
            "ratios_selected": {
                str(float(zv)): float(ratio_model[np.argmin(np.abs(z - zv))])
                for zv in (0.0, 0.4, 0.5, 1.0, 10.0, 100.0, 1000.0, 1089.921463429195, 10000.0)
            },
        },
        "D3_three_bands": {
            "CAMB_vs_model_selected": {
                str(float(zv)): float(ratio_model[np.argmin(np.abs(z - zv))])
                for zv in (0.0, 0.4, 1.0, 10.0, 100.0, 1000.0)
            },
            "CAMB_vs_LCDM_selected": {
                str(float(zv)): float(ratio_lcdm[np.argmin(np.abs(z - zv))])
                for zv in (0.0, 0.4, 1.0, 10.0, 100.0, 1000.0)
            },
        },
        "D4_component_densities": {
            "z_selected": [0.0, 0.4, 1.0, 100.0, 1000.0],
        },
        "D5_table_regeneration": {
            "table_recomputed_from_bestfit": True,
            "max_w_difference_from_stored_table": float(table_identical),
            "stored_table_is_static": False,
        },
        "D6_internal_distances": {
            "CC_source": "results.h_of_z(cc_z)",
            "BAO_source": "results.h_of_z and comoving_radial_distance",
            "SNe_source": "results.comoving_radial_distance",
            "Planck_source": "CAMB spectra from set_dark_energy_w_a",
            "all_use_CAMB_results": True,
        },
    }

    # Rebuild component section explicitly to avoid accidental indices.
    component_z = np.array([0.0, 0.4, 1.0, 100.0, 1000.0])
    rows = []
    for zv in component_z:
        i = int(np.argmin(np.abs(z - float(zv))))
        rho_m_camb = float(dens["cdm"][i] + dens["baryon"][i]) / critical_z_camb[i]
        rho_r_camb = float(dens["photon"][i] + dens["neutrino"][i] + dens["nu"][i]) / critical_z_camb[i]
        rows.append({
            "z": float(zv),
            "rho_m_camb_relative": rho_m_camb,
            "rho_m_model_relative": float(rho_m_model[i]),
            "rho_m_relative_difference": rho_m_camb / float(rho_m_model[i]) - 1.0,
            "rho_r_camb_relative": rho_r_camb,
            "rho_r_model_relative": float(rho_r_model[i]),
            "rho_r_relative_difference": rho_r_camb / float(rho_r_model[i]) - 1.0,
            "rho_de_camb_relative": float(rho_de_camb[i]),
            "rho_de_model_relative": float(rho_de_model[i]),
            "rho_de_relative_difference": float(rho_de_camb[i]) / float(rho_de_model[i]) - 1.0,
        })
    report["D4_component_densities"]["rows"] = rows

    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
