"""Measure CAMB precision noise at UV-HDE and LCDM best-fit points."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from uvhde_joint_likelihood import UVHDEJointLikelihood

ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "chains" / "uvhde_joint_dr2"
OUT = RUN_DIR / "camb_noise_check.json"
COMPONENTS = (
    "chi2_planck",
    "chi2_cc",
    "chi2_bao",
    "chi2_sne",
    "chi2_late",
    "chi2_total",
)


def read_bestfit(model: str) -> dict[str, float]:
    path = RUN_DIR / f"{model}_min.bestfit.txt"
    with path.open() as handle:
        header = handle.readline().lstrip("#").split()
    frame = pd.read_csv(path, sep=r"\s+", names=header, skiprows=1)
    row = frame.iloc[-1]
    return {name: float(row[name]) for name in header if name in row}


def evaluate(model: str, point: dict[str, float], high: bool) -> dict[str, float]:
    likelihood = UVHDEJointLikelihood(model)
    likelihood.initialize()
    nuisance = {
        name: value
        for name, value in point.items()
        if name not in {
            "weight",
            "Om",
            "sigma8",
            "S8",
            "rd",
            "Msn",
            "H0",
            "ombh2",
            "omch2",
            "tau",
            "ln10As",
            "ns",
            *COMPONENTS,
            "minuslogpost",
            "minuslogprior",
            "chi2",
        }
        and not name.startswith("minuslogprior")
        and not name.startswith("chi2")
    }
    logp, derived = likelihood.evaluate(
        H0=point["H0"],
        ombh2=point["ombh2"],
        omch2=point["omch2"],
        tau=point["tau"],
        ln10As=point["ln10As"],
        ns=point["ns"],
        Msn=point["Msn"],
        accuracy_boost=2.0 if high else 1.0,
        l_sample_boost=2.0 if high else 1.0,
        l_accuracy_boost=2.0 if high else 1.0,
        kmax_boost=2.0 if high else 1.0,
        **nuisance,
    )
    if not __import__("numpy").isfinite(logp):
        raise RuntimeError(f"Non-finite log-likelihood for {model}, high={high}")
    return {name: float(derived[name]) for name in COMPONENTS}


def run_check() -> dict:
    report = {"precision_A": "CAMB defaults", "precision_B": {
        "AccuracyBoost": 2,
        "lSampleBoost": 2,
        "lAccuracyBoost": 2,
        "KmaxBoost": 2,
    }, "models": {}, "criterion": "absolute component difference < 0.3"}
    for model in ("uvhde", "lcdm"):
        point = read_bestfit(model)
        current = evaluate(model, point, high=False)
        high = evaluate(model, point, high=True)
        differences = {
            name: float(high[name] - current[name])
            for name in COMPONENTS
        }
        report["models"][model] = {
            "bestfit_file": str(RUN_DIR / f"{model}_min.bestfit.txt"),
            "A": current,
            "B": high,
            "B_minus_A": differences,
            "passes": bool(all(abs(value) < 0.3 for value in differences.values())),
        }
    report["verdict"] = (
        "CAMB_NOISE_PASSES"
        if all(
            value["passes"] for value in report["models"].values()
        )
        else "CAMB_NOISE_EXCEEDS_THRESHOLD"
    )
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_check()
