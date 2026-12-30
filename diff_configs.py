"""Compare effective Cobaya UV-HDE and LCDM configurations."""
from __future__ import annotations

import json
import os
from pathlib import Path

from run_uvhde_joint_mcmc import build_info

ROOT = Path(__file__).resolve()
OUT = ROOT.parent / "chains" / "uvhde_joint_dr2" / "config_diff.json"


def public_info(model: str) -> dict:
    os.environ["UVHDE_MODEL"] = model
    os.environ["UVHDE_SAMPLER"] = "minimize"
    os.environ["UVHDE_CHAIN_OUTPUT"] = str(
        ROOT.parent / "chains" / "uvhde_joint_dr2" / f"{model}_config_check"
    )
    info = build_info()
    return {
        "likelihood": {
            name: {
                key: (
                    getattr(value, "__name__", str(value))
                    if key == "external"
                    else value
                )
                for key, value in likelihood.items()
            }
            for name, likelihood in info["likelihood"].items()
        },
        "params": info["params"],
        "prior": info.get("prior", {}),
        "sampler": info["sampler"],
    }


def recursive_diff(a: object, b: object, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        differences = []
        keys = sorted(set(a) | set(b))
        for key in keys:
            child = f"{path}.{key}" if path else str(key)
            if key not in a or key not in b:
                differences.append(f"{child}: missing on one side")
            else:
                differences.extend(recursive_diff(a[key], b[key], child))
        return differences
    if isinstance(a, list) and isinstance(b, list):
        return [] if a == b else [f"{path}: lists differ"]
    if a != b:
        return [f"{path}: UV-HDE={a!r}; LCDM={b!r}"]
    return []


def main() -> None:
    uv = public_info("uvhde")
    lcdm = public_info("lcdm")
    all_differences = recursive_diff(uv, lcdm)
    cosmological = {
        name: uv["params"][name]
        for name in ("H0", "ombh2", "omch2", "tau", "ln10As", "ns", "Msn")
    }
    nuisance_uv = {
        name: value
        for name, value in uv["params"].items()
        if name not in cosmological and not name.startswith("chi2")
        and name not in {"Om", "sigma8", "S8", "rd"}
    }
    nuisance_lcdm = {
        name: value
        for name, value in lcdm["params"].items()
        if name not in cosmological and not name.startswith("chi2")
        and name not in {"Om", "sigma8", "S8", "rd"}
    }
    report = {
        "all_differences": all_differences,
        "cosmological_params": cosmological,
        "nuisance_equal": nuisance_uv == nuisance_lcdm,
        "nuisance_uv": nuisance_uv,
        "nuisance_lcdm": nuisance_lcdm,
        "likelihood_sector_uvhde": uv["likelihood"],
        "likelihood_sector_lcdm": lcdm["likelihood"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
