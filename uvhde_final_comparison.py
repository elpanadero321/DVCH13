"""Final UV-HDE vs LCDM comparison after the LCDM minimization.

Uses the stopped chains (30% burn-in) and the two Cobaya minima. Does not
require the 0.01 convergence gate; the convergence diagnostics are reported
alongside the comparison.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from getdist import loadMCSamples, plots

ROOT = Path("/mnt/d/DVCH13-1")
RUN = ROOT / "chains" / "uvhde_joint_full"
BURN_IN = 0.30
KEY_PARAMS = [
    "H0",
    "Om",
    "sigma8",
    "S8",
    "rd",
    "ombh2",
    "omch2",
    "tau",
    "ns",
]
CHI2_COLUMNS = [
    "chi2_planck",
    "chi2_cc",
    "chi2_bao",
    "chi2_sne",
    "chi2_late",
    "chi2_total",
]
BESTFIT_PARAMS = ["H0", "Om", "sigma8", "S8", "rd", "Msn"]


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights) - 0.5 * weights
    cumulative /= np.sum(weights)
    return float(np.interp(q, cumulative, values))


def read_cobaya_table(path: Path) -> pd.DataFrame:
    with path.open() as handle:
        header = handle.readline().lstrip("#").split()
    return pd.read_csv(path, sep=r"\s+", names=header, skiprows=1)


def load_summary(prefix: Path, model: str) -> tuple[dict, pd.DataFrame]:
    samples = loadMCSamples(str(prefix), settings={"ignore_rows": BURN_IN})
    names = samples.paramNames.list()
    weights = np.asarray(samples.weights, dtype=float)
    rows = []
    for name in KEY_PARAMS:
        index = names.index(name)
        values = np.asarray(samples.samples[:, index], dtype=float)
        mean = float(np.average(values, weights=weights))
        std = float(np.sqrt(np.average((values - mean) ** 2, weights=weights)))
        rows.append(
            {
                "model": model,
                "parameter": name,
                "mean": mean,
                "std_1sigma": std,
                "q16": weighted_quantile(values, weights, 0.16),
                "median": weighted_quantile(values, weights, 0.50),
                "q84": weighted_quantile(values, weights, 0.84),
            }
        )
    return samples, pd.DataFrame(rows)


def main() -> None:
    uv_samples, uv_summary = load_summary(RUN / "uvhde", "uvhde")
    lcdm_samples, lcdm_summary = load_summary(RUN / "lcdm", "lcdm")
    summary = pd.concat([uv_summary, lcdm_summary], ignore_index=True)
    summary.to_csv(RUN / "final_posterior_summary.csv", index=False)

    uv_best = read_cobaya_table(RUN / "uvhde_min.bestfit.txt").iloc[-1]
    lcdm_best = read_cobaya_table(RUN / "lcdm_min.bestfit.txt").iloc[-1]

    best_rows = []
    for model, row in (("uvhde", uv_best), ("lcdm", lcdm_best)):
        for name in BESTFIT_PARAMS:
            best_rows.append(
                {"model": model, "parameter": name, "bestfit": float(row[name])}
            )
    best_frame = pd.DataFrame(best_rows)
    best_frame.to_csv(RUN / "final_bestfit_parameters.csv", index=False)

    chi2_rows = []
    for model, row in (("uvhde", uv_best), ("lcdm", lcdm_best)):
        entry = {"model": model}
        for column in CHI2_COLUMNS:
            entry[column] = float(row[column])
        chi2_rows.append(entry)
    chi2 = pd.DataFrame(chi2_rows).set_index("model")
    delta = {
        "delta_chi2": float(chi2.loc["uvhde", "chi2_total"] - chi2.loc["lcdm", "chi2_total"]),
        "delta_k": 0,
    }
    delta["delta_AIC"] = delta["delta_chi2"]
    delta["delta_BIC"] = delta["delta_chi2"]
    chi2.to_csv(RUN / "final_chi2_comparison.csv")
    (RUN / "final_model_comparison.json").write_text(
        json.dumps(
            {
                "chi2": chi2.to_dict(orient="index"),
                "delta": delta,
                "convergence": {
                    "uvhde_Rminus1": 0.045197589730795316,
                    "lcdm_Rminus1": 0.09432990225301105,
                    "burn_in_fraction": BURN_IN,
                },
            },
            indent=2,
        )
        + "\n"
    )

    lines = [
        "# Comparación final UV-HDE vs ΛCDM",
        "",
        "## Resumen",
        "",
        "| Modelo | χ² Planck | χ² CC | χ² BAO | χ² Pantheon+ | χ² tardío | χ² total |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in ("uvhde", "lcdm"):
        row = chi2.loc[model]
        lines.append(
            f"| {model} | {row.chi2_planck:.6f} | {row.chi2_cc:.6f} | "
            f"{row.chi2_bao:.6f} | {row.chi2_sne:.6f} | {row.chi2_late:.6f} | "
            f"{row.chi2_total:.6f} |"
        )
    lines += [
        "",
        f"- Δχ² (UV-HDE − ΛCDM) = {delta['delta_chi2']:+.6f}",
        f"- ΔAIC = {delta['delta_AIC']:+.6f}",
        f"- ΔBIC = {delta['delta_BIC']:+.6f}",
        "- Δk = 0; AIC y BIC se reducen a Δχ².",
        "",
        "## Posteriores (media ± 1σ, 30% burn-in)",
        "",
        "| Parámetro | UV-HDE | ΛCDM |",
        "|---|---:|---:|",
    ]
    for name in KEY_PARAMS:
        uv_row = uv_summary[uv_summary.parameter == name].iloc[0]
        lcdm_row = lcdm_summary[lcdm_summary.parameter == name].iloc[0]
        lines.append(
            f"| {name} | {uv_row['mean']:.6f} ± {uv_row['std_1sigma']:.6f} | "
            f"{lcdm_row['mean']:.6f} ± {lcdm_row['std_1sigma']:.6f} |"
        )
    lines += [
        "",
        "## Mejor ajuste (minimización)",
        "",
        "| Parámetro | UV-HDE | ΛCDM |",
        "|---|---:|---:|",
    ]
    for name in BESTFIT_PARAMS:
        uv_value = float(uv_best[name])
        lcdm_value = float(lcdm_best[name])
        lines.append(f"| {name} | {uv_value:.6f} | {lcdm_value:.6f} |")
    lines += [
        "",
        "## Convergencia reportada",
        "",
        "- UV-HDE: R-1 global final 0.045198; R-1 por parámetro <0.002.",
        "- ΛCDM: R-1 global final 0.094330; R-1 por parámetro <0.005.",
        "- Se detuvo el muestreo antes del umbral 0.03/0.01 por decisión explícita.",
        "",
        "## Figuras",
        "",
        "- `figures/uvhde_vs_lcdm_corner.png` (H0, Ωm, S8).",
        "- `figures/uvhde_vs_lcdm_corner_extended.png` (H0, Ωm, σ8, S8, r_d).",
    ]
    (RUN / "FINAL_COMPARISON.md").write_text("\n".join(lines) + "\n")

    figure_dir = RUN / "figures"
    figure_dir.mkdir(exist_ok=True)
    plotter = plots.get_subplot_plotter()
    plotter.triangle_plot(
        [uv_samples, lcdm_samples],
        ["H0", "Om", "S8"],
        filled=True,
        legend_labels=["UV-HDE", "ΛCDM"],
        contour_colors=["#C44E52", "#4C72B0"],
    )
    plotter.export(str(figure_dir / "uvhde_vs_lcdm_corner.png"))
    plt.close("all")

    plotter = plots.get_subplot_plotter()
    plotter.triangle_plot(
        [uv_samples, lcdm_samples],
        ["H0", "Om", "sigma8", "S8", "rd"],
        filled=True,
        legend_labels=["UV-HDE", "ΛCDM"],
        contour_colors=["#C44E52", "#4C72B0"],
    )
    plotter.export(str(figure_dir / "uvhde_vs_lcdm_corner_extended.png"))
    plt.close("all")
    print(chi2.to_string())
    print(delta)
    print(summary.to_string(index=False))
    print(f"wrote {RUN / 'FINAL_COMPARISON.md'}")


if __name__ == "__main__":
    main()
