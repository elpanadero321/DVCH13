"""Final UV-HDE vs LCDM comparison after the LCDM minimization.

Uses the stopped chains (30% burn-in) and the two Cobaya minima. Does not
require the 0.01 convergence gate; the convergence diagnostics are reported
alongside the comparison.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from getdist import loadMCSamples, plots

ROOT = Path(__file__).resolve().parent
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
BESTFIT_PARAMS = KEY_PARAMS
MODEL_LABELS = {"uvhde": "UV-HDE", "lcdm": "ΛCDM"}
PARAM_LABELS = {"Om": "Ωm", "ns": "n_s"}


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


def signed(value: float) -> str:
    return f"{value:+.6f}".replace("-", "−")


def accepted_counts(prefix: Path) -> list[int]:
    counts = []
    for chain_number in range(1, 5):
        path = Path(f"{prefix}.{chain_number}.txt")
        with path.open(encoding="utf-8") as handle:
            counts.append(
                sum(1 for line in handle if line.strip() and not line.lstrip().startswith("#"))
            )
    return counts


def checkpoint_status(model: str) -> tuple[bool, float]:
    text = (RUN / f"{model}.checkpoint").read_text(encoding="utf-8")
    converged = re.search(r"^\s+converged:\s*(true|false)\s*$", text, re.MULTILINE)
    rminus1 = re.search(r"^\s+Rminus1_last:\s*([0-9.eE+-]+)\s*$", text, re.MULTILINE)
    if converged is None or rminus1 is None:
        raise ValueError(f"Missing convergence fields in {model}.checkpoint")
    return converged.group(1) == "true", float(rminus1.group(1))


def last_log_value(model: str, diagnostic: str) -> float:
    text = (RUN / f"{model}.resume.log").read_text(encoding="utf-8", errors="replace")
    matches = re.findall(
        rf"Convergence of {re.escape(diagnostic)}: R-1 = ([0-9.]+)", text
    )
    if not matches:
        raise ValueError(f"Missing {diagnostic} convergence diagnostic in {model}.resume.log")
    return float(matches[-1])


def main() -> None:
    raise SystemExit(
        "This legacy report builder writes to archived DESI DR1 outputs. "
        "Use uvhde_joint_results.py with the new chains/uvhde_joint_dr2 directory."
    )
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
    uv_converged, uv_rminus1 = checkpoint_status("uvhde")
    lcdm_converged, lcdm_rminus1 = checkpoint_status("lcdm")
    convergence = {
        "uvhde_converged": uv_converged,
        "uvhde_Rminus1_last": uv_rminus1,
        "lcdm_converged": lcdm_converged,
        "lcdm_Rminus1_last": lcdm_rminus1,
        "lcdm_Rminus1_means": last_log_value("lcdm", "means"),
        "lcdm_Rminus1_bounds": last_log_value("lcdm", "bounds"),
        "burn_in_fraction": BURN_IN,
    }
    chi2.to_csv(RUN / "final_chi2_comparison.csv")
    (RUN / "final_model_comparison.json").write_text(
        json.dumps(
            {
                "chi2": chi2.to_dict(orient="index"),
                "delta": delta,
                "convergence": convergence,
            },
            indent=2,
        )
        + "\n"
    )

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

    uv_counts = accepted_counts(RUN / "uvhde")
    lcdm_counts = accepted_counts(RUN / "lcdm")
    uv_count_text = ", ".join(f"{count:,}" for count in uv_counts)
    lcdm_count_text = ", ".join(f"{count:,}" for count in lcdm_counts)
    lines = [
        "# Comparación UV-HDE y ΛCDM",
        "",
        "Comparación de las minimizaciones y cadenas del análisis conjunto "
        "Planck + cronómetros cósmicos (CC) + DESI DR1 BAO + Pantheon+.",
        "",
        "## Conjunto de datos y métodos",
        "",
        "- Planck 2018 TT/TE/EE, low-ℓ, lowE y lensing; 31 CC; DESI DR1 BAO "
        "(12 observables); Pantheon+ (1580 supernovas).",
        "- Cuatro cadenas por modelo; los resúmenes posteriores usan 30% de burn-in.",
        "",
        "## Diagnósticos de las cadenas",
        "",
        f"- UV-HDE: {sum(uv_counts):,} muestras aceptadas "
        f"({uv_count_text} por cadena); último R−1 global guardado "
        f"{convergence['uvhde_Rminus1_last']:.6f}. "
        f"Estado del checkpoint: {'convergido' if uv_converged else 'no convergido'}.",
        f"- ΛCDM: {sum(lcdm_counts):,} muestras aceptadas "
        f"({lcdm_count_text} por cadena); convergencia configurada "
        f"{'alcanzada' if lcdm_converged else 'no alcanzada'} "
        f"(R−1 de medias {convergence['lcdm_Rminus1_means']:.6f}; "
        f"R−1 de límites {convergence['lcdm_Rminus1_bounds']:.6f}).",
        "- Ninguna cadena alcanza el criterio más estricto R−1 < 0.01; "
        "interprete las incertidumbres posteriores con cautela.",
        "",
    ]
    lines += [
        "## Comparación de las minimizaciones",
        "",
        "### χ² mínimo por conjunto de datos",
        "",
        "| Modelo | χ² Planck | χ² CC | χ² BAO | χ² Pantheon+ | χ² Tardío | χ² Total |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in ("uvhde", "lcdm"):
        row = chi2.loc[model]
        lines.append(
            f"| {MODEL_LABELS[model]} | {row.chi2_planck:.6f} | {row.chi2_cc:.6f} | "
            f"{row.chi2_bao:.6f} | {row.chi2_sne:.6f} | {row.chi2_late:.6f} | "
            f"{row.chi2_total:.6f} |"
        )
    lines += [
        "",
        "Con Δ = UV-HDE − ΛCDM y Δk = 0:",
        "",
        f"- Δχ² = **{signed(delta['delta_chi2'])}**",
        f"- ΔAIC = **{signed(delta['delta_AIC'])}**",
        f"- ΔBIC = **{signed(delta['delta_BIC'])}**",
        "",
        "La igualdad de ΔAIC, ΔBIC y Δχ² se debe a Δk = 0 para esta "
        "especialización fija. UV-HDE presenta un mejor ajuste mínimo nominal "
        "en estos datos, pero n = 1/3 y β = 1 se fijaron tras explorar esos "
        "parámetros; esta selección posterior no está penalizada por Δk = 0. "
        "La comparación no constituye evidencia bayesiana ni un veredicto "
        "definitivo a favor del modelo.",
        "",
        "### Parámetros: best-fit y media ± 1σ",
        "",
        "| Parámetro | UV-HDE best-fit | ΛCDM best-fit | UV-HDE media ± 1σ | ΛCDM media ± 1σ |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in KEY_PARAMS:
        uv_row = uv_summary[uv_summary.parameter == name].iloc[0]
        lcdm_row = lcdm_summary[lcdm_summary.parameter == name].iloc[0]
        lines.append(
            f"| {PARAM_LABELS.get(name, name)} | {float(uv_best[name]):.6f} | "
            f"{float(lcdm_best[name]):.6f} | {uv_row['mean']:.6f} ± "
            f"{uv_row['std_1sigma']:.6f} | {lcdm_row['mean']:.6f} ± "
            f"{lcdm_row['std_1sigma']:.6f} |"
        )
    (RUN / "FINAL_COMPARISON.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(chi2.to_string())
    print(delta)
    print(summary.to_string(index=False))
    print(f"wrote {RUN / 'FINAL_COMPARISON.md'}")


if __name__ == "__main__":
    main()
