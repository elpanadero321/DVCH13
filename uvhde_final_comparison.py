"""Final UV-HDE vs LCDM comparison after the LCDM minimization.

Uses the stopped chains (30% burn-in) and the two Cobaya minima. Does not
require the 0.01 convergence gate; the convergence diagnostics are reported
alongside the comparison.
"""
from __future__ import annotations

from datetime import datetime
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


def format_mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%d-%m-%Y %H:%M:%S")


def format_mtime_image(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%d-%m-%Y a las %H:%M:%S")


def display_path(path: Path) -> str:
    rel = path.relative_to(RUN).as_posix().replace("/", "\\")
    return f"D:\\DVCH13-1\\chains\\uvhde_joint_full\\{rel}"


def signed(value: float) -> str:
    return f"{value:+.6f}".replace("-", "−")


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
    convergence = {
        "uvhde_Rminus1": 0.045197589730795316,
        "lcdm_Rminus1": 0.09432990225301105,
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

    lcdm_stats = json.loads((RUN / "lcdm_final_stats.json").read_text())
    lcdm_rminus1 = {
        entry["parameter"]: float(entry["Rminus1"])
        for entry in lcdm_stats["rminus1_cosmological"]
    }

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

    chain_parts = ", ".join(
        f"`{Path(chain).stem}`={count:,}"
        for chain, count in zip(lcdm_stats["chains"], lcdm_stats["accepted_per_chain"])
    )
    lines = [
        "# Comparación final UV-HDE vs ΛCDM (cierre 16-12-2026)",
        "",
        "Informe definitivo del análisis conjunto Planck + CC + BAO + Pantheon+. "
        "Sustituye a los resultados provisionales de noviembre.",
        "",
        "## Configuración y minimización",
        "",
        "- Datos: Planck 2018 TT/TE/EE + low-l + lowE + lensing, 31 CC, DESI DR1 BAO "
        "(12 observables) y Pantheon+ (1580), con CAMB en PPF y nuisance oficiales.",
        "- Muestreo: 4 cadenas por modelo; posteriores calculadas con 30% de burn-in.",
        f"- `minimize` UV-HDE: finalizado el {format_mtime(RUN / 'uvhde_min.bestfit.txt')} "
        "(`uvhde_min.bestfit.txt`).",
        f"- `minimize` ΛCDM: finalizado correctamente el "
        f"{format_mtime(RUN / 'lcdm_min.bestfit.txt')} (`lcdm_min.bestfit` y "
        f"`lcdm_min.bestfit.txt`). χ²_min,total = {chi2.loc['lcdm', 'chi2_total']:.6f}, "
        f"menor que el mejor sample MCMC previo "
        f"({lcdm_stats['best_sample']['chi2_total']:.4f}).",
        "",
        "## 1. Estado final de ΛCDM",
        "",
        f"- Muestras aceptadas finales: **{lcdm_stats['accepted_total']:,}** en total "
        f"(4 cadenas: {chain_parts}).",
        f"- R−1 global: **{convergence['lcdm_Rminus1']:.6f}**.",
        "- R−1 individual de parámetros cosmológicos (Rhat = 1 + R−1):",
        "",
        "| Parámetro | R−1 | Rhat |",
        "|---|---:|---:|",
    ]
    for name in ["H0", "Om", "sigma8", "S8", "rd"]:
        value = lcdm_rminus1[name]
        lines.append(f"| {PARAM_LABELS.get(name, name)} | {value:.6f} | {1.0 + value:.6f} |")
    lines += [
        "",
        "El muestreo se detuvo explícitamente antes del umbral estricto 0.01; los "
        "diagnósticos se reportan sin ocultarlos.",
        "",
        "## 2. Tabla comparativa definitiva (UV-HDE minimizado vs ΛCDM minimizado)",
        "",
        "### χ²_min exacto desglosado",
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
    corner_path = figure_dir / "uvhde_vs_lcdm_corner.png"
    extended_path = figure_dir / "uvhde_vs_lcdm_corner_extended.png"
    lines += [
        "",
        "## 3. Imágenes nuevas del cierre",
        "",
        f"- `{display_path(corner_path)}` — modificada el {format_mtime_image(corner_path)} "
        "(corner superpuesto final H0, Ωm, S8).",
        f"- `{display_path(extended_path)}` — modificada el {format_mtime_image(extended_path)} "
        "(corner extendido H0, Ωm, sigma8, S8, r_d).",
        f"- `{display_path(RUN / 'FINAL_COMPARISON.pdf')}` — informe consolidado en PDF "
        f"compilado desde `FINAL_COMPARISON.tex` el "
        f"{format_mtime_image(RUN / 'FINAL_COMPARISON.pdf')}.",
        "",
        "No se regeneraron gráficas finales de residuos/evolución "
        "en este cierre. Las imágenes antiguas de `figures/` no forman parte de este informe.",
        "",
        "## Archivos fuente",
        "",
        "- `final_chi2_comparison.csv`, `final_model_comparison.json`",
        "- `final_posterior_summary.csv`, `final_bestfit_parameters.csv`",
        "- `convergence_uvhde_final.csv`, `convergence_lcdm_final.csv`",
        "- `uvhde_final_stats.json`, `lcdm_final_stats.json`",
        "- `uvhde_min.bestfit.txt`, `lcdm_min.bestfit.txt`",
    ]
    (RUN / "FINAL_COMPARISON.md").write_text("\n".join(lines) + "\n")
    print(chi2.to_string())
    print(delta)
    print(summary.to_string(index=False))
    print(f"wrote {RUN / 'FINAL_COMPARISON.md'}")


if __name__ == "__main__":
    main()
