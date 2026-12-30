"""Final tables and figures for converged UV-HDE/LCDM joint Cobaya chains.

The script refuses to publish anything unless both models converged, the
independent R-hat check is below 1.02 and every varying parameter has ESS>100.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from emcee.autocorr import AutocorrError, integrated_time
from getdist import loadMCSamples, plots
import numpy as np
import pandas as pd
from scipy.optimize import brentq
import yaml

import dvch_vs_lcdm_real as late_data
from realdata import desi_dr2
from uvhde_joint_likelihood import (
    H0_FIDUCIAL,
    OMEGA_R0_FIDUCIAL,
    UVHDEJointLikelihood,
)

SUMMARY_PARAMS = (
    "H0",
    "Om",
    "sigma8",
    "S8",
    "rd",
    "Msn",
    "ombh2",
    "omch2",
    "tau",
    "ln10As",
    "ns",
)
NON_PARAM = {"weight", "minuslogpost", "minuslogprior", "chi2"}
IGNORE_FRACTION = 0.30
MIN_ESS = 100.0


def read_cobaya_table(path: Path) -> pd.DataFrame:
    with path.open() as handle:
        header = handle.readline().lstrip("#").split()
    return pd.read_csv(path, sep=r"\s+", names=header, skiprows=1)


def chain_paths(prefix: Path) -> list[Path]:
    paths = [
        path
        for path in prefix.parent.glob(f"{prefix.name}.*.txt")
        if path.stem.removeprefix(prefix.name + ".").isdigit()
    ]
    return sorted(paths, key=lambda path: int(path.stem.rsplit(".", 1)[1]))


def load_posterior_frames(prefix: Path) -> list[pd.DataFrame]:
    frames = []
    for path in chain_paths(prefix):
        frame = read_cobaya_table(path)
        start = int(np.floor(IGNORE_FRACTION * len(frame)))
        frame = frame.iloc[start:].reset_index(drop=True)
        if len(frame) >= 2:
            frames.append(frame)
    if len(frames) < 2:
        raise RuntimeError(f"Need at least two populated chains for {prefix}")
    return frames


def check_cobaya_convergence(run_dir: Path, model: str) -> dict:
    prefix = run_dir / model
    checkpoint_path = prefix.with_suffix(".checkpoint")
    progress_path = prefix.with_suffix(".progress")
    if not checkpoint_path.is_file() or not progress_path.is_file():
        raise RuntimeError(f"{model}: missing checkpoint/progress files")
    checkpoint = yaml.safe_load(checkpoint_path.read_text())
    mcmc = checkpoint["sampler"]["mcmc"]
    progress = read_cobaya_table(progress_path)
    if progress.empty:
        raise RuntimeError(f"{model}: empty progress file")
    last = progress.iloc[-1]
    converged = bool(mcmc.get("converged", False))
    r_minus_1 = float(mcmc.get("Rminus1_last", last["Rminus1"]))
    cl = float(last["Rminus1_cl"])
    if not converged or r_minus_1 >= 0.01:
        raise RuntimeError(
            f"{model}: Cobaya convergence not demonstrated: "
            f"converged={converged}, R-1={r_minus_1}"
        )
    if np.isfinite(cl) and cl >= 0.1:
        raise RuntimeError(f"{model}: confidence-limit R-1={cl} >= 0.1")
    return {
        "converged": converged,
        "Rminus1": r_minus_1,
        "Rminus1_cl": cl,
        "acceptance_rate": float(last["acceptance_rate"]),
        "N": float(last["N"]),
        "timestamp": str(last["timestamp"]),
    }


def parameter_columns(frames: list[pd.DataFrame]) -> list[str]:
    columns = []
    for name in frames[0].columns:
        if name in NON_PARAM or name.startswith(("minuslogprior__", "chi2")):
            continue
        values = np.concatenate([frame[name].to_numpy(dtype=float) for frame in frames])
        if np.all(np.isfinite(values)) and np.ptp(values) > 0.0:
            columns.append(name)
    return columns


def independent_diagnostics(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Classic multi-chain R-hat and autocorrelation ESS after 30% burn-in."""
    rows = []
    for name in parameter_columns(frames):
        expanded = []
        for frame in frames:
            values = frame[name].to_numpy(dtype=float)
            weights = frame["weight"].to_numpy(dtype=int)
            expanded.append(np.repeat(values, weights))
        n = min(map(len, expanded))
        if n < 100:
            raise RuntimeError(f"Only {n} weighted post-burn samples for {name}")
        array = np.asarray([chain[:n] for chain in expanded]).T
        m = array.shape[1]
        means = array.mean(axis=0)
        within = array.var(axis=0, ddof=1).mean()
        between = n * means.var(ddof=1)
        if within == 0.0:
            continue
        rhat = float(np.sqrt(((n - 1.0) * within + between) / (n * within)))
        try:
            tau = float(integrated_time(array[:, :, None], quiet=True)[0])
            ess = n * m / tau
        except (AutocorrError, ValueError) as exc:
            raise RuntimeError(f"ESS is not stable for {name}: {exc}") from exc
        rows.append({"parameter": name, "Rhat_independent": rhat, "ESS": ess})
    result = pd.DataFrame(rows)
    if result.empty:
        raise RuntimeError("No varying parameters available for diagnostics")
    worst = result.iloc[result["ESS"].idxmin()]
    max_rhat = result["Rhat_independent"].max()
    if max_rhat - 1.0 >= 0.02:
        raise RuntimeError(f"Independent R-hat exceeds 1.02: {max_rhat}")
    if worst["ESS"] < MIN_ESS:
        raise RuntimeError(
            f"ESS<{MIN_ESS} for {worst['parameter']}: {worst['ESS']}"
        )
    return result


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights) - 0.5 * weights
    cumulative /= np.sum(weights)
    return float(np.interp(quantile, cumulative, values))


def summarize(samples, model: str) -> list[dict]:
    names = samples.paramNames.list()
    rows = []
    for name in SUMMARY_PARAMS:
        index = names.index(name)
        values = samples.samples[:, index]
        weights = samples.weights
        mean = float(np.average(values, weights=weights))
        std = float(np.sqrt(np.average((values - mean) ** 2, weights=weights)))
        q16 = weighted_quantile(values, weights, 0.16)
        median = weighted_quantile(values, weights, 0.50)
        q84 = weighted_quantile(values, weights, 0.84)
        rows.append(
            {
                "model": model,
                "parameter": name,
                "mean": mean,
                "std_1sigma": std,
                "q16": q16,
                "median": median,
                "q84": q84,
            }
        )
    return rows


def bestfit_row(run_dir: Path, model: str) -> pd.Series:
    path = run_dir / f"{model}_min.bestfit.txt"
    if not path.is_file():
        raise RuntimeError(f"Missing minimization result: {path}")
    frame = read_cobaya_table(path)
    if frame.empty:
        raise RuntimeError(f"Empty minimization result: {path}")
    return frame.iloc[-1]


def radiation_at(H0: float) -> float:
    """Legacy radiation approximation retained for historical diagnostics."""
    return OMEGA_R0_FIDUCIAL * (H0_FIDUCIAL / H0) ** 2


def lcdm_e2(z, omega_m: float, H0: float) -> np.ndarray:
    """Legacy LCDM expansion helper; the joint likelihood uses full CAMB densities."""
    omega_r = radiation_at(H0)
    x = 1.0 + np.asarray(z, dtype=float)
    return omega_r * x**4 + omega_m * x**3 + 1.0 - omega_m - omega_r


def make_theory_figure(run_dir: Path, summaries: pd.DataFrame) -> None:
    medians = {
        model: summaries[summaries.model == model].set_index("parameter")["median"]
        for model in ("uvhde", "lcdm")
    }
    likelihoods = {}
    camb_results = {}
    sound_horizons = {}
    for model in ("uvhde", "lcdm"):
        values = medians[model]
        likelihood = UVHDEJointLikelihood(model)
        likelihood.initialize()
        params = likelihood.params_for(
            float(values.H0),
            float(values.ombh2),
            float(values.omch2),
            float(values.tau),
            float(values.ln10As),
            float(values.ns),
        )
        likelihoods[model] = likelihood
        camb_results[model] = likelihood._camb.get_results(params)
        sound_horizons[model] = float(
            camb_results[model].get_derived_params()["rdrag"]
        )

    z = np.linspace(0.0, 2.5, 600)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    uv_background = likelihoods["uvhde"]._reference_background
    if uv_background is None:
        raise RuntimeError("UV-HDE posterior-median background was not retained")
    z_table = 1.0 / np.asarray(uv_background["a"]) - 1.0
    w_table = np.asarray(uv_background["w"])
    w = np.interp(z, z_table[::-1], w_table[::-1])
    axes[0, 0].plot(z, w, color="C3", lw=2, label="UV-HDE (mediana posterior)")
    axes[0, 0].axhline(-1.0, color="C0", ls="--", label=r"$\Lambda$CDM / $w=-1$")
    crossing_indices = np.flatnonzero((w[:-1] + 1.0) * (w[1:] + 1.0) < 0.0)
    if crossing_indices.size:
        index = int(crossing_indices[0])
        cross = brentq(
            lambda value: float(np.interp(value, z, w)) + 1.0,
            float(z[index]),
            float(z[index + 1]),
        )
        axes[0, 0].plot([cross], [-1.0], "o", color="C3")
    axes[0, 0].set(xlabel="z", ylabel=r"$w_{\rm eff}(z)$", title="Ecuación de estado")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.25)

    for model, color, label in (("uvhde", "C3", "UV-HDE"), ("lcdm", "C0", r"$\Lambda$CDM")):
        h_z = np.asarray(camb_results[model].h_of_z(z), dtype=float) * 299792.458
        axes[0, 1].plot(z, h_z, color=color, lw=2, label=label)
    axes[0, 1].set(xlabel="z", ylabel=r"$H(z)$ [km/s/Mpc]", title="Expansión cósmica")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.25)

    bao_data = desi_dr2.load_desi_dr2()
    residual_frames = []
    mode = np.arange(1, len(bao_data.values) + 1)
    for model, color, label in (("uvhde", "C3", "UV-HDE"), ("lcdm", "C0", r"$\Lambda$CDM")):
        theory = desi_dr2.predict_desi_dr2(
            bao_data, camb_results[model], sound_horizons[model]
        )
        whitened_residual = np.linalg.solve(
            bao_data.covariance_cholesky, bao_data.values - theory
        )
        axes[1, 0].plot(mode, whitened_residual, "o-", color=color, label=label)
        residual_frames.append(
            pd.DataFrame(
                {
                    "model": model,
                    "whitened_mode": mode,
                    "observed_minus_theory": whitened_residual,
                }
            )
        )
    axes[1, 0].axhline(0.0, color="k", lw=1)
    axes[1, 0].axhspan(-1.0, 1.0, color="grey", alpha=0.12, label=r"$\pm1\sigma$")
    axes[1, 0].set(
        xlabel="Modo blanqueado (covarianza completa)",
        ylabel="Residual observado − modelo",
        title="Residuos correlacionados DESI DR2",
    )
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)
    pd.concat(residual_frames, ignore_index=True).to_csv(
        run_dir / "bao_dr2_whitened_residuals.csv", index=False
    )

    z_hd, z_hel, mb, _dmb, cov, _cinv = late_data.load_pantheon()
    bins = pd.qcut(z_hd, 30, labels=False, duplicates="drop")
    variance = np.diag(cov)
    for model in ("uvhde", "lcdm"):
        values = medians[model]
        dm = np.asarray(
            camb_results[model].comoving_radial_distance(z_hd), dtype=float
        )
        dl = (1.0 + z_hel) * dm
        m_sn = float(medians[model].Msn)
        mu = 5.0 * np.log10(dl) + 25.0 + m_sn
        residual = mb - mu
        centers, means, errors = [], [], []
        for bin_index in np.unique(bins):
            mask = bins == bin_index
            weights = 1.0 / variance[mask]
            centers.append(float(np.mean(z_hd[mask])))
            means.append(float(np.sum(weights * residual[mask]) / np.sum(weights)))
            errors.append(float(np.sqrt(1.0 / np.sum(weights))))
        offset = -0.006 if model == "uvhde" else 0.006
        axes[1, 1].errorbar(
            np.asarray(centers) + offset,
            means,
            yerr=errors,
            fmt="o",
            ms=3,
            lw=0.8,
            color="C3" if model == "uvhde" else "C0",
            label="UV-HDE" if model == "uvhde" else "ΛCDM",
        )
    axes[1, 1].axhline(0.0, color="k", lw=1)
    axes[1, 1].set(
        xlabel="z",
        ylabel=r"$\Delta\mu=m_B-\mu_{\rm modelo}$ [mag]",
        title="Pantheon+ (30 bins solo para visualización)",
    )
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.25)

    fig.suptitle("UV-HDE vs ΛCDM: curvas posteriores y datos reales", fontsize=14)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    figure_dir = run_dir / "figures"
    figure_dir.mkdir(exist_ok=True)
    fig.savefig(figure_dir / "uvhde_theory_vs_data.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_report(run_dir: Path, summary: pd.DataFrame, criteria: pd.DataFrame, convergence: dict) -> None:
    delta = criteria.iloc[0]
    direction = "UV-HDE" if delta.delta_chi2 < 0.0 else "ΛCDM"
    lines = [
        "# Comparación UV-HDE vs ΛCDM: DESI DR2",
        "",
        "## Datos y método",
        "",
        "- Planck 2018 TT/TE/EE, low-l, lowE y lensing mediante clik.",
        "- DESI DR2 ALL_GCcomb: 13 observables BAO con la covarianza oficial completa.",
        "- Pantheon+: 1580 SNe con covarianza STAT+SYS completa.",
        "- 31 cronómetros cósmicos.",
        "- Neutrinos fijos en ambos modelos: mnu=0.06 eV, N_eff=3.046 y una especie masiva.",
        "- El fondo UV-HDE resuelve por separado bariones/CDM, fotones y densidades neutrínicas de CAMB.",
        "- Una evaluación CAMB por punto; PPF para el cruce w=-1.",
        "- UV-HDE no tiene parámetros cosmológicos adicionales frente a ΛCDM.",
        "- Burn-in independiente del 30%; cuatro cadenas por modelo.",
        "",
        "## Convergencia",
        "",
        "| Modelo | Cobaya R-1 | R-1 contornos | aceptación | R-hat máx. independiente | ESS mínimo |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in ("uvhde", "lcdm"):
        info = convergence[model]
        lines.append(
            f"| {model} | {info['cobaya']['Rminus1']:.5f} | "
            f"{info['cobaya']['Rminus1_cl']:.5f} | {info['cobaya']['acceptance_rate']:.3f} | "
            f"{info['max_independent_Rhat']:.5f} | {info['min_ESS']:.1f} |"
        )
    lines += [
        "",
        "## Posteriores (media ± 1σ)",
        "",
        "| Modelo | Parámetro | Media | Error 1σ | Mediana | q16 | q84 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.model} | {row.parameter} | {row.mean:.6g} | {row.std_1sigma:.4g} | "
            f"{row.median:.6g} | {row.q16:.6g} | {row.q84:.6g} |"
        )
    lines += [
        "",
        "## Comparación global en el mínimo de chi²",
        "",
        f"- χ² UV-HDE = {delta.chi2_uvhde:.6f}",
        f"- χ² ΛCDM = {delta.chi2_lcdm:.6f}",
        f"- Δχ² (UV-HDE − ΛCDM) = {delta.delta_chi2:+.6f}",
        f"- ΔAIC = {delta.delta_AIC:+.6f}",
        f"- ΔBIC = {delta.delta_BIC:+.6f}",
        "- Δk = 0; por eso las penalizaciones AIC y BIC se cancelan en la diferencia.",
        "",
        f"El mínimo nominal favorece a **{direction}** en este conjunto de datos. "
        "La igualdad ΔAIC=ΔBIC=Δχ² se debe a Δk=0 y no equivale a una razón de evidencia "
        "bayesiana. Como n=1/3 y β=1 se eligieron tras explorar esos parámetros, "
        "la selección a posteriori tampoco queda penalizada aquí; no se debe interpretar "
        "este resultado como evidencia definitiva del modelo.",
        "",
        "## Figuras",
        "",
        "- `figures/uvhde_vs_lcdm_corner.png`: H0, Ωm y S8 con GetDist.",
        "- `figures/uvhde_theory_vs_data.png`: w_eff, H(z), residuos blanqueados BAO y Pantheon+.",
        "",
        "## Archivos numéricos",
        "",
        "- `posterior_summary.csv`, `convergence_uvhde.csv`, `convergence_lcdm.csv`.",
        "- `global_model_comparison.csv`, `bestfit_key_parameters.csv`.",
        "- `bao_dr2_whitened_residuals.csv`.",
    ]
    (run_dir / "SCIENTIFIC_REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    archived_dr1_run = (Path(__file__).resolve().parent / "chains" / "uvhde_joint_full").resolve()
    if run_dir == archived_dr1_run:
        raise RuntimeError(
            "This report generator uses DESI DR2; the requested directory contains "
            "archived DESI DR1 results."
        )

    convergence = {}
    summaries = []
    getdist_samples = {}
    for model in ("uvhde", "lcdm"):
        if not (run_dir / f"{model}.done").is_file():
            raise RuntimeError(f"{model}: .done marker is absent; run is not complete")
        cobaya = check_cobaya_convergence(run_dir, model)
        frames = load_posterior_frames(run_dir / model)
        diagnostics = independent_diagnostics(frames)
        diagnostics.to_csv(run_dir / f"convergence_{model}.csv", index=False)
        samples = loadMCSamples(
            str(run_dir / model), settings={"ignore_rows": IGNORE_FRACTION}
        )
        getdist_samples[model] = samples
        summaries.extend(summarize(samples, model))
        convergence[model] = {
            "cobaya": cobaya,
            "max_independent_Rhat": float(diagnostics.Rhat_independent.max()),
            "min_ESS": float(diagnostics.ESS.min()),
        }

    summary = pd.DataFrame(summaries)
    summary.to_csv(run_dir / "posterior_summary.csv", index=False)

    best_uv = bestfit_row(run_dir, "uvhde")
    best_lcdm = bestfit_row(run_dir, "lcdm")
    delta_chi2 = float(best_uv.chi2_total - best_lcdm.chi2_total)
    criteria = pd.DataFrame(
        [
            {
                "chi2_uvhde": float(best_uv.chi2_total),
                "chi2_lcdm": float(best_lcdm.chi2_total),
                "chi2_planck_uvhde": float(best_uv.chi2_planck),
                "chi2_planck_lcdm": float(best_lcdm.chi2_planck),
                "chi2_late_uvhde": float(best_uv.chi2_late),
                "chi2_late_lcdm": float(best_lcdm.chi2_late),
                "delta_chi2": delta_chi2,
                "delta_k": 0,
                "delta_AIC": delta_chi2,
                "delta_BIC": delta_chi2,
            }
        ]
    )
    criteria.to_csv(run_dir / "global_model_comparison.csv", index=False)

    key_rows = []
    for model, best in (("uvhde", best_uv), ("lcdm", best_lcdm)):
        for name in (*SUMMARY_PARAMS, "chi2_planck", "chi2_late", "chi2_total"):
            key_rows.append({"model": model, "parameter": name, "bestfit": float(best[name])})
    pd.DataFrame(key_rows).to_csv(run_dir / "bestfit_key_parameters.csv", index=False)

    figure_dir = run_dir / "figures"
    figure_dir.mkdir(exist_ok=True)
    plotter = plots.get_subplot_plotter()
    plotter.triangle_plot(
        [getdist_samples["uvhde"], getdist_samples["lcdm"]],
        ["H0", "Om", "S8"],
        filled=True,
        legend_labels=["UV-HDE", "ΛCDM"],
        contour_colors=["#C44E52", "#4C72B0"],
    )
    plotter.export(str(figure_dir / "uvhde_vs_lcdm_corner.png"))
    plt.close("all")
    make_theory_figure(run_dir, summary)
    write_report(run_dir, summary, criteria, convergence)
    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "convergence": convergence,
                "criteria": criteria.iloc[0].to_dict(),
                "posterior": summaries,
            },
            indent=2,
        )
        + "\n"
    )
    print(criteria.to_string(index=False))
    print(summary.to_string(index=False))
    print(f"Final tables, report and figures written to {run_dir}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        main()
