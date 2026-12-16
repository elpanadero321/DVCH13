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
from scipy.integrate import quad
from scipy.optimize import brentq
import yaml

import dvch_vs_lcdm_real as late_data
from uvhde_cosmology import UVHDEPlanckCosmology
from uvhde_joint_likelihood import (
    H0_FIDUCIAL,
    OMEGA_R0_FIDUCIAL,
    C_KMS,
)

SUMMARY_PARAMS = ("H0", "Om", "sigma8", "S8", "rd", "Msn")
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
    return OMEGA_R0_FIDUCIAL * (H0_FIDUCIAL / H0) ** 2


def lcdm_e2(z, omega_m: float, H0: float) -> np.ndarray:
    omega_r = radiation_at(H0)
    x = 1.0 + np.asarray(z, dtype=float)
    return omega_r * x**4 + omega_m * x**3 + 1.0 - omega_m - omega_r


def distance_grid(model: str, H0: float, omega_m: float, z_grid: np.ndarray) -> np.ndarray:
    if model == "uvhde":
        cosmo = UVHDEPlanckCosmology(H0, omega_m, radiation_at(H0))
        e2 = cosmo.E2_classical(z_grid)
    else:
        e2 = lcdm_e2(z_grid, omega_m, H0)
    inverse_e = 1.0 / np.sqrt(e2)
    integral = np.concatenate(
        [[0.0], np.cumsum(0.5 * (inverse_e[1:] + inverse_e[:-1]) * np.diff(z_grid))]
    )
    return C_KMS / H0 * integral


def make_theory_figure(run_dir: Path, summaries: pd.DataFrame) -> None:
    medians = {
        model: summaries[summaries.model == model].set_index("parameter")["median"]
        for model in ("uvhde", "lcdm")
    }
    cosmologies = {}
    for model in ("uvhde", "lcdm"):
        values = medians[model]
        if model == "uvhde":
            cosmologies[model] = UVHDEPlanckCosmology(
                float(values.H0),
                float(values.Om),
                radiation_at(float(values.H0)),
                rd=float(values.rd),
            )

    z = np.linspace(0.0, 2.5, 600)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    uv = cosmologies["uvhde"]
    axes[0, 0].plot(z, uv.w_eff(z), color="C3", lw=2, label="UV-HDE (mediana posterior)")
    axes[0, 0].axhline(-1.0, color="C0", ls="--", label=r"$\Lambda$CDM / $w=-1$")
    axes[0, 0].axvline(0.4014, color="k", ls=":", label=r"cruce fiducial $z=0.4014$")
    try:
        cross = brentq(lambda value: float(uv.w_eff(value)) + 1.0, 0.0, 2.0)
        axes[0, 0].plot([cross], [-1.0], "o", color="C3")
    except ValueError:
        pass
    axes[0, 0].set(xlabel="z", ylabel=r"$w_{\rm eff}(z)$", title="Ecuación de estado")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.25)

    for model, color, label in (("uvhde", "C3", "UV-HDE"), ("lcdm", "C0", r"$\Lambda$CDM")):
        values = medians[model]
        if model == "uvhde":
            om = uv.Om_diagnostic(z)
        else:
            om = np.array(
                [
                    float(values.Om)
                    if zi == 0.0
                    else (lcdm_e2(zi, float(values.Om), float(values.H0)) - 1.0)
                    / ((1.0 + zi) ** 3 - 1.0)
                    for zi in z
                ]
            )
        axes[0, 1].plot(z, om, color=color, lw=2, label=label)
    axes[0, 1].set(xlabel="z", ylabel=r"$Om(z)$", title="Diagnóstico Sahni–Shafieloo–Starobinsky")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.25)

    residual_rows = []
    for tracer, zi, obs_list, _corr in late_data.desi_data:
        if len(obs_list) != 1 or obs_list[0][0] != "DV_rd":
            continue
        _, observed, sigma = obs_list[0]
        row = {"tracer": tracer, "z": zi, "observed": observed, "sigma": sigma}
        for model, color, offset in (("uvhde", "C3", -0.012), ("lcdm", "C0", 0.012)):
            values = medians[model]
            h0, om0, rd = float(values.H0), float(values.Om), float(values.rd)
            if model == "uvhde":
                prediction = uv.D_V(zi) / rd
            else:
                dm = C_KMS / h0 * quad(
                    lambda zp: 1.0 / np.sqrt(lcdm_e2(zp, om0, h0)), 0.0, zi
                )[0]
                dh = C_KMS / (h0 * np.sqrt(lcdm_e2(zi, om0, h0)))
                prediction = (zi * dm**2 * dh) ** (1.0 / 3.0) / rd
            residual = (observed - prediction) / sigma
            row[f"{model}_prediction"] = prediction
            row[f"{model}_residual_sigma"] = residual
            label = "UV-HDE" if model == "uvhde" else "ΛCDM"
            axes[1, 0].plot(zi + offset, residual, "o", color=color, label=f"{label} {tracer}")
        residual_rows.append(row)
    axes[1, 0].axhline(0.0, color="k", lw=1)
    axes[1, 0].axhspan(-1.0, 1.0, color="grey", alpha=0.12, label=r"$\pm1\sigma$")
    axes[1, 0].set(
        xlabel="z",
        ylabel=r"$(D_V/r_d\vert_{\rm obs}-D_V/r_d\vert_{\rm modelo})/\sigma$",
        title="Residuos BAO isotrópicos (BGS y QSO)",
    )
    handles, labels = axes[1, 0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axes[1, 0].legend(unique.values(), unique.keys(), fontsize=7)
    axes[1, 0].grid(alpha=0.25)
    pd.DataFrame(residual_rows).to_csv(run_dir / "bao_dv_residuals.csv", index=False)

    z_hd, z_hel, mb, _dmb, cov, _cinv = late_data.load_pantheon()
    grid = np.arange(0.0, 2.61, 0.005)
    residuals = {}
    for model in ("uvhde", "lcdm"):
        values = medians[model]
        h0 = float(values.H0)
        dm_grid = distance_grid(model, h0, float(values.Om), grid)
        dm = np.interp(z_hd, grid, dm_grid)
        dl = (1.0 + z_hel) * dm
        m_sn = float(medians[model].Msn)
        mu = 5.0 * np.log10(dl) + 25.0 + m_sn
        residuals[model] = mb - mu

    bins = pd.qcut(z_hd, 30, labels=False, duplicates="drop")
    variance = np.diag(cov)
    for model, color, offset in (("uvhde", "C3", -0.006), ("lcdm", "C0", 0.006)):
        centers, means, errors = [], [], []
        for bin_index in np.unique(bins):
            mask = bins == bin_index
            weights = 1.0 / variance[mask]
            centers.append(float(np.mean(z_hd[mask])))
            means.append(float(np.sum(weights * residuals[model][mask]) / np.sum(weights)))
            errors.append(float(np.sqrt(1.0 / np.sum(weights))))
        axes[1, 1].errorbar(
            np.asarray(centers) + offset,
            means,
            yerr=errors,
            fmt="o",
            ms=3,
            lw=0.8,
            color=color,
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
    strength = (
        "débil/indicativa"
        if abs(delta.delta_BIC) < 2.0
        else "positiva"
        if abs(delta.delta_BIC) < 6.0
        else "fuerte"
        if abs(delta.delta_BIC) < 10.0
        else "muy fuerte"
    )
    lines = [
        "# Informe científico final: UV-HDE vs ΛCDM",
        "",
        "## Datos y método",
        "",
        "- Planck 2018 TT/TE/EE, low-l, lowE y lensing mediante clik.",
        "- DESI DR1: 12 observables BAO con correlaciones DM–DH.",
        "- Pantheon+: 1580 SNe con covarianza STAT+SYS completa.",
        "- 31 cronómetros cósmicos.",
        "- Una sola evaluación CAMB por punto; PPF para el cruce w=-1.",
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
        f"Con este conjunto de datos y estos priors, el mínimo favorece a **{direction}** "
        f"con evidencia **{strength}** según |ΔBIC|. Este resultado no se extrapola a otros "
        "datasets ni sustituye las comprobaciones de robustez de la likelihood.",
        "",
        "## Figuras",
        "",
        "- `figures/uvhde_vs_lcdm_corner.png`: H0, Ωm y S8 con GetDist.",
        "- `figures/uvhde_theory_vs_data.png`: w_eff, Om(z), residuos BAO y Pantheon+.",
        "",
        "## Archivos numéricos",
        "",
        "- `posterior_summary.csv`, `convergence_uvhde.csv`, `convergence_lcdm.csv`.",
        "- `global_model_comparison.csv`, `bestfit_key_parameters.csv`.",
        "- `bao_dv_residuals.csv`.",
    ]
    (run_dir / "SCIENTIFIC_REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()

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
