"""Finalize the stopped UV-HDE sampling: posteriors, R-1, covmat and best sample.

Read-only with respect to the existing chains. Writes new summary products into
``chains/uvhde_joint_full`` and does not modify checkpoints or chain files.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from getdist import loadMCSamples

ROOT = Path("/mnt/d/DVCH13-1")
RUN = ROOT / "chains" / "uvhde_joint_full"
PREFIX = RUN / "uvhde"
BURN_IN = 0.30
COSMO = ["H0", "Om", "sigma8", "S8", "rd", "ombh2", "omch2", "tau", "ns"]
NON_PARAM = {"weight", "minuslogpost", "minuslogprior"}


def read_table(path: Path) -> pd.DataFrame:
    with path.open() as handle:
        header = handle.readline().lstrip("#").split()
    return pd.read_csv(path, sep=r"\s+", names=header, skiprows=1)


def chain_paths() -> list[Path]:
    paths = [
        path
        for path in RUN.glob("uvhde.*.txt")
        if path.stem.removeprefix("uvhde.").isdigit()
    ]
    return sorted(paths, key=lambda path: int(path.stem.rsplit(".", 1)[1]))


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights) - 0.5 * weights
    cumulative /= np.sum(weights)
    return float(np.interp(q, cumulative, values))


def rhat_minus_one(frames: list[pd.DataFrame], name: str) -> tuple[float, float]:
    arrays = []
    for frame in frames:
        start = int(np.floor(BURN_IN * len(frame)))
        arrays.append(frame[name].to_numpy(dtype=float)[start:])
    n = min(len(array) for array in arrays)
    array = np.asarray([chain[:n] for chain in arrays]).T
    means = array.mean(axis=0)
    within = array.var(axis=0, ddof=1).mean()
    between = n * means.var(ddof=1)
    rhat = float(np.sqrt(((n - 1.0) * within + between) / (n * within)))
    return rhat - 1.0, rhat


def main() -> None:
    paths = chain_paths()
    if len(paths) != 4:
        raise RuntimeError(f"Expected 4 UV-HDE chains, found {len(paths)}")
    frames = [read_table(path) for path in paths]
    header = list(frames[0].columns)
    sampled = header[2:36]
    print("chains", [path.name for path in paths])
    print("accepted", [len(frame) for frame in frames], "total", sum(map(len, frames)))
    print("sampled", len(sampled), sampled[0], "->", sampled[-1])

    rhat_rows = []
    for name in COSMO:
        r_minus_1, rhat = rhat_minus_one(frames, name)
        rhat_rows.append({"parameter": name, "Rminus1": r_minus_1, "Rhat": rhat})
    rhat_frame = pd.DataFrame(rhat_rows).sort_values("Rminus1", ascending=False)
    rhat_frame.to_csv(RUN / "convergence_uvhde_final.csv", index=False)
    print("\nR-1 individual (30% burn-in):")
    print(rhat_frame.to_string(index=False))

    best = None
    for path, frame in zip(paths, frames):
        index = frame["chi2_total"].idxmin()
        row = frame.loc[index]
        value = float(row["chi2_total"])
        if best is None or value < best[0]:
            best = (value, path.name, int(index), row)
    best_value, best_chain, best_index, best_row = best
    best_sample = {
        "sampled": {name: float(best_row[name]) for name in sampled},
        "chi2_total": float(best_row["chi2_total"]),
        "chi2_planck": float(best_row["chi2_planck"]),
        "chi2_late": float(best_row["chi2_late"]),
        "chain": best_chain,
        "row_index": best_index,
    }
    (RUN / "uvhde_best_sample.yaml").write_text(
        yaml.safe_dump(best_sample, sort_keys=False)
    )
    pd.DataFrame(
        [{"parameter": name, "value": float(best_row[name])} for name in sampled]
        + [
            {"parameter": "chi2_total", "value": float(best_row["chi2_total"])},
            {"parameter": "chi2_planck", "value": float(best_row["chi2_planck"])},
            {"parameter": "chi2_late", "value": float(best_row["chi2_late"])},
        ]
    ).to_csv(RUN / "uvhde_best_sample.csv", index=False)
    print(
        f"\nbest sample: chi2_total={best_value:.6f} "
        f"chi2_planck={float(best_row['chi2_planck']):.4f} "
        f"chi2_late={float(best_row['chi2_late']):.4f} "
        f"({best_chain} row {best_index})"
    )

    samples = loadMCSamples(str(PREFIX), settings={"ignore_rows": BURN_IN})
    names = samples.paramNames.list()
    missing = [name for name in COSMO if name not in names]
    if missing:
        raise RuntimeError(f"GetDist missing parameters: {missing}")
    weights = np.asarray(samples.weights, dtype=float)
    rows = []
    for name in names:
        if name in NON_PARAM or name.startswith(("minuslogprior__", "chi2")):
            continue
        index = names.index(name)
        values = np.asarray(samples.samples[:, index], dtype=float)
        mean = float(np.average(values, weights=weights))
        std = float(np.sqrt(np.average((values - mean) ** 2, weights=weights)))
        rows.append(
            {
                "model": "uvhde",
                "parameter": name,
                "mean": mean,
                "std_1sigma": std,
                "q16": weighted_quantile(values, weights, 0.16),
                "median": weighted_quantile(values, weights, 0.50),
                "q84": weighted_quantile(values, weights, 0.84),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(RUN / "posterior_summary_uvhde_final.csv", index=False)
    summary[summary.parameter.isin(COSMO)].to_csv(
        RUN / "posterior_summary_uvhde_key.csv", index=False
    )
    print("\nPosterior (key parameters):")
    print(summary[summary.parameter.isin(COSMO)].to_string(index=False))

    missing_sampled = [name for name in sampled if name not in names]
    if missing_sampled:
        raise RuntimeError(f"Covmat parameters missing in GetDist: {missing_sampled}")
    covariance = np.asarray(samples.cov(), dtype=float)
    if covariance.shape[0] != len(names):
        raise RuntimeError(
            f"Unexpected covariance shape {covariance.shape} for {len(names)} names"
        )
    index = [names.index(name) for name in sampled]
    sampled_cov = covariance[np.ix_(index, index)]
    cov_path = RUN / "uvhde_final.covmat"
    with cov_path.open("w") as handle:
        handle.write("# " + " ".join(sampled) + "\n")
        for row in sampled_cov:
            handle.write(" ".join(f"{value:.18e}" for value in row) + "\n")
    print(f"\nwrote {cov_path} with {sampled_cov.shape[0]} parameters")

    report = {
        "chains": [path.name for path in paths],
        "accepted_per_chain": [len(frame) for frame in frames],
        "accepted_total": int(sum(map(len, frames))),
        "burn_in_fraction": BURN_IN,
        "rminus1_cosmological": rhat_rows,
        "best_sample": {
            "chi2_total": best_sample["chi2_total"],
            "chi2_planck": best_sample["chi2_planck"],
            "chi2_late": best_sample["chi2_late"],
            "chain": best_chain,
            "row_index": best_index,
        },
        "covmat": str(cov_path),
    }
    (RUN / "uvhde_final_stats.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {RUN / 'uvhde_final_stats.json'}")


if __name__ == "__main__":
    main()
