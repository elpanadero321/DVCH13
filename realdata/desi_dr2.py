"""Official DESI DR2 all-tracer Gaussian BAO measurements and covariance.

Files are from https://github.com/CobayaSampler/bao_data/tree/master/desi_bao_dr2
and match Cobaya's ``bao.desi_dr2`` all-tracer likelihood.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data" / "desi_bao_dr2"
MEASUREMENTS_FILE = DATA_DIR / "desi_gaussian_bao_ALL_GCcomb_mean.txt"
COVARIANCE_FILE = DATA_DIR / "desi_gaussian_bao_ALL_GCcomb_cov.txt"
VALID_OBSERVABLES = {"DV_over_rs", "DM_over_rs", "DH_over_rs"}


@dataclass(frozen=True)
class DESIDR2Data:
    redshifts: np.ndarray
    observables: tuple[str, ...]
    values: np.ndarray
    covariance_cholesky: np.ndarray

    def chi2(self, theory: np.ndarray) -> float:
        theory = np.asarray(theory, dtype=float)
        if theory.shape != self.values.shape or np.any(~np.isfinite(theory)):
            raise ValueError("DESI DR2 theory vector has an invalid shape or non-finite values")
        whitened = np.linalg.solve(self.covariance_cholesky, theory - self.values)
        return float(whitened @ whitened)


def predict_desi_dr2(
    data: DESIDR2Data, results, rd: float, c_kms: float = 299792.458
) -> np.ndarray:
    """Build the official data-ordered BAO theory vector from CAMB results."""
    if not np.isfinite(rd) or rd <= 0.0:
        raise ValueError("The sound horizon must be finite and positive")
    d_m = np.asarray(results.comoving_radial_distance(data.redshifts), dtype=float)
    h_kms = np.asarray(results.h_of_z(data.redshifts), dtype=float) * c_kms
    if (
        d_m.shape != data.redshifts.shape
        or h_kms.shape != data.redshifts.shape
        or np.any(~np.isfinite(d_m))
        or np.any(~np.isfinite(h_kms))
        or np.any(d_m <= 0.0)
        or np.any(h_kms <= 0.0)
    ):
        raise ValueError("CAMB returned invalid distances for DESI DR2 redshifts")
    d_h = c_kms / h_kms

    theory = np.empty_like(data.values)
    for index, observable in enumerate(data.observables):
        if observable == "DM_over_rs":
            theory[index] = d_m[index] / rd
        elif observable == "DH_over_rs":
            theory[index] = d_h[index] / rd
        else:
            theory[index] = np.cbrt(
                data.redshifts[index] * d_m[index] ** 2 * d_h[index]
            ) / rd
    return theory


def load_desi_dr2() -> DESIDR2Data:
    """Load CobayaSampler/bao_data's official DESI DR2 ALL_GCcomb release."""
    rows = [
        line.split()
        for line in MEASUREMENTS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not rows or any(len(row) != 3 for row in rows):
        raise ValueError(f"Malformed DESI DR2 measurements file: {MEASUREMENTS_FILE}")

    redshifts = np.array([float(row[0]) for row in rows])
    values = np.array([float(row[1]) for row in rows])
    observables = tuple(row[2] for row in rows)
    covariance = np.loadtxt(COVARIANCE_FILE, dtype=float)
    if (
        covariance.shape != (len(rows), len(rows))
        or np.any(~np.isfinite(redshifts))
        or np.any(redshifts <= 0.0)
        or np.any(~np.isfinite(values))
        or any(observable not in VALID_OBSERVABLES for observable in observables)
        or not np.allclose(covariance, covariance.T, rtol=0.0, atol=1e-12)
    ):
        raise ValueError("DESI DR2 measurements and covariance are inconsistent")
    try:
        covariance_cholesky = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as error:
        raise ValueError("DESI DR2 covariance is not positive definite") from error

    return DESIDR2Data(
        redshifts=redshifts,
        observables=observables,
        values=values,
        covariance_cholesky=covariance_cholesky,
    )
