import numpy as np
import pytest

from realdata.desi_dr2 import load_desi_dr2, predict_desi_dr2


def test_official_desi_dr2_measurements_and_full_covariance():
    data = load_desi_dr2()
    covariance = data.covariance_cholesky @ data.covariance_cholesky.T
    lya_dh_index, lya_dm_index = 11, 12
    lya_correlation = covariance[lya_dh_index, lya_dm_index] / np.sqrt(
        covariance[lya_dh_index, lya_dh_index]
        * covariance[lya_dm_index, lya_dm_index]
    )

    assert len(data.values) == 13
    assert data.values[0] == pytest.approx(7.94167639)
    assert data.observables[-2:] == ("DH_over_rs", "DM_over_rs")
    assert lya_correlation == pytest.approx(-0.430638, abs=1e-6)
    assert np.linalg.eigvalsh(covariance).min() > 0.0

    residual = np.linspace(-0.2, 0.2, len(data.values))
    expected = residual @ np.linalg.solve(covariance, residual)
    assert data.chi2(data.values + residual) == pytest.approx(expected)


def test_desi_dr2_theory_vector_respects_release_observable_order():
    data = load_desi_dr2()
    c_kms, rd = 299792.458, 147.0

    class Results:
        def comoving_radial_distance(self, redshifts):
            return 1400.0 * np.asarray(redshifts)

        def h_of_z(self, redshifts):
            return np.full_like(np.asarray(redshifts), 70.0 / c_kms)

    theory = predict_desi_dr2(data, Results(), rd, c_kms)
    d_m = 1400.0 * data.redshifts
    d_h = c_kms / 70.0
    expected = np.array(
        [
            np.cbrt(z * dm**2 * d_h) / rd
            if observable == "DV_over_rs"
            else dm / rd
            if observable == "DM_over_rs"
            else d_h / rd
            for z, dm, observable in zip(data.redshifts, d_m, data.observables)
        ]
    )

    assert np.allclose(theory, expected, rtol=0.0, atol=1e-14)
