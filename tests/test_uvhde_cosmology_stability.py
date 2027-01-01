from decimal import Decimal, localcontext

import numpy as np
import pytest

from uvhde_cosmology import (
    E2_conserved_family,
    UVHDEPlanckCosmology,
    conserved_uvhde_w_from_components,
)


def _decimal_fixed_root(x):
    with localcontext() as context:
        context.prec = 100
        x = Decimal(x)
        omega_m = Decimal("0.3153")
        omega_r = Decimal("0.0000918")
        omega_de = Decimal(1) - omega_m - omega_r
        a = omega_r * x**4 + omega_m * x**3
        b = 2 * omega_de * x
        discriminant = ((1 + a) ** 2 + 4 * b).sqrt()
        return float((a - 1 + discriminant) / 2)


def test_fixed_background_is_normalized_and_matches_implicit_equation():
    cosmo = UVHDEPlanckCosmology()
    z = np.array([-1.0 + 1e-13, -0.9, 0.0, 10.0, 1e31])
    x = 1.0 + z
    e2 = cosmo.E2_classical(z)
    a = cosmo.Omega_r0 * x**4 + cosmo.Omega_m0 * x**3
    b = 2.0 * cosmo.Omega_DE0 * x
    residual = e2 - a - b / (1.0 + e2)

    assert cosmo.E2_classical(0.0) == pytest.approx(1.0, abs=1e-14)
    assert np.all(e2 > 0.0)
    assert np.all(np.abs(residual) / np.maximum(e2, a + b) < 1e-13)


@pytest.mark.parametrize("x", ["1e-13", "1e30"])
def test_fixed_root_matches_high_precision_reference(x):
    z = float(Decimal(x) - 1)
    represented_x = 1.0 + z
    actual = UVHDEPlanckCosmology().E2_classical(z)
    expected = _decimal_fixed_root(repr(represented_x))

    assert abs(actual / expected - 1.0) < 1e-10


@pytest.mark.parametrize("n,beta", [(0.0, 0.0), (0.0, 1.0), (1 / 3, 1.0), (1.0, 3.0)])
def test_conserved_general_family_normalization_and_implicit_root(n, beta):
    omega_m, omega_r = 0.3153, 9.18e-5
    omega_de = 1.0 - omega_m - omega_r
    z = np.array([-0.8, 0.0, 1.0, 1e8])
    x = 1.0 + z
    a = omega_r * x**4 + omega_m * x**3
    c = omega_de * x ** (3.0 * n) * (1.0 + beta)
    e2 = E2_conserved_family(z, omega_m, omega_r, omega_de, n, beta)

    assert e2[1] == pytest.approx(1.0, abs=1e-14)
    assert np.all(e2 > 0.0)
    assert np.all(
        np.abs(e2 - a - c / (1.0 + beta * e2))
        / np.maximum(e2, a + c)
        < 1e-13
    )


def test_general_family_fixed_point_matches_uvhde_background():
    cosmo = UVHDEPlanckCosmology()
    z = np.geomspace(1e-8, 1e10, 100)

    fixed = cosmo.E2_classical(z)
    family = E2_conserved_family(
        z,
        cosmo.Omega_m0,
        cosmo.Omega_r0,
        cosmo.Omega_DE0,
        n=1.0 / 3.0,
        beta=1.0,
    )

    assert np.allclose(fixed, family, rtol=1e-14, atol=0.0)


def test_analytic_equation_of_state_matches_density_derivative():
    cosmo = UVHDEPlanckCosmology()
    z = np.array([-0.8, 0.0, 0.4, 10.0, 1000.0])
    t = np.log1p(z)
    step = 1e-4

    def log_density(log_x):
        return np.log(cosmo.rho_DE_ratio(np.expm1(log_x)))

    derivative = (
        log_density(t - 2.0 * step)
        - 8.0 * log_density(t - step)
        + 8.0 * log_density(t + step)
        - log_density(t + 2.0 * step)
    ) / (12.0 * step)
    w_from_density = -1.0 + derivative / 3.0

    assert np.allclose(cosmo.w_eff(z), w_from_density, rtol=0.0, atol=1e-7)


def test_component_background_reduces_to_analytic_matter_radiation_branch():
    a = np.geomspace(1e-6, 1.0, 4096)
    omega_m, omega_r = 0.3153, 9.18e-5
    density = omega_m / a**3 + omega_r / a**4
    e2, w, omega_de = conserved_uvhde_w_from_components(a, density)
    cosmo = UVHDEPlanckCosmology(
        Omega_m0=omega_m, Omega_r0=omega_r
    )
    z = 1.0 / a - 1.0

    assert omega_de == pytest.approx(1.0 - omega_m - omega_r, abs=1e-14)
    assert np.allclose(e2, cosmo.E2_classical(z), rtol=1e-13, atol=0.0)
    assert np.allclose(w[2:-2], cosmo.w_eff(z[2:-2]), rtol=0.0, atol=1e-4)


def test_expansion_derivative_is_positive_on_both_sides_of_present():
    cosmo = UVHDEPlanckCosmology()
    z = np.concatenate(([-1.0 + 1e-12], np.geomspace(1e-8, 1e31, 128)))

    assert np.all(cosmo.dE2_dz(z) > 0.0)


def test_planck_factor_is_negligible_at_observed_redshifts_and_guards_bounce():
    cosmo = UVHDEPlanckCosmology()
    epsilon = cosmo.eps_Pl
    h2_with_planck = cosmo.H2(np.array([0.0, 10.0, 1100.0]))
    cosmo.eps_Pl = 0.0
    h2_without_planck = cosmo.H2(np.array([0.0, 10.0, 1100.0]))

    assert h2_with_planck[0] == pytest.approx(
        cosmo.H0**2 * (1.0 - epsilon), rel=1e-15
    )
    assert cosmo.H2(0.0) == pytest.approx(cosmo.H0**2)
    assert np.max(np.abs(h2_with_planck / h2_without_planck - 1.0)) < 1e-10
    assert epsilon == pytest.approx(1.65e-123, rel=0.01)
    cosmo.eps_Pl = epsilon
    with pytest.raises(ValueError, match="Planck-bounce boundary"):
        cosmo.H2(2.0 * cosmo.z_bounce)
