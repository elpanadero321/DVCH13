import numpy as np
import pytest

from uvhde_cosmology import (
    E2_cl,
    E2_conserved_family,
    E2_gen,
    dE2_dlnx,
    w_de,
)


OM = 0.315
OR = 9.2e-5
ODE = 1.0 - OM - OR


def test_fixed_root_today_and_z1():
    assert abs(float(E2_cl(0.0, OM, OR, ODE)) - 1.0) < 1e-12
    assert abs(float(E2_cl(1.0, OM, OR, ODE)) - 3.1773085) < 1e-6


@pytest.mark.parametrize("n,beta", [(1 / 3, 1), (0.0, 1.0), (0.7, 2.5)])
def test_general_root_today(n, beta):
    assert abs(float(E2_gen(0.0, OM, OR, ODE, n, beta)) - 1.0) < 1e-12


def test_fixed_root_explicit_implicit_residual():
    z = np.geomspace(1e-13, 1e6, 200)
    e = E2_cl(z, OM, OR, ODE)
    x = 1.0 + z
    A = OR * x**4 + OM * x**3
    B = 2.0 * ODE * x
    P = 1.0 - A
    residual = (e**2 + P * e - (A + B)) / (np.maximum(e**2, 1.0))
    assert np.max(np.abs(residual)) < 1e-12


def test_general_beta_limit():
    z = np.array([0.0, 0.5, 2.0])
    n = 0.4
    beta = 1e-10
    x = 1.0 + z
    A = OR * x**4 + OM * x**3
    C = ODE * x ** (3.0 * n) * (1.0 + beta)
    assert np.allclose(E2_gen(z, OM, OR, ODE, n, beta), A + C, rtol=1e-10, atol=1e-12)
    assert np.allclose(
        E2_gen(z, OM, OR, ODE, n, 0.0),
        A + ODE * x ** (3.0 * n),
        rtol=1e-12,
        atol=1e-12,
    )


def test_derivative_positive():
    z = np.geomspace(1e-12, 1e12, 500)
    e = E2_cl(z, OM, OR, ODE)
    # de/dz follows dE/dlnx/(1+z)
    de_dlnx = dE2_dlnx(z, OM, OR, ODE)
    assert np.all(e > 0.0)
    assert np.all(de_dlnx > 0.0)


def test_w_derivative_matches_numeric_density():
    z = np.array([0.0, 0.2, 0.4, 1.0])
    analytic = w_de(z, OM, OR, ODE)
    numeric = np.empty_like(z)
    for i, zi in enumerate(z):
        step = 1e-6
        x = 1.0 + zi
        xm = 1.0 + (zi - step)
        xp = 1.0 + (zi + step)
        rho_de = lambda zz: 2.0 * (1.0 + zz) / (1.0 + float(E2_cl(zz, OM, OR, ODE)))
        dlnrho = (np.log(rho_de(xp - 1.0)) - np.log(rho_de(xm - 1.0))) / (np.log(xp) - np.log(xm))
        numeric[i] = -1.0 + dlnrho / 3.0
    assert np.max(np.abs(analytic - numeric)) < 1e-6
