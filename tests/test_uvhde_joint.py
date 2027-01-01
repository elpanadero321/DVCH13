import numpy as np

from uvhde_joint_likelihood import OMEGA_R0_FIDUCIAL, H0_FIDUCIAL
from uvhde_joint_results import (
    independent_diagnostics,
    lcdm_e2,
    radiation_at,
    weighted_quantile,
)


def test_radiation_density_scaling_and_lcdm_normalization():
    assert radiation_at(H0_FIDUCIAL) == OMEGA_R0_FIDUCIAL
    assert np.isclose(radiation_at(2.0 * H0_FIDUCIAL), OMEGA_R0_FIDUCIAL / 4.0)
    assert np.isclose(lcdm_e2(0.0, 0.3153, H0_FIDUCIAL), 1.0)


def test_weighted_quantile_uniform_weights():
    values = np.array([4.0, 1.0, 3.0, 2.0])
    weights = np.ones_like(values)
    assert np.isclose(weighted_quantile(values, weights, 0.5), 2.5)
    assert np.isclose(weighted_quantile(values, weights, 0.0), 1.0)
    assert np.isclose(weighted_quantile(values, weights, 1.0), 4.0)


def test_independent_rhat_and_ess_on_ar1_chains():
    rng = np.random.default_rng(7301)
    n_steps, n_chains = 4000, 4
    chains = np.empty((n_steps, n_chains, 2))
    innovation = np.array([0.5, 0.01]) * np.sqrt(1.0 - 0.5**2)
    for chain in range(n_chains):
        for step in range(1, n_steps):
            chains[step, chain] = (
                0.5 * chains[step - 1, chain]
                + rng.normal(size=2) * innovation
            )
    frames = []
    import pandas as pd

    for chain in range(n_chains):
        frames.append(
            pd.DataFrame(
                {
                    "weight": np.ones(n_steps, dtype=int),
                    "H0": 67.0 + chains[:, chain, 0],
                    "Om": 0.315 + chains[:, chain, 1],
                    "minuslogpost": np.zeros(n_steps),
                }
            )
        )
    result = independent_diagnostics(frames).set_index("parameter")
    assert np.all(result.Rhat_independent < 1.02)
    assert np.all(result.ESS > 100.0)
