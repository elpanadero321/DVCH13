"""Joint Planck + DESI DR1 + Pantheon+ + CC likelihood for UV-HDE and LCDM.

A single CAMB evaluation supplies the CMB spectra, derived parameters and all
late-time distances. UV-HDE uses its exact algebraic background to build w(a)
and CAMB's PPF dark-energy perturbations, which are valid across w = -1.
"""
from __future__ import annotations

import os

import numpy as np

from alpha_cobaya_planck import AlphaPlanckLikelihood
import dvch_vs_lcdm_real as late_data
from uvhde_cosmology import UVHDEPlanckCosmology

C_KMS = 299792.458
H0_FIDUCIAL = 67.36
OMEGA_R0_FIDUCIAL = 9.18e-5
BASE_NAMES = ("H0", "ombh2", "omch2", "tau", "ln10As", "ns", "Msn")
DERIVED_NAMES = (
    "Om",
    "sigma8",
    "S8",
    "rd",
    "chi2_planck",
    "chi2_cc",
    "chi2_bao",
    "chi2_sne",
    "chi2_late",
    "chi2_total",
)


class UVHDEJointLikelihood(AlphaPlanckLikelihood):
    """Evaluate one model, either ``uvhde`` or ``lcdm``, on one shared data stack."""

    def __init__(self, model: str = "uvhde") -> None:
        if model not in {"uvhde", "lcdm"}:
            raise ValueError("model must be 'uvhde' or 'lcdm'")
        self.model = model
        self._reference_cosmo: UVHDEPlanckCosmology | None = None
        self._reference_density_fractions: tuple[float, float] | None = None

    def initialize(self) -> None:
        super().initialize()
        self._sne = late_data.load_pantheon()

    @staticmethod
    def density_fractions(params, ombh2: float, omch2: float) -> tuple[float, float]:
        """Return total matter and radiation fractions consistent with CAMB."""
        h = float(params.h)
        omega_m = float(params.omegam)
        # Fixed physical radiation density; Omega_r0 scales with h^-2.
        omega_r = OMEGA_R0_FIDUCIAL * (H0_FIDUCIAL / (100.0 * h)) ** 2
        if not (0.0 < omega_m < 1.0 and 0.0 < omega_r < 1.0 - omega_m):
            raise ValueError(
                f"Unphysical density fractions: Omega_m={omega_m}, Omega_r={omega_r}"
            )
        return omega_m, omega_r

    def params_for(
        self,
        H0: float,
        ombh2: float,
        omch2: float,
        tau: float,
        ln10As: float,
        ns: float,
    ):
        """Build CAMB parameters, adding the exact UV-HDE w(a) when requested."""
        camb = self._camb
        params = camb.set_params(
            H0=H0,
            ombh2=ombh2,
            omch2=omch2,
            tau=tau,
            As=float(np.exp(ln10As) / 1.0e10),
            ns=ns,
            lmax=2508,
            lens_potential_accuracy=1,
            WantTensors=False,
            DoLensing=True,
        )
        params.WantTransfer = True
        self._reference_cosmo = None
        self._reference_density_fractions = None
        if self.model == "uvhde":
            omega_m, omega_r = self.density_fractions(params, ombh2, omch2)
            cosmo = UVHDEPlanckCosmology(
                H0=H0, Omega_m0=omega_m, Omega_r0=omega_r
            )
            a = np.geomspace(1.0e-6, 1.0, 2000)
            w = np.asarray(cosmo.w_eff(1.0 / a - 1.0), dtype=float)
            if not np.all(np.isfinite(w)):
                raise ValueError("Non-finite UV-HDE equation-of-state table")
            params.set_dark_energy_w_a(a, w, dark_energy_model="ppf")
            self._reference_cosmo = cosmo
            self._reference_density_fractions = (omega_m, omega_r)
        return params

    def planck_logp_from_results(self, results, nuisance: dict) -> float:
        """Evaluate all configured Planck clik components from computed spectra."""
        params = results.Params
        spectra = results.get_cmb_power_spectra(
            params, lmax=2508, CMB_unit="muK", raw_cl=True
        )["lensed_scalar"]
        lens = results.get_lens_potential_cls(lmax=2500, raw_cl=True)
        total = 0.0
        for component_index, component in enumerate(self._components):
            lmax = tuple(int(x) for x in component.lmax)
            spectra_by_name = {
                "tt": spectra[:, 0],
                "ee": spectra[:, 1],
                "bb": spectra[:, 2],
                "te": spectra[:, 3],
                "tb": np.zeros(spectra.shape[0]),
                "eb": np.zeros(spectra.shape[0]),
                "pp": lens[:, 0],
            }
            names = (
                ("pp", "tt", "ee", "bb", "te", "tb", "eb")
                if len(lmax) > 6
                else ("tt", "ee", "bb", "te", "tb", "eb")
            )
            blocks = [
                spectra_by_name[name][: max_l + 1]
                for name, max_l in zip(names, lmax)
                if max_l >= 0
            ]
            expected_names = tuple(component.extra_parameter_names)
            if expected_names:
                check = (
                    self._check_vectors[component_index]
                    if component_index < len(self._check_vectors)
                    else None
                )
                nuisance_values = np.asarray(
                    [
                        nuisance.get(
                            name,
                            (
                                float(check[-len(expected_names) + index])
                                if check is not None
                                else 1.0
                            ),
                        )
                        for index, name in enumerate(expected_names)
                    ]
                )
                blocks.append(nuisance_values)
            vector = np.concatenate(blocks)
            if not np.all(np.isfinite(vector)):
                return -np.inf
            total += float(np.asarray(component(vector))[0])
        return total

    def late_chi2(self, results, rd: float, Msn: float) -> dict[str, float]:
        """CC + correlated DESI DR1 + full-covariance Pantheon+ chi-squared."""
        cc_z = late_data.cc_data[:, 0]
        cc_h = np.asarray(results.h_of_z(cc_z), dtype=float) * C_KMS
        chi2_cc = float(
            np.sum(
                (
                    (cc_h - late_data.cc_data[:, 1])
                    / late_data.cc_data[:, 2]
                )
                ** 2
            )
        )

        chi2_bao = 0.0
        for _tracer, z, obs_list, corr in late_data.desi_data:
            z = float(z)
            d_m = float(results.comoving_radial_distance(np.array([z]))[0])
            h_kms = float(results.h_of_z(np.array([z]))[0]) * C_KMS
            d_h = C_KMS / h_kms
            if len(obs_list) == 2:
                theory = np.array([d_m / rd, d_h / rd])
                observed = np.array([obs_list[0][1], obs_list[1][1]])
                sigma_m, sigma_h = obs_list[0][2], obs_list[1][2]
                determinant = sigma_m**2 * sigma_h**2 * (1.0 - corr**2)
                inverse_cov = np.array(
                    [
                        [sigma_h**2, -corr * sigma_m * sigma_h],
                        [-corr * sigma_m * sigma_h, sigma_m**2],
                    ]
                ) / determinant
                residual = theory - observed
                chi2_bao += float(residual @ inverse_cov @ residual)
            else:
                d_v = (z * d_m**2 * d_h) ** (1.0 / 3.0)
                _, observed, sigma = obs_list[0]
                chi2_bao += ((d_v / rd - observed) / sigma) ** 2

        z_hd, z_hel, mb, _dmb, _cov, cinv = self._sne
        d_m_sne = np.asarray(results.comoving_radial_distance(z_hd), dtype=float)
        d_l = (1.0 + z_hel) * d_m_sne
        if np.any(d_l <= 0.0) or not np.all(np.isfinite(d_l)):
            raise ValueError("Non-physical Pantheon+ luminosity distance")
        mu = 5.0 * np.log10(d_l) + 25.0 + Msn
        residual = mb - mu
        chi2_sne = float(residual @ cinv @ residual)
        return {
            "chi2_cc": chi2_cc,
            "chi2_bao": chi2_bao,
            "chi2_sne": chi2_sne,
            "chi2_late": chi2_cc + chi2_bao + chi2_sne,
        }

    def evaluate(
        self,
        H0: float,
        ombh2: float,
        omch2: float,
        tau: float,
        ln10As: float,
        ns: float,
        Msn: float,
        **nuisance: float,
    ):
        """Return joint log-likelihood and derived quantities for Cobaya."""
        params = self.params_for(H0, ombh2, omch2, tau, ln10As, ns)
        results = self._camb.get_results(params)
        planck_logp = self.planck_logp_from_results(results, nuisance)
        if not np.isfinite(planck_logp):
            return -np.inf, {}

        camb_derived = results.get_derived_params()
        rd = float(camb_derived["rdrag"])
        sigma8 = float(results.get_sigma8_0())
        omega_m = float(
            camb_derived.get(
                "omegam",
                (ombh2 + omch2 + float(params.omnuh2)) / (H0 / 100.0) ** 2,
            )
        )
        late = self.late_chi2(results, rd, Msn)
        chi2_planck = -2.0 * planck_logp
        derived = {
            "Om": omega_m,
            "sigma8": sigma8,
            "S8": sigma8 * np.sqrt(omega_m / 0.3),
            "rd": rd,
            "chi2_planck": chi2_planck,
            **late,
            "chi2_total": chi2_planck + late["chi2_late"],
        }
        logp = planck_logp - 0.5 * late["chi2_late"]
        if not np.isfinite(logp):
            return -np.inf, {}
        return logp, derived


_INSTANCE: UVHDEJointLikelihood | None = None


def joint_loglike(H0, ombh2, omch2, tau, ln10As, ns, Msn, **nuisance):
    """Cobaya external-likelihood entry point for one initialized model."""
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = UVHDEJointLikelihood(os.environ.get("UVHDE_MODEL", "uvhde"))
        _INSTANCE.initialize()
    return _INSTANCE.evaluate(
        H0, ombh2, omch2, tau, ln10As, ns, Msn, **nuisance
    )
