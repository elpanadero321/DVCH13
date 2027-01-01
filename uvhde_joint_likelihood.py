"""Joint Planck + DESI DR2 + Pantheon+ + CC likelihood for two backgrounds.

A single CAMB evaluation supplies the CMB spectra, derived parameters and all
late-time distances. The fixed beta=1 conserved-fluid model (the legacy
``uvhde`` tag) builds its background using separately conserved baryon/CDM,
photon, and CAMB neutrino densities, then uses CAMB PPF dark-energy
perturbations across w = -1.
"""
from __future__ import annotations

import os

import numpy as np

from alpha_cobaya_planck import AlphaPlanckLikelihood
import dvch_vs_lcdm_real as late_data
from realdata import desi_dr2
from uvhde_cosmology import conserved_uvhde_w_from_components

C_KMS = 299792.458
H0_FIDUCIAL = 67.36
# Retained for legacy summary utilities; the joint likelihood uses CAMB components.
OMEGA_R0_FIDUCIAL = 9.18e-5
CAMB_NEUTRINO_SETTINGS = {
    "mnu": 0.06,
    "nnu": 3.046,
    "num_massive_neutrinos": 1,
}
BACKGROUND_SCALE_FACTORS = np.geomspace(1.0e-6, 1.0, 4096)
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
        self._desi_dr2: desi_dr2.DESIDR2Data | None = None
        self._neutrino_density_template: np.ndarray | None = None
        self._reference_background: dict[str, np.ndarray | float] | None = None

    def initialize(self) -> None:
        super().initialize()
        self._desi_dr2 = desi_dr2.load_desi_dr2()
        if self.model == "uvhde":
            self._neutrino_density_template = self._build_neutrino_density_template()
        self._sne = late_data.load_pantheon()

    def _build_neutrino_density_template(self) -> np.ndarray:
        """Build the fixed CAMB photon/neutrino density history per critical density."""
        params = self._camb.set_params(
            H0=H0_FIDUCIAL,
            ombh2=0.02237,
            omch2=0.12,
            tau=0.054,
            As=2.1e-9,
            ns=0.965,
            lmax=2,
            **CAMB_NEUTRINO_SETTINGS,
        )
        background = self._camb.get_background(params)
        densities = background.get_background_densities(
            BACKGROUND_SCALE_FACTORS,
            vars=["photon", "neutrino", "nu"],
            format="dict",
        )
        critical_density_today = background.get_background_densities(
            [1.0], vars=["tot"], format="dict"
        )["tot"][0]
        scale = BACKGROUND_SCALE_FACTORS**4 * critical_density_today
        template = sum(densities.values()) / scale
        if not np.all(np.isfinite(template)) or np.any(template < 0.0):
            raise ValueError("CAMB returned invalid photon/neutrino density history")
        return template

    def params_for(
        self,
        H0: float,
        ombh2: float,
        omch2: float,
        tau: float,
        ln10As: float,
        ns: float,
        accuracy_boost: float = 1.0,
        l_sample_boost: float = 1.0,
        l_accuracy_boost: float = 1.0,
        kmax_boost: float = 1.0,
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
            **CAMB_NEUTRINO_SETTINGS,
        )
        params.Accuracy.AccuracyBoost = float(accuracy_boost)
        params.Accuracy.lSampleBoost = float(l_sample_boost)
        params.Accuracy.lAccuracyBoost = float(l_accuracy_boost)
        params.Accuracy.KmaxBoost = float(kmax_boost)
        params.WantTransfer = True
        self._reference_background = None
        if self.model == "uvhde":
            if self._neutrino_density_template is None:
                raise RuntimeError("Initialize the likelihood before building CAMB parameters")
            a = BACKGROUND_SCALE_FACTORS
            x = 1.0 / a
            omega_cb0 = (ombh2 + omch2) / (H0 / 100.0) ** 2
            neutrino_scale = (H0_FIDUCIAL / H0) ** 2
            non_de_density = omega_cb0 * x**3 + (
                self._neutrino_density_template * neutrino_scale
            )
            e2, w, omega_de0 = conserved_uvhde_w_from_components(
                a, non_de_density
            )
            if not np.all(np.isfinite(w)):
                raise ValueError("Non-finite UV-HDE equation-of-state table")
            params.set_dark_energy_w_a(a, w, dark_energy_model="ppf")
            self._reference_background = {
                "a": a.copy(),
                "e2": e2,
                "w": w,
                "omega_cb0": omega_cb0,
                "omega_de0": omega_de0,
                "omega_r0": float(
                    self._neutrino_density_template[-1]
                    * neutrino_scale
                    - (params.omnuh2 / (H0 / 100.0) ** 2)
                ),
            }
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
        """CC + full-covariance DESI DR2 + Pantheon+ chi-squared."""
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

        if self._desi_dr2 is None:
            raise RuntimeError("Initialize the likelihood before evaluating DESI DR2")
        theory = desi_dr2.predict_desi_dr2(
            self._desi_dr2, results, rd, c_kms=C_KMS
        )
        chi2_bao = self._desi_dr2.chi2(theory)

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
        accuracy_boost: float = 1.0,
        l_sample_boost: float = 1.0,
        l_accuracy_boost: float = 1.0,
        kmax_boost: float = 1.0,
        **nuisance: float,
    ):
        """Return joint log-likelihood and derived quantities for Cobaya."""
        params = self.params_for(
            H0,
            ombh2,
            omch2,
            tau,
            ln10As,
            ns,
            accuracy_boost=accuracy_boost,
            l_sample_boost=l_sample_boost,
            l_accuracy_boost=l_accuracy_boost,
            kmax_boost=kmax_boost,
        )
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
