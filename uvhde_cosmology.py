import numpy as np
from scipy.integrate import quad, solve_ivp


def E2_cl(z, Om0, Or0, Ode0):
    """Stable closed-form root for the fixed n=1/3, beta=1 branch."""
    z_arr = np.asarray(z, dtype=np.float64)
    x = 1.0 + z_arr
    A = Or0 * x**4 + Om0 * x**3
    B = 2.0 * Ode0 * x
    D = np.sqrt((1.0 + A) ** 2 + 4.0 * B)
    if np.ndim(z_arr) == 0:
        if float(A) >= 1.0:
            return float(0.5 * ((A - 1.0) + D))
        return float(2.0 * (A + B) / (1.0 - A + D))
    fixed = np.empty_like(A)
    high = A >= 1.0
    fixed[high] = 0.5 * ((A[high] - 1.0) + D[high])
    fixed[~high] = 2.0 * (A[~high] + B[~high]) / (
        1.0 - A[~high] + D[~high]
    )
    return float(fixed) if np.ndim(z_arr) == 0 else fixed


def E2_gen(z, Om0, Or0, Ol0, n, beta):
    """Stable closed-form general conserved-family root."""
    if beta < 1e-8:
        x = 1.0 + np.asarray(z, dtype=np.float64)
        A = Or0 * x**4 + Om0 * x**3
        C = Ol0 * x ** (3.0 * n)
        return A + C
    return E2_conserved_family(z, Om0, Or0, Ol0, n, beta)


def dE2_dlnx(z, Om0, Or0, Ode0):
    x = 1.0 + np.asarray(z, dtype=np.float64)
    A = Or0 * x**4 + Om0 * x**3
    B = 2.0 * Ode0 * x
    Ap = 4.0 * Or0 * x**4 + 3.0 * Om0 * x**3
    e = E2_cl(z, Om0, Or0, Ode0)
    return (Ap + B / (1.0 + e)) / (1.0 + B / (1.0 + e) ** 2)


def w_de(z, Om0, Or0, Ode0):
    e = E2_cl(z, Om0, Or0, Ode0)
    dlnrho = 1.0 - dE2_dlnx(z, Om0, Or0, Ode0) / (1.0 + e)
    return -1.0 + dlnrho / 3.0


def E2_conserved_family(z, Omega_m0, Omega_r0, Omega_DE0, n, beta):
    """Solve the no-exchange closure with standard matter conservation.

    This parameterized background assumes rho_m proportional to (1+z)^3.
    It is not the interacting DVCH closure, where rho_m evolves through Q.
    """
    z_arr = np.asarray(z, dtype=np.float64)
    values = (Omega_m0, Omega_r0, Omega_DE0, n, beta)
    if not np.all(np.isfinite(values)):
        raise ValueError("Cosmological parameters must be finite")
    if np.any(~np.isfinite(z_arr)) or np.any(1.0 + z_arr <= 0.0):
        raise ValueError("Redshift must be finite and greater than -1")
    if Omega_m0 <= 0.0 or Omega_r0 < 0.0 or Omega_DE0 <= 0.0:
        raise ValueError("Density fractions must define a positive flat background")
    if not 0.0 <= n <= 1.0:
        raise ValueError("n must be in [0, 1]")
    if beta < 0.0:
        raise ValueError("beta must be non-negative")

    x = 1.0 + z_arr
    A = Omega_r0 * x**4 + Omega_m0 * x**3
    C = Omega_DE0 * x ** (3.0 * n) * (1.0 + beta)
    if beta == 0.0:
        result = A + C
    else:
        P = 1.0 - A * beta
        D = np.hypot(P, 2.0 * np.sqrt(beta * (A + C)))
        flat_P = np.atleast_1d(P).reshape(-1)
        flat_A_C = np.atleast_1d(A + C).reshape(-1)
        flat_D = np.atleast_1d(D).reshape(-1)
        flat_result = np.empty_like(flat_P)
        rationalized = flat_P >= 0.0
        flat_result[rationalized] = (
            2.0 * flat_A_C[rationalized]
            / (flat_P[rationalized] + flat_D[rationalized])
        )
        flat_result[~rationalized] = (
            flat_D[~rationalized] - flat_P[~rationalized]
        ) / (2.0 * beta)
        result = flat_result.reshape(np.shape(A))
    return float(result) if z_arr.ndim == 0 else result


def conserved_uvhde_w_from_components(a, non_de_density):
    """Return E^2, w_DE, and Omega_DE0 for a tabulated non-DE background.

    ``non_de_density`` is the total non-dark-energy density in units of today's
    critical density, sampled on an ascending scale-factor grid ending at a=1.
    """
    scale_factor = np.asarray(a, dtype=np.float64)
    density = np.asarray(non_de_density, dtype=np.float64)
    if (
        scale_factor.ndim != 1
        or density.shape != scale_factor.shape
        or scale_factor.size < 3
        or np.any(~np.isfinite(scale_factor))
        or np.any(~np.isfinite(density))
        or np.any(scale_factor <= 0.0)
        or np.any(np.diff(scale_factor) <= 0.0)
        or not np.isclose(scale_factor[-1], 1.0, rtol=0.0, atol=1e-12)
        or np.any(density < 0.0)
    ):
        raise ValueError("Expected finite component densities on an ascending a-grid ending at one")

    omega_de0 = 1.0 - density[-1]
    if omega_de0 <= 0.0:
        raise ValueError("The present dark-energy density must be positive")

    x = 1.0 / scale_factor
    b = 2.0 * omega_de0 * x
    p = 1.0 - density
    discriminant = np.hypot(p, 2.0 * np.sqrt(density + b))
    e2 = np.empty_like(density)
    rationalized = p >= 0.0
    e2[rationalized] = (
        2.0 * (density[rationalized] + b[rationalized])
        / (p[rationalized] + discriminant[rationalized])
    )
    e2[~rationalized] = (
        discriminant[~rationalized] - p[~rationalized]
    ) / 2.0

    d_density_dlnx = np.gradient(density, np.log(x), edge_order=2)
    d_e2_dlnx = (
        d_density_dlnx + b / (1.0 + e2)
    ) / (1.0 + b / (1.0 + e2) ** 2)
    dlnrho = 1.0 - d_e2_dlnx / (1.0 + e2)
    w = -1.0 + dlnrho / 3.0
    return e2, w, omega_de0


class UVHDEPlanckCosmology:
    """
    Formulación cosmológica definitiva UV-HDE + Límite de Planck:
    - Sin intercambio materia-energía oscura (Q_int = 0); w_DE(z) es efectiva.
    - Cero parámetros extra en la especialización fija (Delta k = 0).
    - Solución algebraica exacta y rebote cuántico primordial acotado por rho_Pl.
    """

    def __init__(self, H0=67.36, Omega_m0=0.3153, Omega_r0=9.18e-5, rd=147.09):
        self.H0 = float(H0)
        self.Omega_m0 = float(Omega_m0)
        self.Omega_r0 = float(Omega_r0)
        self.Omega_DE0 = 1.0 - self.Omega_m0 - self.Omega_r0
        self.rd = float(rd)
        if not np.all(np.isfinite((self.H0, self.Omega_m0, self.Omega_r0, self.rd))):
            raise ValueError("Cosmological parameters must be finite")
        if (
            self.H0 <= 0.0
            or self.Omega_m0 <= 0.0
            or self.Omega_r0 < 0.0
            or self.Omega_DE0 <= 0.0
            or self.rd <= 0.0
        ):
            raise ValueError("Parameters must define a positive flat cosmology")

        # Constantes físicas SI (CODATA)
        self.G = 6.67430e-11
        self.c = 299792458.0
        self.c_kms = self.c / 1000.0
        self.hbar = 1.054571817e-34
        self.k_B = 1.380649e-23

        # Escala de Planck, saturación y rebote cuántico primordial
        self.rho_Pl = self.c**5 / (self.hbar * self.G**2)
        H0_si = self.H0 * 1000.0 / 3.085677581491367e22
        self.rho_crit0 = 3.0 * (H0_si**2) / (8.0 * np.pi * self.G)
        self.eps_Pl = self.rho_crit0 / self.rho_Pl
        self.a_min = (self.Omega_r0 * self.eps_Pl) ** 0.25
        self.z_bounce = 1.0 / self.a_min - 1.0

    def E2_classical(self, z):
        """Stable algebraic E_cl^2 for fixed n=1/3, beta=1."""
        return E2_conserved_family(
            z, self.Omega_m0, self.Omega_r0, self.Omega_DE0, n=1.0 / 3.0, beta=1.0
        )

    def H2(self, z):
        """Ecuación de Friedmann completa con límite cuántico de Planck."""
        e2 = self.E2_classical(z)
        planck_fraction = self.eps_Pl * e2
        if np.any(~np.isfinite(planck_fraction)) or np.any(planck_fraction >= 1.0):
            raise ValueError("Redshift is at or beyond the Planck-bounce boundary")
        return (self.H0**2) * e2 * (1.0 - planck_fraction)

    def H(self, z):
        """Parámetro de Hubble H(z) en km/s/Mpc."""
        return np.sqrt(self.H2(z))

    def dE2_dlnx(self, z):
        """Analytic derivative d(E_cl^2)/d ln(1+z)."""
        zp1 = 1.0 + np.asarray(z, dtype=np.float64)
        e2 = self.E2_classical(z)
        B = 2.0 * self.Omega_DE0 * zp1
        A_prime = (
            4.0 * self.Omega_r0 * zp1**4
            + 3.0 * self.Omega_m0 * zp1**3
        )
        return (A_prime + B / (1.0 + e2)) / (
            1.0 + B / (1.0 + e2) ** 2
        )

    def dE2_dz(self, z):
        """Derivada analítica exacta d(E^2)/dz."""
        return self.dE2_dlnx(z) / (1.0 + np.asarray(z, dtype=np.float64))

    def rho_DE_ratio(self, z):
        """Evolución normalizada de la densidad oscura rho_DE(z) / rho_DE(0)."""
        zp1 = 1.0 + np.asarray(z, dtype=np.float64)
        return 2.0 * zp1 / (1.0 + self.E2_classical(z))

    def w_eff(self, z):
        """Conserved-fluid w_DE(z), derived from the evolving density closure."""
        e2 = self.E2_classical(z)
        dlnrho = 1.0 - self.dE2_dlnx(z) / (1.0 + e2)
        return -1.0 + dlnrho / 3.0

    def q(self, z):
        """Parámetro de desaceleración cósmica q(z)."""
        e2 = self.E2_classical(z)
        return -1.0 + self.dE2_dlnx(z) / (2.0 * e2)

    def Om_diagnostic(self, z):
        """Diagnóstico Om(z) de Sahni-Shafieloo-Starobinsky (en LCDM es constante)."""
        z_arr = np.asarray(z, dtype=np.float64)
        scalar_input = z_arr.ndim == 0
        z_1d = np.atleast_1d(z_arr)
        out = np.empty_like(z_1d)
        zero_mask = np.isclose(z_1d, 0.0, atol=1e-12)
        if np.any(zero_mask):
            out[zero_mask] = float(self.dE2_dz(0.0)) / 3.0
        if np.any(~zero_mask):
            zn = z_1d[~zero_mask]
            out[~zero_mask] = (self.E2_classical(zn) - 1.0) / ((1.0 + zn) ** 3 - 1.0)
        return float(out[0]) if scalar_input else out

    def D_H(self, z):
        """Distancia radial de Hubble c / H(z) en Mpc."""
        return self.c_kms / self.H(z)

    def D_M(self, z):
        """Distancia comóvil transversal en Mpc (soporta escalar o array)."""
        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.ndim == 0:
            val, _ = quad(lambda zp: self.c_kms / float(self.H(zp)), 0.0, float(z_arr))
            return float(val)
        return np.array(
            [
                quad(lambda zp: self.c_kms / float(self.H(zp)), 0.0, float(zi))[0]
                for zi in z_arr
            ]
        )

    def D_V(self, z):
        """Distancia BAO promedio volumétrica en Mpc."""
        z_arr = np.asarray(z, dtype=np.float64)
        dm = self.D_M(z_arr)
        dh = self.D_H(z_arr)
        return (z_arr * (dm**2) * dh) ** (1.0 / 3.0)

    def growth_factor_and_fsigma8(self, z_eval, sigma8_0=0.8190):
        """Standard-growth approximation (G_eff = G, Q_int = 0), z=1000 to 0."""
        N_ini = np.log(1.0 / 1001.0)

        def ode(N, y):
            z = np.exp(-N) - 1.0
            zp1 = 1.0 + z
            e2 = float(self.E2_classical(z))
            de2 = float(self.dE2_dz(z))
            dlnE_dN = -0.5 * (zp1 / e2) * de2
            Om_a = self.Omega_m0 * (zp1**3) / e2
            return [y[1], -(2.0 + dlnE_dN) * y[1] + 1.5 * Om_a * y[0]]

        sol = solve_ivp(
            ode,
            [N_ini, 0.0],
            [np.exp(N_ini), np.exp(N_ini)],
            dense_output=True,
            rtol=1e-11,
            atol=1e-13,
        )
        D_0 = sol.sol(0.0)[0]
        N_eval = -np.log(1.0 + np.asarray(z_eval, dtype=np.float64))
        D_val, dD_dN = sol.sol(N_eval)
        f_val = dD_dN / D_val
        fs8 = f_val * sigma8_0 * (D_val / D_0)
        return D_val / D_0, fs8
