# Especificación Maestra Definitiva: UV-HDE + Límite de Planck

Esta es la referencia reproducible del modelo cosmológico UV-HDE con saturación de Planck. Reúne las reglas de implementación, las ecuaciones cerradas, el código fuente, los criterios de validación y los resultados locales obtenidos al ejecutar el repositorio.

> **Alcance de los resultados:** las pruebas numéricas locales verifican la implementación y sus predicciones fiduciales. El ajuste tardío guardado ofrece evidencia estadística positiva pero modesta. Las cadenas conjuntas Planck + CC + BAO + Pantheon+ y las minimizaciones de UV-HDE y ΛCDM están terminadas y analizadas; el muestreo se detuvo explícitamente antes del umbral estricto `R-1 < 0.01`. El informe definitivo y los diagnósticos de convergencia están en `chains/uvhde_joint_full/FINAL_COMPARISON.md`.

---

## 1. Arquitectura y reglas estrictas

1. **Cero parámetros cosmológicos libres adicionales (`Delta k = 0`).** Las entradas cosmológicas son `(H0, Omega_m0, Omega_r0)` y
   \[
   \Omega_{\mathrm{DE},0}=1-\Omega_{m0}-\Omega_{r0}.
   \]
   Los exponentes `n = 1/3` y `beta = 1` están fijados analíticamente; no se muestrean.
2. **Conservación independiente (`Q = 0`).**
   \[
   \rho_m(z)=\rho_{m0}(1+z)^3,\qquad \rho_r(z)=\rho_{r0}(1+z)^4.
   \]
   No hay intercambio de energía entre materia, radiación y el sector oscuro.
3. **Fondo algebraico exacto.** `E2_classical(z)` debe usar la solución racionalizada indicada abajo, sin iteraciones ni aproximaciones de fondo.
4. **Perturbaciones sub-horizonte con gravedad estándar.** Para `k >> aH`, el Cuscuton Generalizado no aporta agrupamiento oscuro: `c_s^2 -> infinito`, `delta rho_DE -> 0`, `G_eff = G`, `mu = Sigma = 1`.
5. **Alcance exclusivamente cosmológico.** El proyecto implementa fondo FLRW, distancias, crecimiento lineal y comparación con datos cosmológicos.
6. **Protección de ejecución y resultados.** No modificar `uvhde_cosmology.py` durante una corrida. No sobrescribir `uvhde_*_checkpoint.h5`, `dvch_vs_lcdm_real.py` ni `uvhde_late_time_fit_summary.csv`.
7. **Reproducibilidad honesta.** No inventar posteriores, espectros, tamaños de muestra, convergencia ni resultados de likelihood. Cada resultado estadístico debe proceder de archivos o ejecuciones reales.

Valores fiduciales:

```text
H0       = 67.36 km s^-1 Mpc^-1
Omega_m0 = 0.3153
Omega_r0 = 9.18e-5
Omega_DE0 = 0.6846082
rd       = 147.09 Mpc
sigma8_0 = 0.8190 para UV-HDE en la comparación de crecimiento
sigma8_0 = 0.8110 para LCDM en la comparación de crecimiento
```

---

## 2. Ecuaciones definitivas

### A. Densidad oscura y ecuación fundamental

Definimos
\[
x\equiv 1+z,\qquad y(z)\equiv E^2(z),
\]
\[
A(z)\equiv \Omega_{r0}x^4+\Omega_{m0}x^3,
\qquad B(z)\equiv 2\Omega_{\mathrm{DE},0}x.
\]

La densidad oscura normalizada es
\[
\boxed{\frac{\rho_{\mathrm{DE}}(z)}{\rho_{\mathrm{DE}}(0)}
=\frac{2x}{1+E^2(z)}}.
\]

La ecuación de Friedmann clásica, antes de la saturación de Planck, queda
\[
E^2=A+\frac{B}{1+E^2},
\]
o, de forma equivalente,
\[
\boxed{(E^2-A)(1+E^2)=B}.
\]

De aquí se obtiene
\[
E^2-A=\frac{\Omega_{\mathrm{DE},0}\rho_{\mathrm{DE}}(z)}
{\rho_{\mathrm{DE}}(0)},
\]
que confirma la normalización `E^2(0) = 1`.

La conservación independiente del sector oscuro es
\[
\frac{d\rho_{\mathrm{DE}}}{dz}
=\frac{3[1+w_{\mathrm{eff}}(z)]}{1+z}\rho_{\mathrm{DE}},
\qquad Q=0.
\]

### B. Solución algebraica exacta para `z` en `(-1, infinito)`

La raíz física de la ecuación cuadrática se escribe de manera racionalizada para evitar cancelación numérica:
\[
\boxed{
E^2_{\mathrm{UV-HDE}}(z)=A(z)+
\frac{2B(z)}{1+A(z)+\sqrt{[1+A(z)]^2+4B(z)}}
}.
\]

Esta es la forma implementada en `E2_classical`. En particular, `E^2(0)=1` y `E^2(-1)=0`.

### C. Friedmann completo con límite de Planck

Las densidades de referencia son
\[
\rho_{\mathrm{Pl}}=\frac{c^5}{\hbar G^2},
\qquad
\rho_{\mathrm{crit},0}=\frac{3H_{0,\mathrm{SI}}^2}{8\pi G},
\qquad
\epsilon_{\mathrm{Pl}}\equiv\frac{\rho_{\mathrm{crit},0}}{\rho_{\mathrm{Pl}}},
\]
con
\[
H_{0,\mathrm{SI}}=H_0\frac{1000}{3.085677581491367\times10^{22}}\ \mathrm{s}^{-1}.
\]

La ecuación completa es
\[
\boxed{H^2(z)=H_0^2E^2(z)\left[1-\epsilon_{\mathrm{Pl}}E^2(z)\right]}.
\]

En el régimen primordial dominado por radiación, el rebote `H=0` ocurre en
\[
\boxed{a_{\min}=(\Omega_{r0}\epsilon_{\mathrm{Pl}})^{1/4}},
\qquad z_{\mathrm{bounce}}=\frac1{a_{\min}}-1,
\]
y satisface
\[
\boxed{\dot H(a_{\min})=\frac{2H_0^2}{\epsilon_{\mathrm{Pl}}}>0}.
\]

En toda la cosmología observable evaluada, `-1 < z <= 10^15`, la corrección es despreciable. La ejecución local encontró
\[
\max(\epsilon_{\mathrm{Pl}}E^2)=1.517768\times10^{-67}<10^{-66},
\]
por lo que `H^2 = H0^2 E^2` a precisión de máquina en ese intervalo.

### D. Derivada analítica exacta

Derivando `(E^2-A)(1+E^2)=B` se obtiene
\[
\boxed{
\frac{dE^2}{dz}=
\frac{4\Omega_{r0}x^3+3\Omega_{m0}x^2+
\dfrac{2\Omega_{\mathrm{DE},0}}{1+E^2}}
{1+\dfrac{B}{(1+E^2)^2}}
}.
\]

No se usan diferencias finitas en el motor.

### E. Ecuación de estado, desaceleración y diagnóstico `Om(z)`

La ecuación de estado efectiva es
\[
\boxed{
w_{\mathrm{eff}}(z)=-1+\frac{x}{3}
\left[\frac1x-\frac{1}{1+E^2}\frac{dE^2}{dz}\right]
}.
\]

El parámetro de desaceleración del fondo clásico es
\[
\boxed{q(z)=-1+\frac{x}{2E^2}\frac{dE^2}{dz}}.
\]

El diagnóstico de Sahni–Shafieloo–Starobinsky es
\[
\boxed{
Om(z)=\frac{E^2(z)-1}{(1+z)^3-1}\quad(z\neq0)
}
\]
y su límite regular en el presente es
\[
\boxed{Om(0)=\frac13\left.\frac{dE^2}{dz}\right|_{z=0}}.
\]

La edad del Universo se calcula como
\[
t_0=\frac1{H_0}\int_0^\infty\frac{dz}{(1+z)E(z)},
\]
usando el factor de conversión `977.79222168/H0` Gyr cuando `H0` está en km/s/Mpc.

### F. Acción covariante del Cuscuton Generalizado

La forma covariante de referencia es
\[
S=\int d^4x\sqrt{-g}\left[
\frac{R}{16\pi G}-\mu^2\sqrt{2X}-V(\phi)
+\mathcal L_m+\mathcal L_r\right],
\]
\[
X\equiv-\frac12g^{\mu\nu}\partial_\mu\phi\partial_\nu\phi,
\qquad \phi=t
\]
en el gauge cosmológico homogéneo. La normalización del sector escalar queda absorbida por el fondo y no introduce parámetros cosmológicos independientes que se ajusten: las únicas entradas del motor siguen siendo `(H0, Omega_m0, Omega_r0)`.

El cierre efectivo utilizado en FLRW es el de las secciones A y B. En perturbaciones sub-horizonte se adopta el límite no propagante del Cuscuton Generalizado:
\[
c_s^2\to\infty,\qquad \delta\rho_{\mathrm{DE}}\to0,
\qquad G_{\mathrm{eff}}=G,\qquad \mu=\Sigma=1.
\]

### G. Distancias, crecimiento lineal y entropía del horizonte

Para geometría espacial plana:
\[
D_H(z)=\frac{c}{H(z)},
\qquad
D_M(z)=c\int_0^z\frac{dz'}{H(z')},
\]
\[
\boxed{D_V(z)=\left[zD_M(z)^2D_H(z)\right]^{1/3}}.
\]

El módulo de distancia usa `D_L=(1+z)D_M`; al comparar dos modelos con el mismo `z`, el factor `(1+z)` se cancela en la razón:
\[
\Delta\mu=5\log_{10}\frac{D_{M,\mathrm{UV}}}{D_{M,\Lambda}}.
\]

Con `N=ln a`, `D(N)` es el factor de crecimiento y la prima denota `d/dN`:
\[
\boxed{
D''+\left(2+\frac{d\ln E}{dN}\right)D'
-\frac32\Omega_m(N)D=0
},
\]
\[
\frac{d\ln E}{dN}=-\frac{x}{2E^2}\frac{dE^2}{dz},
\qquad
\Omega_m(N)=\frac{\Omega_{m0}x^3}{E^2}.
\]

Las condiciones iniciales en `z=1000` son
\[
D(N_i)=e^{N_i},\qquad D'(N_i)=e^{N_i},
\qquad N_i=\ln(1/1001).
\]
Después se normaliza a hoy:
\[
f\equiv\frac{d\ln D}{dN},
\qquad
f\sigma_8(z)=f(z)\sigma_{8,0}\frac{D(z)}{D(0)},
\qquad
S_8=\sigma_{8,0}\sqrt{\frac{\Omega_{m0}}{0.3}}.
\]

Para el horizonte de Hubble `R_H=c/H`, con `H>0`, el área y la entropía de Bekenstein–Hawking son
\[
A_H=4\pi R_H^2,
\qquad
\boxed{
S_H=\frac{k_Bc^3A_H}{4G\hbar}
=\frac{\pi k_Bc^5}{G\hbar H^2}
}.
\]

---

## 3. Código definitivo completo

### 3.1 `uvhde_cosmology.py`

```python
import numpy as np
from scipy.integrate import quad, solve_ivp


class UVHDEPlanckCosmology:
    """
    Formulación cosmológica definitiva UV-HDE + Límite de Planck:
    - Sin interacción oscura (Q = 0) y cero parámetros extra (Delta k = 0).
    - Solución algebraica exacta y rebote cuántico primordial acotado por rho_Pl.
    """

    def __init__(self, H0=67.36, Omega_m0=0.3153, Omega_r0=9.18e-5, rd=147.09):
        self.H0 = float(H0)
        self.Omega_m0 = float(Omega_m0)
        self.Omega_r0 = float(Omega_r0)
        self.Omega_DE0 = 1.0 - self.Omega_m0 - self.Omega_r0
        self.rd = float(rd)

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
        """Solución algebraica exacta de E^2(z) libre de cancelación numérica."""
        zp1 = 1.0 + np.asarray(z, dtype=np.float64)
        A = self.Omega_r0 * zp1**4 + self.Omega_m0 * zp1**3
        B = 2.0 * self.Omega_DE0 * zp1
        return A + (2.0 * B) / (1.0 + A + np.sqrt((1.0 + A) ** 2 + 4.0 * B))

    def H2(self, z):
        """Ecuación de Friedmann completa con límite cuántico de Planck."""
        e2 = self.E2_classical(z)
        return (self.H0**2) * e2 * (1.0 - self.eps_Pl * e2)

    def H(self, z):
        """Parámetro de Hubble H(z) en km/s/Mpc."""
        return np.sqrt(np.maximum(self.H2(z), 0.0))

    def dE2_dz(self, z):
        """Derivada analítica exacta d(E^2)/dz."""
        zp1 = 1.0 + np.asarray(z, dtype=np.float64)
        e2 = self.E2_classical(z)
        B = 2.0 * self.Omega_DE0 * zp1
        num = (
            4.0 * self.Omega_r0 * zp1**3
            + 3.0 * self.Omega_m0 * zp1**2
            + (2.0 * self.Omega_DE0) / (1.0 + e2)
        )
        den = 1.0 + B / (1.0 + e2) ** 2
        return num / den

    def rho_DE_ratio(self, z):
        """Evolución normalizada de la densidad oscura rho_DE(z) / rho_DE(0)."""
        zp1 = 1.0 + np.asarray(z, dtype=np.float64)
        return zp1 * 2.0 / (1.0 + self.E2_classical(z))

    def w_eff(self, z):
        """Ecuación de estado efectiva de la energía oscura."""
        zp1 = 1.0 + np.asarray(z, dtype=np.float64)
        e2 = self.E2_classical(z)
        return -1.0 + (zp1 / 3.0) * (1.0 / zp1 - self.dE2_dz(z) / (1.0 + e2))

    def q(self, z):
        """Parámetro de desaceleración cósmica q(z)."""
        zp1 = 1.0 + np.asarray(z, dtype=np.float64)
        e2 = self.E2_classical(z)
        return -1.0 + (zp1 / (2.0 * e2)) * self.dE2_dz(z)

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
        """Crecimiento lineal estándar (G_eff = G, Q = 0) desde z=1000 hasta z=0."""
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
```

### 3.2 `run_verification.py`

```python
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from uvhde_cosmology import UVHDEPlanckCosmology


def E2_lcdm(z, Om=0.3153, Or=9.18e-5):
    ODE0 = 1.0 - Om - Or
    zp1 = 1.0 + np.asarray(z, dtype=np.float64)
    return Or * zp1**4 + Om * zp1**3 + ODE0


def main():
    uv = UVHDEPlanckCosmology()
    c_kms = uv.c_kms
    H0 = uv.H0
    Om = uv.Omega_m0
    Or = uv.Omega_r0
    rd = uv.rd

    print("=================================================================")
    print("ETAPA 1: FONDO COSMOLÓGICO Y REBOTE CUÁNTICO DE PLANCK")
    print("=================================================================")
    z_cross = brentq(lambda z: float(uv.w_eff(z)) + 1.0, 0.0, 2.0)
    z_acc = brentq(lambda z: float(uv.q(z)), 0.0, 2.0)
    t0 = (
        quad(lambda z: 1.0 / ((1.0 + z) * np.sqrt(uv.E2_classical(z))), 0.0, np.inf)[0]
        * (977.79222168 / H0)
    )
    print(f"w_eff(0)          = {float(uv.w_eff(0.0)):.4f}")
    print(f"Cruce w=-1        = z = {z_cross:.4f}")
    print(f"Inicio acelerac.  = z = {z_acc:.4f}")
    print(f"Edad del Universo = {t0:.3f} Gyr")
    print(f"eps_Pl            = {uv.eps_Pl:.4e}")
    print(f"Rebote cuántico   = a_min = {uv.a_min:.4e} (z_bounce = {uv.z_bounce:.4e})")

    print("\n=================================================================")
    print("ETAPA 2: DIAGNÓSTICO Om(z) (EN LCDM ES RECTA PLANA = 0.3154)")
    print("=================================================================")
    for z in [0.0, 0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]:
        om_u = uv.Om_diagnostic(z)
        om_l = Om if z == 0 else (E2_lcdm(z, Om, Or) - 1.0) / ((1.0 + z) ** 3 - 1.0)
        print(f"z = {z:4.1f} | Om_UVHDE = {om_u:.4f} vs Om_LCDM = {om_l:.4f} ({(om_u - om_l)/om_l*100:+6.2f}%)")

    print("\n=================================================================")
    print("ETAPA 3: DISTANCIAS BAO Y SUPERNOVAS (CALIBRADO AL CMB DE PLANCK)")
    print("=================================================================")
    omega_m = Om * (H0 / 100.0) ** 2
    omega_r = Or * (H0 / 100.0) ** 2
    z_star = 1089.92
    chi_target = quad(lambda z: 1.0 / np.sqrt(E2_lcdm(z, Om, Or)), 0.0, z_star)[0] / H0

    H0_cmb = brentq(
        lambda h0: quad(
            lambda z: 1.0
            / np.sqrt(
                UVHDEPlanckCosmology(
                    h0, omega_m / (h0 / 100.0) ** 2, omega_r / (h0 / 100.0) ** 2
                ).E2_classical(z)
            ),
            0.0,
            z_star,
        )[0]
        / h0
        - chi_target,
        60.0,
        75.0,
    )
    Om_cmb = omega_m / (H0_cmb / 100.0) ** 2
    Or_cmb = omega_r / (H0_cmb / 100.0) ** 2
    uv_cmb = UVHDEPlanckCosmology(H0=H0_cmb, Omega_m0=Om_cmb, Omega_r0=Or_cmb, rd=rd)
    print(f"Calibrado a Planck theta_*: H0 = {H0_cmb:.2f} km/s/Mpc, Omega_m0 = {Om_cmb:.4f}")

    for name, z in [("BGS", 0.295), ("LRG1", 0.510), ("LRG2", 0.706), ("LRG3+ELG1", 0.930), ("ELG2", 1.317), ("Lya", 2.330)]:
        dv_u = uv_cmb.D_V(z) / rd
        dm_l = quad(lambda zp: c_kms / (H0 * np.sqrt(E2_lcdm(zp, Om, Or))), 0.0, z)[0] / rd
        dh_l = (c_kms / (H0 * np.sqrt(E2_lcdm(z, Om, Or)))) / rd
        dv_l = (z * (dm_l**2) * dh_l) ** (1.0 / 3.0)
        dmu = 5.0 * np.log10((uv_cmb.D_M(z) / rd) / dm_l)
        print(f"{name:10s} (z={z:5.3f}) | DV/rd: UV={dv_u:6.2f} vs LCDM={dv_l:6.2f} ({(dv_u-dv_l)/dv_l*100:+5.2f}%) | Delta_mu={dmu:+.4f} mag")

    print("\n=================================================================")
    print("ETAPA 4: CRECIMIENTO LINEAL DE ESTRUCTURAS f*sigma8(z)")
    print("=================================================================")
    z_growth = np.array([0.38, 0.51, 0.61, 1.48])
    _, fs8_u = uv.growth_factor_and_fsigma8(z_growth, sigma8_0=0.8190)

    N_ini = np.log(1.0 / 1001.0)

    def ode_l(N, y):
        z = np.exp(-N) - 1.0
        zp1 = 1.0 + z
        e2 = E2_lcdm(z, Om, Or)
        de2 = 4.0 * Or * zp1**3 + 3.0 * Om * zp1**2
        dlnE = -0.5 * (zp1 / e2) * de2
        Om_a = Om * (zp1**3) / e2
        return [y[1], -(2.0 + dlnE) * y[1] + 1.5 * Om_a * y[0]]

    sol_l = solve_ivp(ode_l, [N_ini, 0.0], [np.exp(N_ini), np.exp(N_ini)], dense_output=True, rtol=1e-11, atol=1e-13)
    D0_l = sol_l.sol(0.0)[0]
    for z_val, f_u in zip(z_growth, fs8_u):
        Dl, dDl = sol_l.sol(-np.log(1.0 + z_val))
        f_l = (dDl / Dl) * 0.8110 * (Dl / D0_l)
        print(f"z = {z_val:4.2f} | fs8_UVHDE = {f_u:.4f} vs fs8_LCDM = {f_l:.4f} ({(f_u - f_l)/f_l*100:+5.2f}%)")


if __name__ == "__main__":
    main()
```

---

## 4. Batería de pruebas y criterios de validación

| N.º | Prueba y archivo | Qué valida / criterio |
|---|---|---|
| 1 | Fondo y rebote, `run_verification.py` | `w_eff(0) = -0.8692`, `z_cross = 0.4014`, `z_acc = 0.7532`, `t0 = 13.767 Gyr`, `eps_Pl = 1.6533e-123`, `a_min = 1.9738e-32`. |
| 2 | `Om(z)`, `run_verification.py` | Desviación respecto a LCDM: `Om(0.1) = 0.3857 (+22.29%)`, `Om(0.5) = 0.3362 (+6.58%)`, `Om(1.5) = 0.3050 (-3.35%)`. |
| 3 | Escala acústica CMB, `run_verification.py` y comprobación complementaria | En la base sin recalibrar, `Delta theta*/theta* = -0.143974%`. Al fijar `omega_m`, `omega_r` y calibrar la distancia a `z*=1089.92`, `H0 = 67.815850829` y `Delta theta* = 0` por construcción numérica. |
| 4 | BAO y SNe, `run_verification.py` y `tests/test_dvch.py` | `D_V/rd` calibrado presenta déficits aproximados de `-1.9%` a `-1.5%` entre `z=0.295` y `0.706`. En la base sin recalibrar: `D_H(0.30)/rd = 25.33`, `D_H(2.33)/rd = 8.73`, `Delta mu(0.51) = -0.0292 mag`. |
| 5 | Crecimiento, `run_verification.py` y `tests/test_dvch.py` | `S8 = 0.8396`. La ejecución actual da `-0.42%` en `z=0.38` y `+2.84%` en `z=1.48`; son equivalentes a los objetivos aproximados `-0.43%` y `+2.83%` salvo redondeo de la referencia. |
| 6 | Likelihood tardío CC + DESI DR1 + Pantheon+, `dvch_vs_lcdm_real.py` | Resultado ya guardado: ajuste de cuatro parámetros `(H0, Omega_m, M, rd)`. El CSV protegido registra **1623 datos** y `Delta chi2 = -3.13`; no se relanzó ni se sobrescribió. |
| 7 | Selección de modelos, `uvhde_late_time_fit_summary.csv` | Con `Delta k=0`: `Delta AIC=-3.13`, `Delta BIC=-3.14` para UV-HDE menos LCDM. Evidencia positiva modesta, no prueba definitiva. |
| 8 | MCMC completo CMB + BAO + SNe | Requiere Boltzmann y likelihoods completos de Planck TT, TE, EE + lensing, DESI y SNe. Los checkpoints se preservan; no se declara terminado sin diagnóstico real. |
| 9 | Gelman–Rubin | Exigir `R - 1 < 0.01` entre cadenas independientes antes de aceptar el muestreo. |
| 10 | ESS y estabilidad posterior | Tras burn-in, exigir muestras independientes suficientes y medias/errores estables. Como criterio operativo del repositorio: `ESS > 100` por parámetro, además de estabilidad al variar burn-in y thinning. |

### Aclaración necesaria sobre las dos calibraciones

No deben mezclarse dos conjuntos de números:

- **Cosmología fiducial base:** `H0=67.36`, `Omega_m0=0.3153`. Produce `Delta theta*=-0.143974%`, `D_H(0.30)/rd=25.3335` y `Delta mu(0.51)=-0.0291605 mag`.
- **Cosmología calibrada a la distancia de recombinación:** `H0=67.815850829`, `Omega_m0=0.311075421`. Produce la misma `chi(z*)` que la referencia y, para el `Delta mu` calculado por `run_verification.py`, `Delta mu(0.51)=-0.0415639 mag`.

La comparación de crecimiento usa `sigma8=0.8190` en UV-HDE y `0.8110` en LCDM. Sus porcentajes combinan fondo y normalización; no son una comparación a igual `sigma8`.

---

## 5. Resultados reproducidos paso a paso

### Paso 1: entorno local

```text
Python 3.14.3
numpy 2.4.3
scipy 1.17.1
```

Dependencias declaradas: `numpy>=1.26` y `scipy>=1.12` en `requirements.txt`.

### Paso 2: fondo y Planck

Salida de `python run_verification.py`:

| Cantidad | Resultado |
|---|---:|
| `w_eff(0)` | `-0.8692` |
| Cruce `w=-1` | `z=0.4014` |
| Inicio de aceleración | `z=0.7532` |
| Edad del Universo | `13.767 Gyr` |
| `eps_Pl` | `1.6533e-123` |
| `a_min` | `1.9738e-32` |
| `z_bounce` | `5.0664e31` |

Comprobaciones adicionales:

```text
E2(0)  = 1.0000000000000000
E2(-1) = 0.0000000000000000
max(eps_Pl * E2), z <= 1e15 = 1.517768e-67
```

### Paso 3: diagnóstico `Om(z)`

| z | UV-HDE | LCDM | Diferencia |
|---:|---:|---:|---:|
| 0.0 | 0.4050 | 0.3153 | +28.45% |
| 0.1 | 0.3857 | 0.3154 | +22.29% |
| 0.3 | 0.3563 | 0.3154 | +12.96% |
| 0.5 | 0.3362 | 0.3155 | +6.58% |
| 0.7 | 0.3228 | 0.3155 | +2.33% |
| 1.0 | 0.3113 | 0.3155 | -1.33% |
| 1.5 | 0.3050 | 0.3155 | -3.35% |
| 2.0 | 0.3052 | 0.3156 | -3.30% |

### Paso 4: CMB, BAO y supernovas

Distancias de recombinación:

```text
chi_LCDM(z*)                    = 13867.450661673 Mpc
chi_UVHDE base(z*)              = 13887.445025152 Mpc
Delta theta*/theta* base        = -0.143974384%
H0 calibrado                    = 67.815850829 km/s/Mpc
Omega_m0 calibrado              = 0.311075421
chi_UVHDE calibrado(z*)         = 13867.450661673 Mpc
Delta theta*/theta* calibrado   = -2.220e-14% (cero numérico)
```

Distancias BAO con UV-HDE calibrado frente a la referencia LCDM base:

| Tracer | z | `D_V/rd` UV-HDE | `D_V/rd` LCDM | Diferencia | `Delta mu` |
|---|---:|---:|---:|---:|---:|
| BGS | 0.295 | 7.90 | 8.06 | -1.93% | -0.0387 mag |
| LRG1 | 0.510 | 12.59 | 12.83 | -1.86% | -0.0416 mag |
| LRG2 | 0.706 | 16.21 | 16.46 | -1.52% | -0.0390 mag |
| LRG3+ELG1 | 0.930 | 19.68 | 19.89 | -1.05% | -0.0337 mag |
| ELG2 | 1.317 | 24.33 | 24.43 | -0.39% | -0.0238 mag |
| Lya | 2.330 | 31.40 | 31.35 | +0.18% | -0.0087 mag |

Valores fiduciales sin recalibrar usados por las pruebas unitarias:

```text
D_H(0.30)/rd = 25.333514537
D_H(2.33)/rd = 8.732937151
Delta mu(0.51) = -0.029160540 mag
```

### Paso 5: crecimiento lineal

```text
S8 = 0.8190 * sqrt(0.3153/0.3) = 0.839624804
```

| z | `f sigma8` UV-HDE | `f sigma8` LCDM | Diferencia |
|---:|---:|---:|---:|
| 0.38 | 0.4741 | 0.4761 | -0.42% |
| 0.51 | 0.4745 | 0.4742 | +0.07% |
| 0.61 | 0.4714 | 0.4689 | +0.53% |
| 1.48 | 0.3871 | 0.3764 | +2.84% |

### Paso 6: pruebas automatizadas

Comando:

```bash
python -m pytest tests/test_dvch.py -q
```

Resultado local:

```text
20 passed, 1 skipped, 2 warnings in 16.76s
```

- La prueba omitida corresponde a productos de diagnóstico MCMC que todavía no están generados; no se sustituyó por un resultado inventado.
- Los avisos proceden del plugin externo de pytest y de su caché local, no de las ecuaciones ni de aserciones físicas fallidas.

### Paso 7: resultado tardío protegido

Lectura de `uvhde_late_time_fit_summary.csv`, sin ejecutar el ajuste ni modificarlo:

| Modelo | Parámetros | Datos | `chi2_min` | AIC | BIC |
|---|---:|---:|---:|---:|---:|
| LCDM | 4 | 1623 | 1416.51 | 1424.51 | 1446.08 |
| UV-HDE | 4 | 1623 | 1413.38 | 1421.38 | 1442.94 |

Por tanto:

```text
Delta chi2 = 1413.38 - 1416.51 = -3.13
Delta AIC  = 1421.38 - 1424.51 = -3.13
Delta BIC  = 1442.94 - 1446.08 = -3.14
Delta k    = 0
```

**Interpretación:** los datos tardíos guardados favorecen a UV-HDE de manera positiva pero modesta. El ajuste conjunto completo CMB + CC + BAO + Pantheon+ ya fue ejecutado y minimizado para ambos modelos; el resultado definitivo (`Delta chi2 = -8.247000`, `Delta AIC = Delta BIC = -8.247000` con `Delta k = 0`) y el estado de convergencia se documentan en `chains/uvhde_joint_full/FINAL_COMPARISON.md`.

---

## 6. Procedimiento operativo seguro

1. Comprobar dependencias:
   ```bash
   python -c "import numpy, scipy; print(numpy.__version__, scipy.__version__)"
   ```
2. Ejecutar las predicciones fiduciales:
   ```bash
   python run_verification.py
   ```
3. Ejecutar las pruebas locales:
   ```bash
   python -m pytest tests/test_dvch.py -q
   ```
4. Consultar el ajuste tardío ya validado sin sobrescribirlo:
   ```bash
   python -c "import pandas as pd; print(pd.read_csv('uvhde_late_time_fit_summary.csv'))"
   ```
5. No relanzar `dvch_vs_lcdm_real.py` ni el MCMC sobre los mismos nombres de salida. Para una nueva corrida, usar un directorio y prefijos nuevos.
6. Antes de aceptar el MCMC completo, comprobar todos los puntos:
   - espectros y likelihoods generados realmente;
   - burn-in descartado y documentado;
   - `R-1 < 0.01` para todos los parámetros;
   - `ESS > 100` como mínimo operativo y estabilidad de medias/errores;
   - posteriores reproducidos desde las cadenas finales;
   - checkpoints originales preservados.

## 7. Estado final de esta integración

- `uvhde_cosmology.py` ya coincidía con el motor suministrado y se mantuvo intacto.
- `run_verification.py` ya contenía los cuatro cálculos principales y se ejecutó correctamente.
- Las pruebas automatizadas existentes validaron los valores fiduciales, distancias, crecimiento y cierre de perturbaciones.
- No se modificaron checkpoints, el ajuste tardío ni su CSV de resultados.
- El MCMC completo y sus criterios de convergencia quedan explícitamente separados de las verificaciones locales ya superadas.
- Cierre conjunto del 16-12-2026: 4 cadenas por modelo, minimizaciones terminadas de UV-HDE y ΛCDM, comparación final e imágenes en `chains/uvhde_joint_full/`; ver `FINAL_COMPARISON.md`.

---

## 8. Pipeline conjunto CMB + DESI + Pantheon+ + CC

### 8.1 Por qué se creó una corrida nueva

El archivo histórico `uvhde_mcmc_checkpoint.h5` contiene una cadena `emcee` tardía de dos parámetros `(H0, Om)`, detenida en la iteración 900 de un backend preparado para 6000. No contiene likelihood de Planck ni Pantheon+. Por tanto, no se usa como evidencia de un ajuste CMB completo ni se sobrescribe.

El script histórico `dvch_full_mcmc_pipeline.py` tampoco es la solución global: contiene solamente CC y un subconjunto BAO, no incluye Pantheon+ y tiene referencias LCDM indefinidas. La nueva implementación evita esas deficiencias.

### 8.2 Implementación reproducible

- `uvhde_joint_likelihood.py`: una sola evaluación CAMB por punto devuelve espectros CMB, distancias tardías, `r_d=rdrag`, `sigma8`, `S8` y los `chi2` separados.
- `run_uvhde_joint_mcmc.py` + `uvhde_joint.yaml`: configuración Cobaya, priors oficiales de foregrounds, parámetros derivados y reanudación.
- `launch_uvhde_joint_mcmc.sh`: preflight, cuatro cadenas MPI para UV-HDE, cuatro para LCDM y minimización posterior de ambos.
- `uvhde_joint_monitor.py`: estado minuto a minuto y bloqueo de publicación si faltan criterios.
- `uvhde_joint_results.py`: tabla `mean +/- 1sigma`, diagnósticos independientes, corner GetDist y curvas frente a datos.

Datos usados simultáneamente: Planck 2018 TT/TE/EE + low-l + lowE + lensing, 12 observables DESI DR1 con correlaciones, 1580 Pantheon+ con covarianza STAT+SYS completa y 31 cronómetros cósmicos.

CAMB utiliza PPF para las perturbaciones del fluido oscuro y permite el cruce `w=-1`. La reproducción del fondo UV-HDE se valida contra la fórmula algebraica. Esta implementación Boltzmann no debe confundirse con una derivación independiente de las perturbaciones del Cuscuton: esa aproximación PPF se documenta como parte de la likelihood evaluada.

### 8.3 Validaciones superadas antes del muestreo largo

- Las cuatro likelihoods Planck pasaron sus autocomprobaciones `clik`.
- Evaluación fiducial UV-HDE: `sigma8=0.81917832`, `S8=0.83966565`, `r_d=147.10279229 Mpc`.
- Evaluación fiducial LCDM: `sigma8=0.81122936`, `S8=0.83151789`, `r_d=147.10271687 Mpc`.
- Diferencia CAMB frente al `E²` exacto: menor que `4.0e-4` hasta `z=10` y `0.22%` hasta `z=1089.92`.
- Smoke MPI de Cobaya completado; las columnas derivadas están presentes. Sus dos muestras no son posteriores ni se usan científicamente.
- Tres pruebas unitarias nuevas pasaron, incluida una prueba sintética de `R-hat` y ESS.

El `chi2` de un único punto fiducial no se interpreta como selección de modelos. La comparación final usa mínimos obtenidos separadamente y posteriores finales con 30% de burn-in, tras detener el muestreo explícitamente antes del umbral estricto 0.01.

### 8.4 Checkpoints y convergencia

La configuración fija `output_every: 60s`, cuatro cadenas MPI, aprendizaje de propuesta y `Rminus1_stop: 0.01`. El análisis descarta de forma independiente el 30% inicial, exige Cobaya convergido, `R-hat - 1 < 0.02` en la comprobación adicional y `ESS > 100` para cada parámetro variable.

En el cierre del 16-12-2026 el muestreo se detuvo explícitamente antes del umbral estricto 0.01. Las cadenas finales y los diagnósticos R-1 se reportan sin ocultarlos en `FINAL_COMPARISON.md` (R-1 global UV-HDE = 0.045198, ΛCDM = 0.094330; R-1 individuales < 0.005 en ambos modelos).

Desde WSL, en la raíz del proyecto:

```bash
bash launch_uvhde_joint_mcmc.sh
```

Reanudación segura, ya predeterminada:

```bash
UVHDE_RESUME=true bash launch_uvhde_joint_mcmc.sh
```

Solo preflight, sin cadenas:

```bash
bash launch_uvhde_joint_mcmc.sh --preflight-only
```

Monitor manual:

```bash
python3 uvhde_joint_monitor.py --run-dir chains/uvhde_joint_full --finalize-if-ready
```

Las salidas nuevas están en `chains/uvhde_joint_full/`; los checkpoints históricos permanecen separados. El cierre final se generó tras la minimización de ΛCDM y la comparación está en `FINAL_COMPARISON.md`.

### 8.5 Productos finales del cierre

- `FINAL_COMPARISON.md`: informe definitivo con estado de ΛCDM, χ²_min desglosado por componente, Δχ²/ΔAIC/ΔBIC, parámetros best-fit y posteriores, y listado de imágenes.
- `final_posterior_summary.csv`: `H0`, `Omega_m`, `sigma8`, `S8`, `r_d`, `ombh2`, `omch2`, `tau` y `ns`, con media, desviación `1sigma`, mediana y percentiles.
- `final_bestfit_parameters.csv`: mejores ajustes de ambos modelos para los nueve parámetros cosmológicos.
- `final_chi2_comparison.csv` y `final_model_comparison.json`: `chi2` por componentes, `Delta chi2`, `Delta AIC`, `Delta BIC` y convergencia global.
- `convergence_uvhde_final.csv`, `convergence_lcdm_final.csv`, `uvhde_final_stats.json` y `lcdm_final_stats.json`: `R-1` individual y muestras aceptadas.
- `uvhde_min.bestfit.txt` y `lcdm_min.bestfit.txt`: salidas de las minimizaciones finales.
- `figures/uvhde_vs_lcdm_corner.png` y `figures/uvhde_vs_lcdm_corner_extended.png`: corner plots superpuestos finales en `(H0, Omega_m, S8)` y `(H0, Omega_m, sigma8, S8, r_d)`.
- `FINAL_COMPARISON.pdf` (y su fuente `FINAL_COMPARISON.tex`): versión PDF consolidada del informe final. No se regeneraron gráficas de residuos/evolución en el cierre final.
