# Comparación acotada UV-HDE vs. ΛCDM — DESI DR2

## Alcance

Se minimizaron ambos modelos con el mismo código y la misma likelihood conjunta:
Planck 2018 (TT/TE/EE, low-l, lowE y lensing), DESI DR2 BAO, Pantheon+ y
cronómetros cósmicos. Se mantuvieron \(m_\nu=0.06\) eV, \(N_{\rm eff}=3.046\)
y una especie masiva en ambos modelos. La corrida usó `ignore_prior=true`,
`max_evals=2000` por arranque y dos arranques independientes por modelo.
La rama probada es la implementación fija conservada actualmente en
[`uvhde_joint_likelihood.py`](../../uvhde_joint_likelihood.py) (etiqueta
`uvhde`, \(\beta=1\)). Si la formulación original del usuario difiere de esa
implementación, estos números no prueban esa otra formulación.

Esto es una comparación de máximos locales acotados, no una cadena MCMC ni una
certificación de mínimo global. Cobaya terminó las cuatro minimizaciones, pero
reportó dispersión entre los dos arranques: UV-HDE, \(\chi^2=4170.713\) y
4169.933 (diferencia 0.780); ΛCDM, \(\chi^2=4182.362\) y 4178.994
(diferencia 3.368). Por tanto, los mejores valores aquí tabulados no deben
presentarse como óptimos globales verificados.

## Mejor valor encontrado en los dos arranques

| Conjunto | UV-HDE \(\chi^2\) | ΛCDM \(\chi^2\) | UV-HDE − ΛCDM |
|---|---:|---:|---:|
| Planck | 2758.147 | 2762.363 | −4.217 |
| CC | 15.214 | 14.771 | +0.443 |
| DESI DR2 BAO | 10.155 | 12.592 | −2.437 |
| Pantheon+ | 1386.416 | 1389.268 | −2.851 |
| CC + BAO + Pantheon+ | 1411.786 | 1416.630 | −4.844 |
| **Total** | **4169.933** | **4178.994** | **−9.061** |

El cálculo es consistente con los componentes publicados:
\(\chi^2_{\rm late}=\chi^2_{\rm CC}+\chi^2_{\rm BAO}+\chi^2_{\rm SNe}\), y
\(\chi^2_{\rm total}=\chi^2_{\rm Planck}+\chi^2_{\rm late}\).

UV-HDE tiene parámetros cosmológicos fijos adicionales cero frente a ΛCDM
(\(\Delta k=0\)); ambas corridas incluyeron el mismo conjunto de parámetros de
nuisance. Si se comparan estos máximos de likelihood como provisionales, la
diferencia aritmética es \(\Delta\mathrm{AIC}=\Delta\mathrm{BIC}=
\Delta\chi^2=-9.061\). La preferencia nominal favorece UV-HDE en estas
minimizaciones, pero no es un veredicto definitivo: la búsqueda fue limitada,
los arranques no coinciden exactamente y no se hizo MCMC, evidencia bayesiana
ni una exploración más amplia de múltiples inicios.

## Archivos de origen

- `uvhde_min.bestfit.txt`
- `lcdm_min.bestfit.txt`
- Los YAML de entrada y archivos `minimize.updated` correspondientes registran
  la configuración de Cobaya y el límite de evaluaciones.

No se han actualizado el manuscrito ni la comparación histórica DR1 con estos
valores exploratorios.

## Cross-seeding

| Arranque | Modelo | χ² total encontrado |
|---|---|---:|
| Desde UV-HDE | ΛCDM | 4183.704 |
| Desde ΛCDM | UV-HDE | 4173.477 |

Los dos resultados fueron mejores-estimados con dos arranques y
`max_evals=2000`. El cruce no produjo una mejora sobre los mejores ajustes
independientes originales (ΛCDM 4178.994; UV-HDE 4169.933). Por ello no permite
certificar ni que la diferencia original sea `-9.061` ni que haya sido inflada
por convergencia de la línea base.

Comparación válida como robustez:

- Cruce UV-HDE contra mejor ΛCDM conocido: \(4173.477-4178.994=-5.517\).

Esta cantidad significa únicamente que el UV-HDE explorado desde el punto
ΛCDM sigue por encima del mejor ΛCDM conocido por 5.517 unidades de χ².

El signo sigue siendo favorable a UV-HDE en estas pruebas locales. La
dispersión y los límites permanecen, por lo que no se interpreta como
veredicto ni mínimo global.

El cross-seeding se ejecutó con el mismo límite de 2000 evaluaciones por
arranque, por lo que es inconcluso para certificar convergencia. Respecto a los
mejores resultados originales, la dispersión observada es 4.710 para ΛCDM y
3.544 para UV-HDE. La línea base ΛCDM sigue menos convergida que UV-HDE dentro
de estas pruebas acotadas.

## Test de fondo implícito

Con \(\Omega_{m0}=0.315\), \(\Omega_{r0}=9.2\times10^{-5}\) y
\(\Omega_{\rm DE0}=1-\Omega_{m0}-\Omega_{r0}\), la implementación conserva
\(\beta=1,n=1/3\) y produce \(E^2(z=1)=3.1773086270\), frente al objetivo
`3.1773`. Esto elimina una discrepancia visible de implementación en ese punto
como explicación de la diferencia observada.

## Verificación bloqueante dentro de CAMB

**Estado final: aprobada después de corregir el signo de la derivada \(w_{\rm DE}\).**
Se extrajo el mejor ajuste UV-HDE y se comparó el
fondo entregado a CAMB con la solución implícita del modelo.

- Máxima diferencia relativa de \(H(z)\) en \(0\le z\le10^4\):
  **7.3371e-06** (criterio: `<0.001`).
- \(D_A(z_*)\) extraída de CAMB: **12.724148 Mpc**.
- \(D_A(z_*)\) calculada desde el modelo: **12.724114 Mpc**.
- Diferencia relativa: **2.6631e-06** (criterio: `<0.001`).
- Prescripción declarada: CAMB PPF, tabulated \(w(a)\), \(c_s^2\) supuesto 1.

El chequeo demuestra que el fondo queda restaurado por la tabla PPF después
de corregir el signo de \(w_{\rm DE}\). Los resultados globales dejan de estar
bloqueados por este test, pero siguen requeridos el presupuesto alto, MCMC y
evidencia bayesiana antes de llamarlos veredictos.

## Estado de presupuesto alto

Se inició UV-HDE con salida separada `_hiBudget`, 100000 evaluaciones por
arranque, cinco procesos MPI y cinco arranques configurados. La corrida estuvo
activa durante más de 100 minutos y se detuvo antes de producir un best-fit
final. Por tanto no se evaluó el criterio de concordancia entre los dos mejores
arranques y no se inició ΛCDM de alto presupuesto. Los archivos parciales
están registrados únicamente con el prefijo `_hiBudget`; los best-fit originales
no fueron sobrescritos.
