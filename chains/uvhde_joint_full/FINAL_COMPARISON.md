# Comparación UV-HDE y ΛCDM

> **Estado:** comparación histórica con DESI DR1 y la implementación de fondo
> anterior. No se ha vuelto a ajustar con la prescripción que incorpora las
> densidades de fotones y neutrinos de CAMB; los valores de abajo no son
> resultados de la implementación corregida.

Comparación de las minimizaciones y cadenas del análisis conjunto Planck + cronómetros cósmicos (CC) + DESI DR1 BAO + Pantheon+.

## Conjunto de datos y métodos

- Planck 2018 TT/TE/EE, low-ℓ, lowE y lensing; 31 CC; DESI DR1 BAO (12 observables); Pantheon+ (1580 supernovas).
- Cuatro cadenas por modelo; los resúmenes posteriores usan 30% de burn-in.

## Diagnósticos de las cadenas

- UV-HDE: 145,549 muestras aceptadas (36,634, 36,338, 36,123, 36,454 por cadena); último R−1 global guardado 0.041949. Estado del checkpoint: no convergido.
- ΛCDM: 147,205 muestras aceptadas (36,720, 36,813, 36,899, 36,773 por cadena); convergencia configurada alcanzada (R−1 de medias 0.047580; R−1 de límites 0.090425).
- Ninguna cadena alcanza el criterio más estricto R−1 < 0.01; interprete las incertidumbres posteriores con cautela.

## Comparación de las minimizaciones

### χ² mínimo por conjunto de datos

| Modelo | χ² Planck | χ² CC | χ² BAO | χ² Pantheon+ | χ² Tardío | χ² Total |
|---|---:|---:|---:|---:|---:|---:|
| UV-HDE | 2758.228800 | 15.280329 | 12.507074 | 1386.386400 | 1414.173800 | 4172.402600 |
| ΛCDM | 2760.370100 | 14.837326 | 17.425807 | 1388.016400 | 1420.279500 | 4180.649600 |

Con Δ = UV-HDE − ΛCDM y Δk = 0:

- Δχ² = **−8.247000**
- ΔAIC = **−8.247000**
- ΔBIC = **−8.247000**

La igualdad de ΔAIC, ΔBIC y Δχ² se debe a Δk = 0 para esta especialización fija. UV-HDE presenta un mejor ajuste mínimo nominal en estos datos, pero n = 1/3 y β = 1 se fijaron tras explorar esos parámetros; esta selección posterior no está penalizada por Δk = 0. La comparación no constituye evidencia bayesiana ni un veredicto definitivo a favor del modelo.

### Parámetros: best-fit y media ± 1σ

| Parámetro | UV-HDE best-fit | ΛCDM best-fit | UV-HDE media ± 1σ | ΛCDM media ± 1σ |
|---|---:|---:|---:|---:|
| H0 | 68.080688 | 67.744064 | 67.974528 ± 0.334521 | 68.017626 ± 0.377669 |
| Ωm | 0.306806 | 0.309694 | 0.308597 ± 0.004599 | 0.306159 ± 0.004939 |
| sigma8 | 0.819139 | 0.811170 | 0.817133 ± 0.005973 | 0.809075 ± 0.005835 |
| S8 | 0.828379 | 0.824171 | 0.828750 ± 0.009862 | 0.817320 ± 0.009539 |
| rd | 147.292740 | 147.303990 | 147.189388 ± 0.215796 | 147.379204 ± 0.215124 |
| ombh2 | 0.022399 | 0.022410 | 0.022407 ± 0.000134 | 0.022480 ± 0.000131 |
| omch2 | 0.119160 | 0.119072 | 0.119520 ± 0.000848 | 0.118496 ± 0.000830 |
| tau | 0.054695 | 0.054804 | 0.053035 ± 0.006877 | 0.058213 ± 0.007140 |
| n_s | 0.967056 | 0.967624 | 0.966472 ± 0.003606 | 0.968990 ± 0.003670 |
