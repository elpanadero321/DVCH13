# Comparación final UV-HDE vs ΛCDM (cierre 16-12-2026)

Informe definitivo del análisis conjunto Planck + CC + BAO + Pantheon+. Sustituye a los resultados provisionales de noviembre.

## Configuración y minimización

- Datos: Planck 2018 TT/TE/EE + low-l + lowE + lensing, 31 CC, DESI DR1 BAO (12 observables) y Pantheon+ (1580), con CAMB en PPF y nuisance oficiales.
- Muestreo: 4 cadenas por modelo; posteriores calculadas con 30% de burn-in.
- `minimize` UV-HDE: finalizado el 12-12-2026 19:15:11 (`uvhde_min.bestfit.txt`).
- `minimize` ΛCDM: finalizado correctamente el 16-12-2026 06:39:04 (`lcdm_min.bestfit` y `lcdm_min.bestfit.txt`). χ²_min,total = 4180.649610, menor que el mejor sample MCMC previo (4188.9038).

## 1. Estado final de ΛCDM

- Muestras aceptadas finales: **62,456** en total (4 cadenas: `lcdm.1`=15,739, `lcdm.2`=15,552, `lcdm.3`=15,707, `lcdm.4`=15,458).
- R−1 global: **0.094330**.
- R−1 individual de parámetros cosmológicos (Rhat = 1 + R−1):

| Parámetro | R−1 | Rhat |
|---|---:|---:|
| H0 | 0.002925 | 1.002925 |
| Ωm | 0.002933 | 1.002933 |
| sigma8 | 0.001927 | 1.001927 |
| S8 | 0.003927 | 1.003927 |
| r_d | 0.000634 | 1.000634 |

El muestreo se detuvo explícitamente antes del umbral estricto 0.01; los diagnósticos se reportan sin ocultarlos.

## 2. Tabla comparativa definitiva (UV-HDE minimizado vs ΛCDM minimizado)

### χ²_min exacto desglosado

| Modelo | χ² Planck | χ² CC | χ² BAO | χ² Pantheon+ | χ² Tardío | χ² Total |
|---|---:|---:|---:|---:|---:|---:|
| UV-HDE | 2758.228800 | 15.280329 | 12.507074 | 1386.386400 | 1414.173800 | 4172.402600 |
| ΛCDM | 2760.370100 | 14.837326 | 17.425807 | 1388.016400 | 1420.279500 | 4180.649600 |

Con Δ = UV-HDE − ΛCDM y Δk = 0:

- Δχ² = **−8.247000**
- ΔAIC = **−8.247000**
- ΔBIC = **−8.247000**

### Parámetros: best-fit y media ± 1σ

| Parámetro | UV-HDE best-fit | ΛCDM best-fit | UV-HDE media ± 1σ | ΛCDM media ± 1σ |
|---|---:|---:|---:|---:|
| H0 | 68.080688 | 67.744064 | 67.978489 ± 0.334224 | 68.036705 ± 0.385984 |
| Ωm | 0.306806 | 0.309694 | 0.308544 ± 0.004590 | 0.305914 ± 0.005022 |
| sigma8 | 0.819139 | 0.811170 | 0.817073 ± 0.006046 | 0.809015 ± 0.005869 |
| S8 | 0.828379 | 0.824171 | 0.828616 ± 0.009841 | 0.816932 ± 0.009730 |
| r_d | 147.292740 | 147.303990 | 147.190808 ± 0.215475 | 147.384970 ± 0.216078 |
| ombh2 | 0.022399 | 0.022410 | 0.022408 ± 0.000134 | 0.022484 ± 0.000136 |
| omch2 | 0.119160 | 0.119072 | 0.119511 ± 0.000846 | 0.118457 ± 0.000841 |
| tau | 0.054695 | 0.054804 | 0.053044 ± 0.006917 | 0.058321 ± 0.007134 |
| n_s | 0.967056 | 0.967624 | 0.966594 ± 0.003710 | 0.969073 ± 0.003586 |

## 3. Imágenes nuevas del cierre

- `D:\DVCH13-1\chains\uvhde_joint_full\figures\uvhde_vs_lcdm_corner.png` — modificada el 16-12-2026 a las 06:47:28 (corner superpuesto final H0, Ωm, S8).
- `D:\DVCH13-1\chains\uvhde_joint_full\figures\uvhde_vs_lcdm_corner_extended.png` — modificada el 16-12-2026 a las 06:47:40 (corner extendido H0, Ωm, sigma8, S8, r_d).
- `D:\DVCH13-1\chains\uvhde_joint_full\FINAL_COMPARISON.pdf` — informe consolidado en PDF, compilado desde `FINAL_COMPARISON.tex` el 16-12-2026 a las 21:01:22.

No se regeneraron gráficas finales de residuos/evolución en este cierre. Las imágenes antiguas de `figures/` no forman parte de este informe.

## Archivos fuente

- `final_chi2_comparison.csv`, `final_model_comparison.json`
- `final_posterior_summary.csv`, `final_bestfit_parameters.csv`
- `convergence_uvhde_final.csv`, `convergence_lcdm_final.csv`
- `uvhde_final_stats.json`, `lcdm_final_stats.json`
- `uvhde_min.bestfit.txt`, `lcdm_min.bestfit.txt`
