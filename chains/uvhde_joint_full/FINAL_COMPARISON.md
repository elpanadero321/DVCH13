# Comparación final UV-HDE vs ΛCDM

## Resumen

| Modelo | χ² Planck | χ² CC | χ² BAO | χ² Pantheon+ | χ² tardío | χ² total |
|---|---:|---:|---:|---:|---:|---:|
| uvhde | 2758.228800 | 15.280329 | 12.507074 | 1386.386400 | 1414.173800 | 4172.402600 |
| lcdm | 2760.370100 | 14.837326 | 17.425807 | 1388.016400 | 1420.279500 | 4180.649600 |

- Δχ² (UV-HDE − ΛCDM) = -8.247000
- ΔAIC = -8.247000
- ΔBIC = -8.247000
- Δk = 0; AIC y BIC se reducen a Δχ².

## Posteriores (media ± 1σ, 30% burn-in)

| Parámetro | UV-HDE | ΛCDM |
|---|---:|---:|
| H0 | 67.978489 ± 0.334224 | 68.036705 ± 0.385984 |
| Om | 0.308544 ± 0.004590 | 0.305914 ± 0.005022 |
| sigma8 | 0.817073 ± 0.006046 | 0.809015 ± 0.005869 |
| S8 | 0.828616 ± 0.009841 | 0.816932 ± 0.009730 |
| rd | 147.190808 ± 0.215475 | 147.384970 ± 0.216078 |
| ombh2 | 0.022408 ± 0.000134 | 0.022484 ± 0.000136 |
| omch2 | 0.119511 ± 0.000846 | 0.118457 ± 0.000841 |
| tau | 0.053044 ± 0.006917 | 0.058321 ± 0.007134 |
| ns | 0.966594 ± 0.003710 | 0.969073 ± 0.003586 |

## Mejor ajuste (minimización)

| Parámetro | UV-HDE | ΛCDM |
|---|---:|---:|
| H0 | 68.080688 | 67.744064 |
| Om | 0.306806 | 0.309694 |
| sigma8 | 0.819139 | 0.811170 |
| S8 | 0.828379 | 0.824171 |
| rd | 147.292740 | 147.303990 |
| Msn | -19.403222 | -19.429967 |

## Convergencia reportada

- UV-HDE: R-1 global final 0.045198; R-1 por parámetro <0.002.
- ΛCDM: R-1 global final 0.094330; R-1 por parámetro <0.005.
- Se detuvo el muestreo antes del umbral 0.03/0.01 por decisión explícita.

## Figuras

- `figures/uvhde_vs_lcdm_corner.png` (H0, Ωm, S8).
- `figures/uvhde_vs_lcdm_corner_extended.png` (H0, Ωm, σ8, S8, r_d).
