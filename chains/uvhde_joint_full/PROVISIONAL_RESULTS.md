# Resultados provisionales UV-HDE — 28 de noviembre de 2026, 18:50 UTC

> **ESTADO: NO CONVERGIDO.** Las medias y dispersiones de la sección 4 son exploratorias y no deben citarse como errores posteriores definitivos. No hay todavía corner final, `Delta chi2` global final ni tabla `±1 sigma` válida. UV-HDE sigue muestreando y LCDM aún no comienza en la nueva comparación.

## 1. Resultados matemáticos ya verificados

- 23 pruebas locales aprobadas y una omitida por faltar productos MCMC completos.
- Fondo CAMB frente a la solución algebraica UV-HDE: error máximo `3.964e-4` en `E²` hasta `z=10` y `2.173e-3` hasta `z=1089.92`.
- Cruce fiducial `w=-1`: `z=0.4014` en el motor original y `z=0.401606` con las densidades CAMB del preflight.
- Preflight UV-HDE: `sigma8=0.81917832`, `S8=0.83966565`, `r_d=147.10279229 Mpc`.
- Preflight LCDM: `sigma8=0.81122936`, `S8=0.83151789`, `r_d=147.10271687 Mpc`.
- Las cuatro likelihoods Planck —TT/TE/EE, low-l, lowE y lensing— pasaron sus autocomprobaciones `clik`.

Valores fiduciales locales anteriores: `w_eff(0)=-0.8692`, `z_acc=0.7532`, edad `13.767 Gyr`, `epsilon_Pl=1.6533e-123`, `a_min=1.9738e-32`.

## 2. Comparación fiducial real, sin minimizar

Mismos parámetros fiduciales y nuisance en ambos modelos:

| Componente | UV-HDE | LCDM | UV − LCDM |
|---|---:|---:|---:|
| Planck | 2799.5425 | 2773.3723 | +26.1702 |
| CC | 15.1748 | 14.9163 | +0.2585 |
| DESI BAO | 13.8690 | 21.0239 | −7.1549 |
| Pantheon+ | 1388.0551 | 1416.7580 | −28.7029 |
| Total tardío | 1417.0989 | 1452.6982 | −35.5993 |
| **Total conjunto** | **4216.6414** | **4226.0705** | **−9.4291** |

Este punto no es un ajuste ni sustituye a los mínimos globales.

## 3. Ajuste tardío optimizado ya guardado previamente

Dataset: 1623 observables = 31 CC + 12 DESI DR1 + 1580 Pantheon+.

| Modelo | chi2_min | AIC | BIC |
|---|---:|---:|---:|
| LCDM | 1416.51 | 1424.51 | 1446.08 |
| UV-HDE | 1413.38 | 1421.38 | 1442.94 |

Diferencias UV-HDE − LCDM:

```text
Delta chi2 = -3.13
Delta AIC  = -3.13
Delta BIC  = -3.14
Delta k    = 0
```

Interpretación: evidencia tardía positiva pero modesta, no validación CMB global.

## 4. Estado MCMC conjunto actual

```text
Proceso: activo
Cadenas UV-HDE: 4
Aceptados por cadena: 4423, 4293, 4222, 4459
Total aceptado: 17397
Pasos ponderados totales: 123433
Aceptación Cobaya: 0.141037
LCDM: todavía no iniciado
Convergencia: no alcanzada
```

Historia Cobaya:

| N | Fecha UTC | Aceptación | R-1 |
|---:|---|---:|---:|
| 11493 | 2026-11-27 20:35:41 | 0.142399 | 216.9338 |
| 16869 | 2026-11-28 14:05:39 | 0.141037 | 195.1656 |

`R-1` disminuyó, pero continúa extremadamente alto frente al objetivo `<0.01`. El diagnóstico independiente de la segunda mitad también muestra dispersión entre cadenas; los mayores `R-hat − 1` recientes son aproximadamente `1.75` para `galf_TE_A_100`, `1.14` para `ln10As` y `1.11` para `sigma8`.

### Resumen exploratorio NO convergido

Se descartó el 30% inicial solo para esta instantánea. La columna “dispersión” no es un error posterior válido mientras las cadenas no converjan.

| Parámetro | Media exploratoria | Dispersión exploratoria | Mediana | q16 | q84 |
|---|---:|---:|---:|---:|---:|
| H0 | 67.9897 | 0.3288 | 67.9584 | 67.6673 | 68.3255 |
| Omega_m | 0.308194 | 0.004557 | 0.308290 | 0.304050 | 0.312811 |
| sigma8 | 0.817125 | 0.004612 | 0.817108 | 0.812647 | 0.821600 |
| S8 | 0.828209 | 0.009859 | 0.829843 | 0.819125 | 0.837584 |
| r_d [Mpc] | 147.2337 | 0.2158 | 147.2298 | 147.0167 | 147.4374 |
| Msn | -19.40605 | 0.01023 | -19.40681 | -19.41585 | -19.39592 |

Archivo asociado: `provisional_posterior_unconverged.csv`.

## 5. Mejor muestra UV-HDE encontrada hasta ahora

| Parámetro / chi² | Valor |
|---|---:|
| H0 | 68.247009 |
| ombh2 | 0.022491 |
| omch2 | 0.119110 |
| tau | 0.054058 |
| ln10As | 3.044427 |
| ns | 0.970278 |
| Msn | -19.401628 |
| Omega_m | 0.305401 |
| sigma8 | 0.818153 |
| S8 | 0.825486 |
| r_d [Mpc] | 147.203890 |
| chi2 Planck | 2768.0047 |
| chi2 CC | 15.3190 |
| chi2 BAO | 12.7116 |
| chi2 SNe | 1387.1008 |
| chi2 tardío | 1415.1314 |
| **chi2 total** | **4183.1361** |

Archivo asociado: `provisional_best_sample_uvhde.csv`.

Comparación orientativa con el mínimo LCDM conjunto anterior del repositorio (`alpha_joint_lcdm_min.bestfit.txt`):

```text
chi2 LCDM anterior = 4178.5863
mejor muestra UV − LCDM anterior = +4.5498
```

Esta diferencia no es el `Delta chi2` final: falta minimizar UV-HDE, ejecutar LCDM con exactamente la nueva likelihood y minimizar ambos.

## 6. Lectura científica provisional

- La nueva fórmula está bien implementada y reproduce el fondo exacto con precisión alta.
- Los datos tardíos favorecen UV-HDE en el ajuste optimizado anterior.
- En el MCMC actual, UV-HDE mejoró mucho Planck respecto a su valor fiducial y sigue siendo competitivo globalmente.
- Todavía no puede afirmarse que supere a LCDM: la mejor muestra actual queda aproximadamente 4.55 unidades por encima del mínimo LCDM anterior.
- La convergencia sigue siendo insuficiente. Los valores exploratorios no son resultados publicables.
- CAMB utiliza PPF para las perturbaciones oscuras. El análisis evalúa UV-HDE+PPF, no una implementación perturbativa independiente y exacta del Cuscuton Generalizado.

Los productos finales se generarán únicamente después de `R-1<0.01`, `R-hat−1<0.02`, `ESS>100`, minimización de ambos modelos y comparación global reproducible.
