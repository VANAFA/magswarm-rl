# Llevar — robustez frente a cambios de fricción

## Protocolo

Se evaluaron los checkpoints `last_model.zip` de las cinco semillas de cada algoritmo y el controlador manual, sin actualizar pesos. Se utilizaron las mismas 100 semillas de entorno (1000–1099) en cada política y condición. El coeficiente de fricción de deslizamiento nominal del código original es 0,35 (`PhysicsParams.friction`); se ensayaron 0,28 y 0,42 (±20 %). Los valores son perturbaciones experimentales simuladas, no mediciones físicas. Se verificaron los metadatos y la coincidencia de los resúmenes con los episodios de las 32 evaluaciones nuevas (3.200 episodios). Se incorporaron 1.600 episodios nominales de las evaluaciones anteriores, sin incluir el checkpoint de diagnóstico.

## Resultados

| Controlador | Fricción | Éxito (%) | DE entre semillas (pp) | Pasos/episodio | Pasos hasta éxito | Energía media | Variación de acciones | Distancia final (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Manual | 0,28 | 96,0 | — | 73,18 | 63,73 | 0,668 | 0,137 | 4,79 |
| SAC denso | 0,28 | 96,0 | 2,74 | 49,81 | 39,39 | 0,352 | 0,496 | 5,00 |
| SAC + HER | 0,28 | 94,8 | 4,97 | 49,05 | 35,29 | 0,312 | 0,628 | 7,05 |
| SAC Sparse | 0,28 | 77,2 | 10,33 | 116,03 | 61,70 | 0,383 | 0,795 | 15,34 |
| Manual | 0,35 | 96,0 | — | 77,67 | 68,41 | 0,692 | 0,093 | 4,74 |
| SAC denso | 0,35 | 98,0 | 1,87 | 46,00 | 40,82 | 0,356 | 0,400 | 4,93 |
| SAC + HER | 0,35 | 97,4 | 1,95 | 38,44 | 31,46 | 0,296 | 0,443 | 6,42 |
| SAC Sparse | 0,35 | 74,4 | 10,62 | 128,28 | 69,19 | 0,407 | 0,736 | 16,81 |
| Manual | 0,42 | 96,0 | — | 80,64 | 71,50 | 0,705 | 0,084 | 4,78 |
| SAC denso | 0,42 | 95,4 | 2,51 | 56,92 | 45,20 | 0,354 | 0,370 | 5,59 |
| SAC + HER | 0,42 | 96,8 | 2,77 | 44,72 | 36,28 | 0,332 | 0,352 | 6,78 |
| SAC Sparse | 0,42 | 58,4 | 8,96 | 173,62 | 83,59 | 0,433 | 0,634 | 22,81 |

Los pasos hasta el éxito se promedian sobre todos los episodios exitosos de cada grupo. Las otras métricas por episodio incluyen éxitos y fallos. El indicador de energía es adimensional; no mide joules. La desviación estándar describe variabilidad entre cinco políticas entrenadas, no un intervalo de confianza; el manual es un único controlador, por lo que no corresponde calcular esa dispersión.

![Robustez frente a cambios de fricción](joaco_robustez_friccion.png)

## Interpretación

- SAC denso pierde 2,0 y 2,6 puntos porcentuales respecto de la condición nominal. SAC + HER pierde 2,6 y 0,6 pp. Ambos mantienen éxito promedio superior al 94 % en las tres condiciones.
- SAC Sparse cae 16 pp al aumentar la fricción; las cinco semillas empeoran (−10, −17, −13, −18 y −22 pp). En esa condición HER supera a SAC Sparse por 38,4 pp. Esta es evidencia descriptiva del desempeño ante la perturbación, no una garantía universal de robustez.
- SAC + HER es el más rápido entre episodios exitosos y tiene el menor indicador energético en las tres condiciones. El controlador manual mantiene 96 % de éxito, aunque su velocidad y suavidad cambian; conserva las acciones más suaves.
- Evaluar sin reentrenar una política en una dinámica modificada ilustra transferencia zero-shot dentro del simulador. No equivale a transferencia a hardware real ni prueba robustez frente a otras perturbaciones. No se realizaron pruebas de significancia para estas comparaciones. Las mismas semillas de entorno se reutilizan entre políticas y condiciones; no deben tratarse como observaciones independientes para inferencia estadística.

## Trazabilidad y limitaciones

Los resultados originales se encuentran en `stages/06_evaluacion/output/joaco_ood_*` y los nominales en las carpetas `joaco_*_last` y `joaco_baseline_reach`. El CSV `joaco_robustez_resumen.csv` contiene los agregados. Todas las evaluaciones nuevas registran el commit `7d2f73407c53f190649c8c499b0dc237da0e7fb1` con `dirty=true`; la opción `--friction` se agregó antes de ejecutarlas. Las corridas originales de SAC y HER registran `199bcb782adf0e548e88f5409acf6bcfdd2309a8`, mientras que las de SAC Sparse registran el commit posterior. El diff restringido a src/, scripts/sac_joaco.py y configs/ confirmó que no hubo cambios commiteados de dinámica o recompensa entre esos commits; no reconstruye archivos sin commitear. Los metadatos confirman los parámetros solicitados, no constituyen por sí solos una medición independiente de la fricción efectiva del motor de física.
