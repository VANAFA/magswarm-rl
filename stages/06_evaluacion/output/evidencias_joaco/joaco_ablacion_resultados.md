# Llevar: ablación de HER

Se compararon cinco políticas por variante, entrenadas durante 100.000 pasos en CPU, con las semillas 0–4. Las configuraciones archivadas de SAC Sparse y SAC + HER coinciden salvo el identificador y los parámetros de HER (cuatro objetivos muestreados, estrategia `future`). Ambas usan recompensa rala. Las evaluaciones periódicas usan las semillas 10000–10019; la evaluación independiente utiliza 1000–1099. Se comparan los checkpoints de 100.000 pasos.

| Métrica | SAC denso | SAC Sparse | SAC + HER |
|---|---:|---:|---:|
| Éxito periódico final (%) | 97 | 66 | 93 |
| Éxito independiente (%) | 98 | 74,4 | 97,4 |
| Desviación estándar entre semillas (pp) | 1,87 | 10,62 | 1,95 |
| Media recortada (tres centrales, %) | 98,33 | 71,67 | 97,33 |
| IC bootstrap 95 % de la media recortada | 96–99,67 | 66,33–87 | 95,33–99,33 |
| Pasos hasta éxito (solo éxitos) | 40,82 | 69,19 | 31,46 |
| Pasos por episodio (todos) | 46,00 | 128,28 | 38,44 |
| Indicador medio de energía | 0,356 | 0,407 | 0,296 |
| Variación media de acciones | 0,400 | 0,736 | 0,443 |
| Tiempo medio de corrida (min, con evaluaciones) | 20,93 | 22,73 | 21,42 |

Media recortada calculada con SciPy `trim_mean` al 25 % (con cinco semillas elimina una observación de cada extremo), bootstrap percentil de 50.000 réplicas, re-muestreando semillas y manteniendo fijos los escenarios. Es un análisis exploratorio, no el IQM fraccional exacto ni la comparación grupal oficial con rliable. Energía es un indicador adimensional, no joules.

A los 45.000 pasos, HER alcanzó 93 % de éxito periódico contra 44 % de SAC Sparse; a los 100.000 pasos, 93 % contra 66 %. En evaluación independiente, HER superó a SAC Sparse en las cinco semillas y la diferencia media fue de 23 puntos porcentuales. Los datos respaldan que el relabeling de objetivos mejora el aprendizaje con recompensa rala en este entorno y presupuesto. No demuestran una ventaja universal ni permiten afirmar superioridad de HER frente a SAC denso. SAC Sparse no alcanzó 90 % de éxito medio en ninguna evaluación periódica.

## Trazabilidad y limitaciones

Las corridas originales registran el commit `199bcb782adf0e548e88f5409acf6bcfdd2309a8`; las de SAC Sparse registran `7d2f73407c53f190649c8c499b0dc237da0e7fb1`. Cuatro de las cinco corridas Sparse registran `dirty=true` (causa no verificada). Los archivos de configuración coinciden en los factores controlados, y el diff restringido a src/, scripts/sac_joaco.py y configs/ confirmó únicamente la nueva configuración y validaciones de SAC Sparse. El estado sin commitear no fue reconstruido. Los intervalos reflejan variabilidad entre cinco semillas, no incertidumbre sobre toda la distribución de escenarios. No se reentrenó sobre el conjunto independiente.

Figura: `joaco_ablacion_her.png` (media ± desviación estándar entre semillas, no IC).
