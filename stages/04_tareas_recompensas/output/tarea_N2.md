# N2 — Juntar | revisión de tareas (Joaco)

Estado: auditada; evaluación en simulación con N=3 y N=5 completada. HER de Juntar pertenece a Nallib.

Sea c el centroide de las posiciones y σ = sqrt(mean(||pᵢ−c||²)), en mm. El objetivo deseado es (gₓ,gᵧ,R), con radio R entre 16 y 24 mm; el alcanzado es (cₓ,cᵧ,2σ). El criterio vigente es ||c−g|| ≤ R/4 y 2σ ≤ R. La recompensa es −(||c−g|| + max(0,2σ−R)/2)/20 + 1[éxito]. No hay variante rala en `GatherTask` del snapshot recibido. No se modificó este código ni el controlador.

El controlador manual actual arrastra al centro el robot **más cercano** al objetivo de los que están fuera de medio radio. Si no queda ninguno fuera de medio radio, estaciona un imán sobre el centro. Esto difiere del pastor propuesto inicialmente (el más lejano); se mide la implementación actual como referencia, no como óptimo. El segundo imán puede arrastrar parte del enjambre en otra dirección.

## Diagnóstico verificable de la métrica (sin simulación)

Meta (50,50), R=20; posiciones (48,50), (52,50), (50,48), (50,52), (71,50). El quinto robot está a 21 mm y queda afuera; el centroide es (54,2;50), distancia 4,2 mm ≤5 mm; 2σ ≈17,17 mm ≤20 mm. `is_success` devuelve True pero `fraction_inside` es 0,8. El test `test_gather_proxy_is_not_all_inside` reproduce este caso geométrico. Es evidencia de que el criterio actual no equivale a todos dentro, no evidencia de frecuencia de reward hacking durante entrenamiento. La observación de RMS facilita reetiquetado pero pierde información de valores extremos.

El protocolo guarda tanto `is_success` (para comparar con las corridas del equipo) como `fraction_inside` y `todos_dentro_final`. Se propone debatir si el criterio físico debe exigir todos dentro, sin cambiar retrospectivamente las corridas. También la versión densa no implementa el shaping por potencial definido en las referencias; discutirlo en el gate. No declarar N2 resuelto solamente por el proxy.

## Gate

`python scripts/evaluate_joaco.py baseline --case gather3` y `--case gather5`: cada uno 5 tandas ×20, con random pareado, trazas y métricas. Evaluaciones completadas. Revisar videos y evidencia de éxito real. Para RL vs baseline usar checkpoints de otros integrantes y las mismas 100 semillas de evaluación final (ver guía). La tabla de comparación distingue el porcentaje oficial del porcentaje de todos dentro al final.


## Resultados experimentales — 24/11/2026

| Métrica | N=3 | N=5 |
|---|---:|---:|
| Éxito manual | 34 % | 14 % |
| Éxito aleatorio | 13 % | 13 % |
| Robots dentro (manual) | 69,3 % | 63,8 % |
| Manual superior a aleatorio en retorno | 53 % | 58 % |

El gate del 95 % no fue alcanzado.
Pendiente comparación con políticas RL y revisión grupal
del criterio de éxito y de la recompensa.

## Diagnóstico exploratorio — 25/11/2026

Se ensayó en memoria la selección del robot más lejano (`argmax` en lugar de `argmin`), sin modificar el repositorio, sobre 100 escenarios por N (10000–10099). Éxito: 33 % (N=3) y 17 % (N=5); retorno medio −353,14 y −419,13; manual supera aleatorio en 64 % y 63 % de los pares. El gate sigue incumplido y la mejora de éxito no es clara respecto del original (34 % y 14 %). La salida de consola reportó fracción dentro de 33 % y 17 %, coincidente con éxito; sin CSV por episodio de esta prueba no es posible auditarlo. Se conserva el baseline original. No se afirma que el controlador sea la única causa del incumplimiento.

## Evaluación independiente nominal — 25/11/2026

Semillas 1000–1099, `make_env("gather", n_particles=N)`, sin cambios en física o recompensa.

| Métrica | N=3 | N=5 |
|---|---:|---:|
| Episodios | 100 | 100 |
| Éxito oficial (%) | 37 | 18 |
| Todos dentro al final (%) | 37 | 18 |
| Fracción media dentro (%) | 69,33 | 63,80 |
| Retorno medio | −394,34 | −450,86 |
| Pasos por episodio | 210,21 | 255,07 |
| Pasos hasta éxito (solo éxitos) | 57,32 | 50,39 |
| Distancia final centroide (mm) | 14,00 | 14,65 |
| Dispersión final (mm) | 18,00 | 22,63 |
| Indicador energético medio | 0,831 | 0,878 |
| Variación media de acciones | 0,303 | 0,362 |

Los 200 registros individuales confirman coincidencia entre éxito oficial y todos dentro al final. El contraejemplo geométrico anterior sigue siendo válido; no se observó en estas evaluaciones. Energía es un proxy y la variación de acciones es Δa² media, no una medida directa de consumo o suavidad física. Datos en `stages/06_evaluacion/output/joaco_baseline_gather_n3/` y `joaco_baseline_gather_n5/`. Metadatos: commit `53e44b7c72e03b97714c4880ea141fc559736159`, dirty=true; estado exacto no reconstruido. Pendiente recibir checkpoints y configuración de Nallib, comparar en condiciones compatibles y resolver el gate con el equipo.
