# N2 — Juntar | revisión de tareas (Joaco)

Estado: auditada; evaluación en simulación con N=3 y N=5 completada. HER de Juntar pertenece a Nallib.

Sea c el centroide de las posiciones y σ = sqrt(mean(||pᵢ−c||²)), en mm. El objetivo deseado es (gₓ,gᵧ,R), con radio R entre 16 y 24 mm; el alcanzado es (cₓ,cᵧ,2σ). El criterio vigente es ||c−g|| ≤ R/4 y 2σ ≤ R. La recompensa es −(||c−g|| + max(0,2σ−R)/2)/20 + 1[éxito]. La variante rala de `GatherTask`, incorporada por Nallib, devuelve 0 si hay éxito y −1 en caso contrario. No se modificó este código ni el controlador.

El controlador manual actual arrastra al centro el robot **más cercano** al objetivo de los que están fuera de medio radio. Si no queda ninguno fuera de medio radio, estaciona un imán sobre el centro. Esto difiere del pastor propuesto inicialmente (el más lejano); se mide la implementación actual como referencia, no como óptimo. El segundo imán puede arrastrar parte del enjambre en otra dirección.

## Diagnóstico verificable de la métrica (sin simulación)

Meta (50,50), R=20; posiciones (48,50), (52,50), (50,48), (50,52), (71,50). El quinto robot está a 21 mm y queda afuera; el centroide es (54,2;50), distancia 4,2 mm ≤5 mm; 2σ ≈17,17 mm ≤20 mm. `is_success` devuelve True pero `fraction_inside` es 0,8. El test `test_gather_proxy_is_not_all_inside` reproduce este caso geométrico. Es evidencia de que el criterio actual no equivale a todos dentro, no evidencia de frecuencia de reward hacking durante entrenamiento. La observación de RMS facilita reetiquetado pero pierde información de valores extremos.

El protocolo guarda tanto `is_success` (para comparar con las corridas del equipo) como `fraction_inside` y `todos_dentro_final`. Se propone debatir si el criterio físico debe exigir todos dentro, sin cambiar retrospectivamente las corridas. También la versión densa no implementa el shaping por potencial definido en las referencias; discutirlo en el gate. No declarar N2 resuelto solamente por el proxy.

## Gate

`python scripts/evaluate_joaco.py baseline --case gather3` y `--case gather5`: cada uno 5 tandas ×20, con random pareado, trazas y métricas. Evaluaciones completadas. La comparación definitiva utiliza rliable sobre las curvas periódicas disponibles, separando N=3 y N=5. La evaluación independiente de 100 escenarios por política no se repitió para Juntar con la nueva física. El éxito oficial no implica necesariamente que todos los robots estén dentro del objetivo.

## Resultados experimentales — 05/12/2026

Física del 01/12, con simulación compilada del 03/12.

| Métrica | N=3 | N=5 |
|---|---:|---:|
| Éxito manual | 30 % | 11 % |
| SAC + HER | 100 % | 100 % |
| IQM manual | 28,3 % | 10 % |
| IQM SAC + HER | 100 % | 100 % |
| Manual superior a aleatorio en retorno | 51 % | 41 % |

El gate del 95 % no fue alcanzado.
La comparación mediante rliable se guarda en
`stages/06_evaluacion/output/comparacion_juntar_n3/`
y `comparacion_juntar_n5/`.

Se conserva el controlador original. La variante rala de
la recompensa está disponible para HER. El criterio de
éxito basado en centroide y dispersión sigue siendo un proxy
geométrico y no exige sostener el éxito.

Los resultados de la física anterior quedan en el historial de Git.
