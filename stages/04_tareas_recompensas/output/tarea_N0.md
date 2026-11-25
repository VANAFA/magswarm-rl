# N0 — Llevar | revisión de tareas (Joaco)

Estado: definición auditada en el snapshot del 21/11; evaluación en simulación completada.

- `make_env("reach")`: un robot, 300 pasos máximo, 0,05 s por paso, observación `Dict` con 441 componentes de `observation` (9 del actuador + 3×12²), objetivo alcanzado y deseado de 2 componentes en mm. Acciones continuas normalizadas de 4 componentes: frecuencia del motor, velocidad XY, aproximación Z.
- Distancia d = ||p₀ − g||₂. Éxito d ≤ 5 mm. Objetivo aleatorio dentro del margen de 20 mm, inicialmente separado más de 10 mm del robot (salvo fallback del muestreo). `terminated` si éxito; `truncated` si se alcanza el límite de pasos; ambos pueden coincidir.
- Recompensa densa vigente: −d/20 + 1[d≤5]. Rala: 0 si éxito, −1 en otro caso. Penalizaciones de energía/suavidad desactivadas por defecto. Ambas tienen idéntico criterio de éxito.
- HER: `achieved_goal` = posición del robot; `desired_goal` = posición deseada. `compute_reward` es vectorizable. Un objetivo alcanzado reetiquetado consigo mismo produce recompensa rala 0. No se modificó `terminate_on_success`: SB3 HER recalcula recompensa pero conserva los indicadores de fin de las transiciones originales; discutir esta limitación antes de modificar el entorno compartido.
- Controlador manual: toma el imán más próximo al robot, apunta 6 mm por delante en dirección a la meta (o directamente a la meta si está cerca), ganancia 3, motor detenido, acercamiento máximo y velocidades normalizadas y saturadas. Usa estado verdadero, no sólo observación del agente; respeta dinámica y límites por `env.step`.

## Gate de etapa 04

Ejecutar `scripts/evaluate_joaco.py baseline --case reach` (5 tandas de 20 episodios). El script guarda éxito, retorno, distancia final, pasos, energía, suavidad, comparación con acciones aleatorias sobre las mismas semillas, trazas y figura ilustrativa. Las métricas y pares ya fueron medidos; queda la revisión grupal del gate. No usar los números del reporte de física anterior como resultados nuevos.

## Riesgos y decisiones

La recompensa densa no es shaping por potencial: es distancia absoluta más bono, mientras que el shaping de la referencia es r' = r + γΦ(s') − Φ(s). No se puede afirmar invariancia de política óptima para la recompensa vigente. Con γ=0,98 y terminaciones, una implementación de shaping exige tratar el potencial terminal y las truncaciones correctamente. La regla más reciente del equipo pide `make_env("reach")` sin cambios; se conserva esta versión para no invalidar la comparación y se deja la discrepancia para revisión del gate. El retorno denso puede favorecer episodios cortos y el control debe verificarse por éxito y video, no sólo por reward.


## Resultados experimentales — 24/11/2026

- Controlador manual: 97 % de éxito.
- Política aleatoria: 21 % de éxito.
- Manual superior a aleatorio en retorno: 93 % de pares.
- Gate requerido: 95 %. No alcanzado.
- Evaluación independiente: manual 96 %, SAC 98 %, SAC + HER 97,4 %, SAC Sparse 74,4 %.

Se conserva la recompensa original para garantizar la
comparabilidad entre algoritmos. Pendiente revisión grupal.

## Cierre individual — 25/11/2026

El gate permanece incumplido (93 % frente a 95 %). No se altera la recompensa ni el baseline para forzar su aprobación. La comparación original cambia recompensa y HER; el control adicional SAC Sparse permite aislar el uso de HER con recompensa rala. Ver `joaco_ablacion_resultados.md` en evidencias de etapa 06. Pendiente decisión grupal sobre el gate y shaping por potencial.
