# Ruteo de tareas (Layer 1)

| Si el pedido es…                                                        | Andá a                              |
|-------------------------------------------------------------------------|-------------------------------------|
| Cambiar el alcance, las tareas o las preguntas del proyecto             | `stages/01_propuesta/`              |
| Ecuaciones, parámetros físicos, unidades, tests contra solución analítica| `stages/02_modelo_fisico/`          |
| Implementar o arreglar el simulador / la API Gymnasium / el render      | `stages/03_entorno/`                |
| Definir una tarea nueva, una recompensa, un currículum o un baseline    | `stages/04_tareas_recompensas/`     |
| Entrenar, ajustar hiperparámetros, implementar un algoritmo             | `stages/05_entrenamiento/`          |
| Evaluar, comparar algoritmos, ablaciones, figuras                       | `stages/06_evaluacion/`             |
| Informe, slides, demo interactiva, preparación del oral                 | `stages/07_informe_defensa/`        |

Orden de ejecución: 01 → 02 → 03 → 04 → 05 → 06 → 07. Las etapas 04–06 se iteran
(volver a 04 para una tarea nueva y re-correr 05–06 sólo para esa tarea).

## Recursos compartidos (Layer 3)

- `_config/equipo.md` — integrantes, roles, fechas, hardware. Cargar en etapas 05 y 07.
- `_config/convenciones.md` — estilo de código, estructura de `src/`, seeds, logging. Cargar en 03–06.
- `_config/reglas_catedra.md` — evaluación y reglas de uso de IA. Cargar en 01 y 07.
- `shared/programa_materia.md` — temas del programa y cómo los cubre el proyecto. Cargar en 01, 05, 07.
- `shared/bibliografia.md` — referencias con qué tomamos de cada una. Cargar donde se cite algo.
- `shared/declaracion_ia.md` — log de asistencia de IA. Escribir en todas las etapas.

## Estado

| Etapa | Estado | Responsable |
|-------|--------|-------------|
| 01_propuesta | borrador listo para revisión del equipo | todos |
| 02_modelo_fisico | `modelo_fisico.md` y figuras de la física (03/12), pendiente review gate | Nallib (A) |
| 03_entorno | física del 01/12 en main (03/12), congelada; pendiente review gate (`output/reporte_entorno.md`) | Nallib (A) |
| 04_tareas_recompensas | pendiente | Persona C |
| 05_entrenamiento | pendiente | Persona B |
| 06_evaluacion | pendiente | Persona C |
| 07_informe_defensa | pendiente | todos |

Actualizá esta tabla al cerrar el review gate de cada etapa.
