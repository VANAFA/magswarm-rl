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
- `_config/reglas_catedra.md` — evaluación y requisitos académicos. Cargar en 01 y 07.
- `shared/programa_materia.md` — temas del programa y cómo los cubre el proyecto. Cargar en 01, 05, 07.
- `shared/bibliografia.md` — referencias con qué tomamos de cada una. Cargar donde se cite algo.
- `shared/fuentes_externas.md` — fuentes externas de código y sus licencias.

## Estado al 06/12/2026

| Etapa | Estado |
|---|---|
| 01_propuesta | Registro histórico; alcance definitivo en equipo.md |
| 02_modelo_fisico | Modelo físico y validación documentados |
| 03_entorno | Implementado y verificado |
| 04_tareas_recompensas | Implementadas y evaluadas; limitaciones documentadas |
| 05_entrenamiento | Corridas oficiales completadas |
| 06_evaluacion | Resultados consolidados y comparaciones reproducidas |
| 07_informe_defensa | Informe final completado; defensa pendiente |

## Verificación técnica

- 44 tests automatizados aprobados.
- Instalación limpia con Python 3.12 y PyTorch CPU verificada.
- Dependencias compatibles.
- Comparaciones estadísticas reproducidas.
- Resultados preliminares separados en archive/.

Los estados anteriores describen el avance técnico y no implican
la aprobación formal de los review gates por parte de la cátedra.
