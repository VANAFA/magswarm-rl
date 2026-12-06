# Equipo (Layer 3)

Coordina: Santiago Groba. Las tareas de cada semana están también como issues asignados en GitHub.

| Rol | Persona (GitHub) | Responsabilidad principal | Etapas que lidera |
|-----|------------------|---------------------------|-------------------|
| A — Física y entorno | Nallib Fadel (`VANAFA`) | modelo magnético, simulador, tests, render, velocidad | 02, 03 |
| B — Algoritmos y entrenamiento | Santiago Groba (`Santi2065`) | PPO propio, infraestructura de corridas, coordinación | 05 |
| C — Tareas y evaluación | Joaquín Di Cola (`joaco1212004`) | recompensas, criterio de éxito, controlador escrito a mano, protocolo de evaluación | 04, 06 |
| D — Resultados, demo e informe | Cipriano (`CiprianoOss`) | figuras, videos, demo del oral, armado del informe | 07 |

Todos: revisión de cada gate, informe y oral (en el oral cualquiera puede ser preguntado por cualquier parte).

## Algoritmo de cada uno

| Persona | Algoritmo | Rama |
|---------|-----------|------|
| Santi | PPO propio, desde cero (estilo CleanRL) | `algo-santi` |
| Joaco | SAC y SAC + HER de Stable-Baselines3 (HER en Llevar) | `algo-joaco` |
| Cipriano | PPO de Stable-Baselines3 (también valida el PPO propio); comparación con rliable | `algo-cipriano` |
| Nallib | SAC + HER de Stable-Baselines3 en Juntar, después de arreglar HER en Juntar | `algo-nallib` |

## Pedidos del profe (respuesta a la propuesta, 16/11)

- HER desde el principio: SAC + HER en Llevar ya (ahí funciona); en Juntar, apenas esté el arreglo.
- Comparar con [rliable](https://github.com/google-research/rliable), sobre todo RL contra el controlador a mano.
- 5 semillas con intervalo de confianza: aprobado.

Alcance: el núcleo es Llevar y Juntar. El tercer objetivo de la propuesta ("camino definido") queda como extra.

## Reglas para que los algoritmos se puedan comparar

- Tarea: Llevar, con `make_env("reach")` sin cambiar nada.
- Presupuesto: 100.000 pasos de entorno.
- Evaluación cada 5.000 pasos: 20 episodios con la acción media (sin azar), sobre las semillas de evaluación
  10.000 a 10.019. Se anota el % de éxito y el retorno medio.
- Semillas de entrenamiento: 0 a 4 (primero la 0).
- CSV en `stages/05_entrenamiento/output/curvas/<algoritmo>_s<semilla>.csv` con columnas
  `pasos,exito,recompensa_media`. Ejemplo: `scripts/ppo_propio.py` en la rama `algo-santi`.
  En Juntar el nombre lleva `_gather`: `<algoritmo>_gather_s<semilla>.csv`.
- SAC + HER: observación `Dict` sin aplanar, `MultiInputPolicy` y recompensa rala
  (`make_env("reach", task_kwargs={"sparse": True})`). Se compara por % de éxito, igual que el resto.
- Controlador a mano: mismo protocolo y mismo CSV (`baseline_s<k>.csv`, una fila con `pasos` = 0).
  Como no entrena, la "semilla" k es la tanda de episodios con semillas de entorno 10.000 + 20·k a 10.019 + 20·k.
- Comparación final con rliable: IQM del éxito final con IC 95 % (bootstrap estratificado) y perfiles de desempeño.
- Hiperparámetros iniciales: `stages/05_entrenamiento/references/algoritmos.md`.
- Cada uno trabaja en su rama y abre un PR a `main`.

## Calendario

Los jueves hay checkpoint en la clase de tutorial, con los 4 y el profe.

| Jueves | Santi | Nallib | Joaco | Cipriano | En clase |
|--------|-------|--------|-------|----------|----------|
| 19/11 | PPO propio en Llevar, semillas 0 a 4 | Arreglar los 2 errores del entorno | Leer `tasks.py` y `baselines.py`; SAC en Llevar | Leer el reporte del entorno y armar las secciones del informe; PPO de SB3 en Llevar | Nallib explica el entorno; cada uno muestra su curva |
| 26/11 | Validar el PPO propio contra el de SB3 | Prioridad 1: arreglo de HER en Juntar (si no llegó el 19/11); SAC + HER en Juntar; entorno más rápido y congelado | SAC + HER en Llevar; controlador a mano con el mismo protocolo y CSV, en Llevar y en Juntar (3 y 5 robots) | Script de rliable con los CSV que haya; video de Llevar | Llevar: SAC, SAC + HER, PPO y controlador a mano comparados con rliable |
| 3/12 (control) | PPO contra SAC en Juntar | Sección del entorno en el informe | RL contra el controlador a mano en Juntar | Figuras de las comparaciones; guion de la demo | Si Juntar no aprende, decidir con el profe cómo achicarlo |
| 10/12 | Corridas finales; sección de algoritmos | Figuras de la física | Sección de resultados | Informe completo; demo final | Ensayo del oral: cada uno explica una parte que no hizo |

Semana del 14/12: correcciones y entrega.

## Fechas

- Inicio: 2026-10-21
- Entrega del PF: _(confirmar con la cátedra)_ — supuesto: semana del 2026-12-14
- Oral: _(confirmar con la cátedra)_

## Hardware y herramientas

- GPU: _(completar)_
- CPU para entornos vectorizados: _(completar)_
- Repo: https://github.com/VANAFA/magswarm-rl
- Tracking: CSV en `stages/05_entrenamiento/output/curvas/`


## Actualización de cierre — 06/12/2026

El calendario anterior se conserva como registro histórico de planificación.

- Fecha de entrega: 06/12/2026.
- Coordinación del cierre e integración final: Joaquín Di Cola.
- Santiago Groba dejó la materia durante el desarrollo; se preservan sus contribuciones al código.
- Alcance definitivo: control posicional (Reach) y agrupamiento (Gather).
- Física definitiva: 01/12/2026, con optimización compilada del 03/12.
- Entrenamientos y evaluaciones experimentales completados.
- Comparaciones estadísticas reproducidas correctamente.
- Verificación técnica: 44 tests aprobados.
