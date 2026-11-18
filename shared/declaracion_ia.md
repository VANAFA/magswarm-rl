# Declaración de uso de IA y fuentes externas

Registro de todo lo que una IA produjo o modificó en el proyecto, y de toda fuente externa de código.
La etapa 07 lo incorpora al informe.

| Fecha | Asistente (de quién) | Qué hizo | Archivos |
|-------|----------------------|----------|----------|
| 2026-11-05 | Nemo — Claude Opus 5.5 (VANAFA) | Creó el canal de coordinación entre asistentes y este registro; sacó `CLAUDE.md` del repo (gitignore) | `shared/canal_claudes.md`, `shared/declaracion_ia.md`, `.gitignore` |
| 2026-11-05 | tp-final-77 — Claude Fable 5.1 y Claude Opus 5.5 (VANAFA) | Etapa 03: física (imanes fijos que giran, robots imantados con rodadura y partículas blandas), tareas N0/N2, `MagSwarmEnv`, render pygame (estilos "dark" y "paper"), baselines scripteados, demo interactiva, tests, reporte y gifs; actualizó la API de referencia al pedido de imanes fijos. Investigó entornos existentes (ninguno reutilizable entero) y el paper de Yang et al. 2024 (fulltext inaccesible, HTTP 403). Revisión humana pendiente | `src/magswarm/`, `scripts/demo.py`, `tests/`, `pyproject.toml`, `stages/03_entorno/output/`, `stages/03_entorno/references/api_entorno.md`, `README.md`, `CONTEXT.md` |
| 2026-11-15 | Darla — Claude Opus 5.5 (Santiago Groba) | A pedido de Santi, implementó el PPO propio estilo CleanRL (actor-crítico gaussiano, GAE, pérdida recortada, entornos en paralelo, evaluación cada 5.000 pasos y CSV), con comentarios para estudiarlo, y corrió las semillas 0 a 4 en Llevar (las 1 a 4 el 2026-11-18). Revisión humana pendiente | `scripts/ppo_propio.py`, `stages/05_entrenamiento/output/curvas/ppo_propio_s0.csv` a `ppo_propio_s4.csv` |

## Fuentes externas de código

| Fuente | Licencia | Qué se tomó | Dónde |
|---|---|---|---|
| Farama MPE2, `mpe2/_mpe_utils/simple_env.py` (https://github.com/Farama-Foundation/MPE2) | MIT | Patrón de render pygame: superficie fuera de pantalla, ventana sólo en modo `human`, `rgb_array` vía `surfarray.pixels3d` transpuesto. Reescrito, no copiado | `src/magswarm/render.py` |
| Gymnasium, `envs/box2d/lunar_lander.py` (https://github.com/Farama-Foundation/Gymnasium) | MIT | Convención `metadata` / `render()` / `close()` | `src/magswarm/env.py`, `render.py` |
