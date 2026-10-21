# Etapa 03 — Entorno (Layer 2)

Transforma la especificación física en un entorno Gymnasium probado, en `src/magswarm/`.

## Inputs

- Layer 4 (working): `../02_modelo_fisico/output/modelo_fisico.md`
- Layer 4 (working): `../01_propuesta/output/propuesta.md` (sólo sección 4: acción, observación, episodio)
- Layer 3 (reference): `references/api_entorno.md`
- Layer 3 (reference): `../../_config/convenciones.md`

## Process

1. `physics.py`: campos, fuerzas e integrador, vectorizados sobre partículas, sin dependencias de Gymnasium.
2. `tests/test_physics.py`: todos los tests listados en `modelo_fisico.md`. Tienen que pasar antes del paso 3.
3. `env.py`: `MagSwarmEnv` según `references/api_entorno.md`. Las tareas se inyectan con un `TaskSpec`;
   en esta etapa alcanza con un `TaskSpec` trivial (N0 con recompensa −distancia).
4. `render.py`: modos `rgb_array` y `human`. Dibujar fuentes (color según la polaridad), partículas, objetivo
   y, opcionalmente, el mapa de ‖B‖².
5. `tests/test_env.py`: `check_env`, determinismo con seed y espacios correctos.
6. Medir pasos por segundo con N ∈ {1, 10, 40} y anotarlos.

## Outputs

- Código en `../../src/` (fuera del workspace de etapas; es el producto)
- `reporte_entorno.md` → `output/`: qué se implementó, tests y resultados, throughput, desvíos respecto de
  la especificación, video o gif de acciones aleatorias.

## Verify

- `pytest` en verde. `check_env` sin warnings.
- Throughput ≥ 2 000 pasos/s por proceso con N = 10 (si no se alcanza, anotarlo y proponer `numba`).

## Review gate (humano)

Ver el video con acciones aleatorias y con el baseline analítico de N0. Si la física "se ve mal", volver a 02.
