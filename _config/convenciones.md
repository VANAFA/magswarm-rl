# Convenciones técnicas (Layer 3)

## Stack

- Python 3.11+, `gymnasium`, `numpy` (opcional `numba` o `jax` si la simulación es cuello de botella).
- `stable-baselines3` + `sb3-contrib` para algoritmos de referencia (PPO, SAC, TD3, HER, gSDE vía `use_sde=True`).
- Al menos un algoritmo implementado por el equipo en estilo CleanRL (un archivo, sin abstracciones)
  y validado contra la versión de SB3 en la misma tarea.
- `pygame` para render interactivo y demo; `matplotlib` para figuras.
- `pytest` para tests de física y API.

## Estructura de `src/`

```
src/magswarm/
├── physics.py      campos, fuerzas, integrador (sin dependencias de gymnasium)
├── env.py          MagSwarmEnv(gymnasium.Env), parametrizado por un TaskSpec
├── tasks.py        TaskSpec: goal sampling, reward, success, termination
├── baselines.py    controladores scripteados y MPC
├── render.py       render rgb_array / human
└── algos/          implementaciones propias
scripts/            train.py, evaluate.py, demo.py
configs/            un YAML por experimento
tests/              test_physics.py, test_env.py
runs/               (gitignored) logs y checkpoints
```

## Reglas

- Física en unidades **adimensionales** (longitud en radios de partícula o lado de mesa; ver etapa 02).
- Todo experimento se lanza desde un YAML en `configs/` y registra: commit, seed, config completa.
- Mínimo **5 seeds** por punto de comparación que vaya al informe. Reportar media ± IC 95 %
  (o IQM con bootstrap, como en `rliable`).
- `check_env` de Gymnasium tiene que pasar antes de entrenar nada.
- Nada de notebooks como fuente de verdad: los notebooks sólo leen `runs/` y grafican.
