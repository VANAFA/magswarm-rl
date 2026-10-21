# Etapa 05 — Entrenamiento (Layer 2)

Corre los experimentos de entrenamiento de la propuesta para una tarea definida en 04.

## Inputs

- Layer 4 (working): `../04_tareas_recompensas/output/tarea_<ID>.md`
- Layer 4 (working): `../01_propuesta/output/propuesta.md` (sólo sección 7: qué experimentos aplican a la tarea)
- Layer 4 (working): `output/registro_experimentos.md` (corridas anteriores)
- Layer 3 (reference): `references/algoritmos.md`
- Layer 3 (reference): `../../_config/convenciones.md`
- Layer 3 (reference): `../../_config/equipo.md` (hardware disponible)

## Process

1. Un YAML por experimento en `configs/`. Primero un *smoke test* corto (≈ 50 k pasos, 1 seed) por config.
2. Si el smoke test aprende algo, lanzar las seeds completas. Si no aprende, diagnosticar antes de buscar
   hiperparámetros: escala de la recompensa, observación normalizada, episodios demasiado largos, éxito imposible.
3. Implementación propia (SAC o PPO): validarla contra SB3 en N0 con las mismas seeds e hiperparámetros.
4. Registrar cada corrida en `output/registro_experimentos.md`: fecha, config, commit, seeds, resultado
   en una línea, decisión tomada.

## Outputs

- `registro_experimentos.md` → `output/` (se acumula, no se reescribe)
- checkpoints y logs → `../../runs/`

## Verify

- Toda corrida citada en el registro tiene su config y su commit.
- Ninguna conclusión sale de 1 sola seed.

## Review gate (humano)

Persona B presenta curvas de aprendizaje. El equipo decide qué corridas pasan a evaluación (06).
