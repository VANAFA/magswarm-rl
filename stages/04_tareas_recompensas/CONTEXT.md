# Etapa 04 — Tareas, recompensas y baselines (Layer 2)

Para cada tarea del currículum: `TaskSpec` + recompensa + criterio de éxito + baseline no-RL.
Se corre una vez por tarea (N0, N2, N4, …).

## Inputs

- Layer 4 (working): `../01_propuesta/output/propuesta.md` (secciones 5, 7 (baselines) y 8)
- Layer 4 (working): `../03_entorno/output/reporte_entorno.md`
- Layer 4 (working): `output/` de corridas anteriores de esta etapa (tareas ya definidas)
- Layer 3 (reference): `references/diseno_recompensas.md`
- Layer 3 (reference): `../../_config/convenciones.md`

## Process

1. Escribir el `TaskSpec` en `src/magswarm/tasks.py`: muestreo de objetivos, recompensa (densa y rala),
   éxito, terminación.
2. Implementar el baseline de la tarea en `src/magswarm/baselines.py` y medir su desempeño con el protocolo
   de la etapa 06 (≥ 100 episodios).
3. Verificar a mano la recompensa: un episodio del baseline y uno aleatorio, graficando la recompensa
   acumulada y la métrica de éxito. Tienen que estar ordenados igual.
4. Si la tarea usa BC, generar el dataset de demostraciones con el baseline.

## Outputs

- `tarea_<ID>.md` → `output/` (definición formal, recompensa, éxito, desempeño del baseline, riesgos de
  reward hacking)
- `demos_<ID>.npz` → `../../runs/` (si aplica)

## Verify

- La recompensa ordena correctamente baseline > aleatorio en ≥ 95 % de pares de episodios.
- La recompensa densa de N0/N2 usa shaping por potencial (no cambia la política óptima).

## Review gate (humano)

Persona C muestra el baseline funcionando. El equipo decide si la tarea está lista para entrenar.
