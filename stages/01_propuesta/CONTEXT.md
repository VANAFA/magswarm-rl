# Etapa 01 — Propuesta (Layer 2)

Transforma la idea del equipo en una propuesta cerrada: alcance, tareas, preguntas, experimentos, plan.

## Inputs

- Layer 4 (working): idea del equipo (en la conversación, o en `output/idea.md` si existe)
- Layer 4 (working): `output/propuesta.md` si ya existe (en ese caso, revisar en vez de reescribir)
- Layer 3 (reference): `references/criterios_propuesta.md`
- Layer 3 (reference): `../../shared/programa_materia.md`
- Layer 3 (reference): `../../_config/reglas_catedra.md` (sección Evaluación)
- Layer 3 (reference): `../../shared/bibliografia.md` (sólo "Paper disparador" y "RL para control magnético")

## Process

1. Reformular la idea como un MDP: estado, acción, observación, dinámica, recompensa, episodio.
2. Identificar qué la hace difícil e interesante para RL. Si no hay algo difícil, rediseñar.
3. Proponer un currículum de tareas con alcance en tres niveles (mínimo / objetivo / extensión).
4. Mapear experimentos a temas del programa. Cada experimento responde una pregunta explícita.
5. Plan semanal por rol, con un hito de control a mitad de camino.
6. Listar decisiones abiertas para el equipo. No decidir por ellos lo que cambia el alcance.

## Outputs

- `propuesta.md` → `output/`

## Verify

- Toda tarea "núcleo" tiene al menos una métrica y un baseline no-RL.
- Todo experimento referencia una pregunta de la sección 6 o un tema del programa.
- El alcance mínimo cabe en ~4 semanas de 3 personas.

## Review gate (humano)

El equipo resuelve las "Decisiones abiertas", completa `_config/equipo.md` y edita `propuesta.md`.
Cuando el equipo la aprueba, la propuesta se congela; los cambios posteriores se hacen re-corriendo
esta etapa.
