# Etapa 06 — Evaluación (Layer 2)

Transforma las corridas seleccionadas en resultados comparables, figuras y análisis de estrategias.

## Inputs

- Layer 4 (working): `../05_entrenamiento/output/registro_experimentos.md` (sólo corridas marcadas para evaluar)
- Layer 4 (working): `../04_tareas_recompensas/output/tarea_<ID>.md` (métricas y desempeño del baseline)
- Layer 4 (working): `../01_propuesta/output/propuesta.md` (secciones 6 y 8: preguntas y métricas)
- Layer 3 (reference): `references/protocolo_evaluacion.md`

## Process

1. Evaluar cada checkpoint final con el protocolo (determinista, ≥ 100 episodios, seeds de evaluación fijas).
2. Una tabla y una figura por pregunta de investigación. Siempre con el baseline no-RL incluido.
3. Evaluación fuera de distribución (E6): parámetros físicos, N y figuras no vistas.
4. Análisis de estrategias: elegir 3–5 episodios representativos, gif y descripción de qué hace la política.
   Métricas de comportamiento: distancia entre fuentes, fracción del tiempo con polaridad opuesta,
   velocidad media de las fuentes.

## Outputs

- `resultados.md` → `output/` (una sección por pregunta de la propuesta: respuesta, evidencia, limitaciones)
- `fig_*.png`, `gif_*.gif` → `output/`

## Verify

- Cada afirmación de `resultados.md` cita una tabla o figura.
- Todas las comparaciones incluyen intervalo de confianza y número de seeds.
- Cross-check con la etapa 01: cada pregunta de la sección 6 tiene respuesta o un "no llegamos" explícito.

## Review gate (humano)

El equipo lee `resultados.md` como si fuera la cátedra: ¿qué preguntaría un docente acá?
