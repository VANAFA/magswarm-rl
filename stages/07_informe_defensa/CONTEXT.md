# Etapa 07 — Informe y defensa oral (Layer 2)

Transforma resultados en el informe entregable, las slides, la demo y la preparación del oral.

## Inputs

- Layer 4 (working): `../06_evaluacion/output/resultados.md` y sus figuras
- Layer 4 (working): `../01_propuesta/output/propuesta.md` (motivación, preguntas, alcance comprometido)
- Layer 4 (working): `../02_modelo_fisico/output/modelo_fisico.md` (sólo ecuaciones y simplificaciones)
- Layer 3 (reference): `references/estructura_informe.md`
- Layer 3 (reference): `../../_config/reglas_catedra.md`, `../../_config/equipo.md`
- Layer 3 (reference): `../../shared/programa_materia.md`, `../../shared/bibliografia.md`, `../../shared/fuentes_externas.md`

## Process

1. Informe según `references/estructura_informe.md`. Toda afirmación sale de `resultados.md`.
2. Slides (≤ 15) para el oral: problema, entorno en video, resultados clave, demo, limitaciones.
3. `scripts/demo.py`: el usuario dibuja una figura con el mouse y la política la forma en vivo, con fallback a
   un video pregrabado.
4. Banco de preguntas del oral: por cada tema de `programa_materia.md`, 2 preguntas que conecten la teoría
   con el proyecto, con respuesta corta. Asignar responsables y rotar en el ensayo.
5. Referencias bibliográficas y fuentes externas.

## Outputs

- `informe.md` (o `.pdf`), `slides.*`, `banco_preguntas_oral.md` → `output/`

## Verify

- Cada pregunta de la sección 6 de la propuesta está respondida en el informe o declarada como no alcanzada.
- El informe cumple los requisitos de la consigna.
- La demo corre desde cero en una máquina limpia siguiendo el README.

## Review gate

Ensayo completo del oral con cronómetro. Cada integrante defiende una sección que **no** lideró.
