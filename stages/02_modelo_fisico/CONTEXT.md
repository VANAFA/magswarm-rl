# Etapa 02 — Modelo físico (Layer 2)

Transforma la sección 4 de la propuesta en una especificación física implementable y verificable.

## Inputs

- Layer 4 (working): `../01_propuesta/output/propuesta.md` (secciones 3, 4, 5 y 12)
- Layer 3 (reference): `references/fisica_magnetica.md`
- Layer 3 (reference): `../../_config/convenciones.md` (sección Reglas: unidades adimensionales)

## Process

1. Fijar el modelo de la propuesta: fuentes, partículas, interacciones incluidas y excluidas (con justificación).
2. Elegir unidades de referencia y escribir todas las ecuaciones en forma adimensional.
3. Elegir valores numéricos de los parámetros adimensionales con rangos físicos plausibles, y los rangos de
   domain randomization.
4. Elegir integrador, paso de tiempo, sub-pasos por acción y criterio de estabilidad.
5. Especificar la lista de tests analíticos que `src/` tiene que pasar (mínimo los de `references/`).
6. Opcional: prototipo en un script suelto para calibrar parámetros (que las cadenas se formen, que la
   captura funcione a distancias razonables). Guardar figuras en `output/`.

## Outputs

- `modelo_fisico.md` → `output/` (ecuaciones, parámetros, integrador, simplificaciones, tests)
- `calibracion_*.png` → `output/` (opcional)

## Verify

- Las fórmulas de `modelo_fisico.md` reproducen las formas cerradas de `references/fisica_magnetica.md`.
- Cada simplificación figura con su consecuencia (por ejemplo: "ignoramos la inducción mutua → subestimamos
  la atracción en cadenas largas").

## Review gate (humano)

Persona A presenta el modelo al equipo. Pregunta clave: ¿es lo bastante rico para que la sub-actuación sea
interesante, y lo bastante simple para simular miles de pasos por segundo?
