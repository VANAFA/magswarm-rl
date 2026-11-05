# MagSwarm-RL

Proyecto final de I404 Aprendizaje por Refuerzo (UdeSA, Primavera 2026).

Simulador 2D de una mesa con dos fuentes magnéticas móviles debajo y N partículas ferromagnéticas encima.
Entrenamos con RL una política que mueve las fuentes para que el enjambre cumpla un objetivo: llevar,
juntar, clasificar por tamaño, formar una figura o transportar carga.

- Propuesta: [`stages/01_propuesta/output/propuesta.md`](stages/01_propuesta/output/propuesta.md)
- Estado de cada etapa: [`CONTEXT.md`](CONTEXT.md)

## Correr

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python scripts/demo.py        # ventana jugable; parámetros en configs/sandbox.yaml (R recarga)
SDL_VIDEODRIVER=dummy .venv/bin/python -m pytest -q                                     # tests
```

## Organización

El repo sigue la Interpretable Context Methodology (ICM): cada etapa del proyecto es una carpeta numerada
en `stages/` con su contrato (`CONTEXT.md`), material de referencia (`references/`) y lo producido
(`output/`). El código vive en `src/` (lo crea la etapa 03). Empezar por [`CLAUDE.md`](CLAUDE.md).
