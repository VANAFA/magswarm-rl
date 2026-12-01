# MagSwarm-RL

Proyecto final de I404 Aprendizaje por Refuerzo (UdeSA, Primavera 2026).

Simulador de la mesa magnética de Yang et al., *Device* 2024 ("Magnetic swarm intelligence of mass-produced,
programmable microrobot assemblies"). Una barra con dos imanes de polaridad opuesta gira bajo la mesa y se
mueve en x/y/z. Arriba, microrobots de 300 × 300 × 600 µm se ensamblan y se mueven con el campo. Todo
respeta las limitaciones de un equipo real. Entrenamos con RL una política que comanda el actuador para que
el enjambre cumpla un objetivo: llevar, juntar, clasificar, formar una figura o transportar carga.

- Propuesta: [`stages/01_propuesta/output/propuesta.md`](stages/01_propuesta/output/propuesta.md)
- Estado de cada etapa: [`CONTEXT.md`](CONTEXT.md)

## Correr

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev,rl]"
.venv/bin/python scripts/demo.py        # ventana jugable; parámetros en configs/sandbox.yaml (R recarga)
.venv/bin/python scripts/train.py configs/sac_gather_n10.yaml   # entrenar (instalar con .[dev,rl])
.venv/bin/python scripts/watch.py runs/sac_gather_paper_n10     # ver el mejor modelo mientras entrena
SDL_VIDEODRIVER=dummy .venv/bin/python -m pytest -q                                     # tests
```

En Windows (PowerShell), con GPU NVIDIA conviene instalar antes torch con CUDA desde el índice de PyTorch:

```powershell
py -3.12 -m venv .venv; .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
.venv\Scripts\python -m pip install -e ".[dev,rl]"
.venv\Scripts\python scripts\demo.py
$env:SDL_VIDEODRIVER='dummy'; .venv\Scripts\python -m pytest -q
$env:PYTHONUTF8='1'; .venv\Scripts\python scripts\paper_check.py   # compara el simulador con el paper (~5 min)
```

## Organización

El repo sigue la Interpretable Context Methodology (ICM): cada etapa del proyecto es una carpeta numerada
en `stages/` con su contrato (`CONTEXT.md`), material de referencia (`references/`) y lo producido
(`output/`). El código vive en `src/` (lo crea la etapa 03). Empezar por [`CLAUDE.md`](CLAUDE.md).
