"""Juega una política guardada del PPO propio en los 20 episodios de evaluación y mira dónde queda el imán.

Sirve para ver por qué una semilla falla: si el imán quedó arriba, si el motor está parado o si la mesa terminó
contra una pared. Es lo que se usó para stages/05_entrenamiento/output/colapso_ppo_propio.md.

Uso (desde TP_FInal):
    ../.venv-linux/bin/python scripts/mirar_politica.py runs/ppo_propio_s3.pt
    ../.venv-linux/bin/python scripts/mirar_politica.py runs/ppo_propio_gather_n3_s0.pt gather 3
"""

import sys

import numpy as np
import torch
from gymnasium.wrappers import FlattenObservation

from magswarm.env import make_env
from ppo_propio import ActorCritico

pesos = sys.argv[1]
tarea = sys.argv[2] if len(sys.argv) > 2 else "reach"
n = int(sys.argv[3]) if len(sys.argv) > 3 else 3

env = FlattenObservation(make_env(tarea, **({"n_particles": n} if tarea == "gather" else {})))
bajo, alto = env.observation_space.low, env.observation_space.high
modelo = ActorCritico(env.observation_space.shape[0], env.action_space.shape[0])
modelo.load_state_dict(torch.load(pesos))

filas = []
for semilla in range(10_000, 10_020):
    obs, _ = env.reset(seed=semilla)
    acciones, gaps, fin = [], [], False
    while not fin:
        with torch.no_grad():  # misma normalización que en ppo_propio.py, y la acción media (sin azar)
            a = modelo.actor(torch.as_tensor(2.0 * (obs - bajo) / (alto - bajo) - 1.0, dtype=torch.float32)).numpy()
        obs, r, term, trunc, _ = env.step(a)
        rig = env.unwrapped.world.rig
        acciones.append(a), gaps.append(rig.gap)
        fin = term or trunc
    filas.append([term, len(gaps), rig.gap, np.mean(gaps), rig.freq, rig.xy[0], rig.xy[1], *np.mean(acciones, axis=0)])

f = np.array(filas, dtype=float)
ok = f[:, 0] == 1
print(f"exito {100 * ok.mean():.0f} % | gap final medio {f[:, 2].mean():.1f} mm | gap medio en el episodio {f[:, 3].mean():.1f} mm"
      f" | freq final {f[:, 4].mean():.1f} Hz | mesa final ({f[:, 5].mean():.0f}, {f[:, 6].mean():.0f}) mm")
print(f"   episodios con gap final > 35 mm: {(f[:, 2] > 35).sum()}/20 | media de acciones [motor, x, y, z]: "
      + " ".join(f"{v:+.2f}" for v in f[:, 7:].mean(axis=0)))
if (~ok).any():
    g = f[~ok]
    print(f"   en los {len(g)} que fallan: gap final {g[:, 2].mean():.1f} mm, freq {g[:, 4].mean():.1f} Hz, "
          f"mesa ({g[:, 5].mean():.0f}, {g[:, 6].mean():.0f})")
