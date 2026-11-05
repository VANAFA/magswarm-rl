# API del entorno (Layer 3)

```python
env = MagSwarmEnv(task: TaskSpec, physics: PhysicsParams, obs_mode="vector" | "image",
                  n_particles=10, max_steps=300, substeps=10, render_mode=None)
```

- `action_space`: `Box(-1, 1, shape=(8,))` → por imán: giro del eje (ω_x, ω_y, ω_z) e intensidad u.
  Los imanes están **fijos** bajo la mesa (pedido del equipo, 2026-11-05, siguiendo a Yang et al. 2024):
  el agente no los mueve, cambia el campo haciéndolos girar y regulando su intensidad.
- `observation_space`:
  - `"vector"`: `Dict(observation=Box, achieved_goal=Box, desired_goal=Box)`. Es el formato que pide HER
    en SB3. `observation` = imanes (dirección del momento, u) + partículas (pos, padding hasta N_max, máscara)
    + dirección del momento de cada robot (partículas permanentes).
  - `"image"`: `Box(0, 255, shape=(C, 64, 64), uint8)` con canales [partículas, objetivo, B_z, |B| en el plano].
    El objetivo va como canal de la imagen.
- `compute_reward(achieved_goal, desired_goal, info)` vectorizado (requisito de HER).
- `info`: `is_success`, métricas crudas (distancia, Chamfer, energía) para evaluación independiente de la
  recompensa.
- `reset(seed, options)`: `options` puede fijar objetivo, N y parámetros físicos (lo usan la demo y la
  evaluación fuera de distribución).
- Domain randomization: `PhysicsParams` admite rangos; se muestrea en cada `reset`.
- Determinismo: misma seed → misma trayectoria.
