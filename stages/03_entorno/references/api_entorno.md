# API del entorno (Layer 3)

```python
env = MagSwarmEnv(task: TaskSpec, physics: PhysicsParams, obs_mode="vector" | "image",
                  n_particles=10, max_steps=300, substeps=10, render_mode=None)
```

- `action_space`: `Box(-1, 1, shape=(6,))` → por fuente: (vₓ, v_y, u). Escalado interno a velocidad
  máxima del pórtico y m_max.
- `observation_space`:
  - `"vector"`: `Dict(observation=Box, achieved_goal=Box, desired_goal=Box)`. Es el formato que pide HER
    en SB3. `observation` = fuentes (pos, u) + partículas (pos, padding hasta N_max, máscara).
  - `"image"`: `Box(0, 255, shape=(C, 64, 64), uint8)` con canales [partículas, objetivo, fuente 1, fuente 2].
    El objetivo va como canal de la imagen.
- `compute_reward(achieved_goal, desired_goal, info)` vectorizado (requisito de HER).
- `info`: `is_success`, métricas crudas (distancia, Chamfer, energía) para evaluación independiente de la
  recompensa.
- `reset(seed, options)`: `options` puede fijar objetivo, N y parámetros físicos (lo usan la demo y la
  evaluación fuera de distribución).
- Domain randomization: `PhysicsParams` admite rangos; se muestrea en cada `reset`.
- Determinismo: misma seed → misma trayectoria.
