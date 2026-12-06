# API del entorno (Layer 3)

```python
env = make_env("gather" | "reach", n_particles=10, obs_mode="swarm" | "vector", max_steps=300,
               magnetization_angle=0 | 45 | 90, physics=PhysicsParams(...), render_mode=None)
```

Física y unidades (mm, mg, s, mT): las de Yang et al. 2024 y su material suplementario. Ver
`stages/03_entorno/output/reporte_entorno.md`. `scripts/paper_check.py` mide contra el paper cada número que
una mesa plana puede reproducir; correlo después de tocar `PhysicsParams`.

- `action_space`: `Box(-1, 1, shape=(4,))`. Son consignas del actuador del paper: una barra con dos imanes
  de polaridad opuesta que gira en sentido horario sobre un eje vertical, montada en un stage x/y/z.
  - a₀: frecuencia del motor (−1 = parado, +1 = 15 Hz).
  - a₁, a₂: velocidad del stage en x e y (× 20 mm/s).
  - a₃: acercamiento en z (× 90 mm/s; positivo = más cerca = campo más fuerte), con el gap entre 9.6 y 42 mm.

  El motor y el stage llegan a la consigna dentro de sus límites de aceleración (`PhysicsParams`).
  En el paper el conjunto se mueve a mano, sin realimentación ("directions were manipulated through movements
  of rotating permanent magnets", Methods): los límites del stage en x/y son supuestos.
- `observation_space`: `Dict(observation, achieved_goal, desired_goal)`, el formato que pide HER en SB3.
  - `"swarm"` (por defecto): actuador (9 valores) + mapa de `grid × grid` con la fracción del enjambre y la
    velocidad media por celda. No depende de N.
  - `"vector"`: actuador + por robot posición, velocidad, dirección del momento, eje largo y altura, con
    relleno hasta `n_max` y máscara.
- `compute_reward(achieved_goal, desired_goal, info)` vectorizado. Un objetivo reetiquetado cuenta como éxito.
- `info`: `is_success` y métricas crudas (distancia, fracción adentro, dispersión, energía) para evaluar
  independientemente de la recompensa.
- `reset(seed, options)`: `options` puede fijar:
  - `goal`, `particle_pos`, `heading`, `magnetization_angle` y `physics`;
  - el estado inicial del actuador: `rig_xy`, `rig_gap`, `rig_angle`, `rig_freq`, recortados a lo que el
    hardware permite.
- Domain randomization: `PhysicsParams.randomize = {nombre: (bajo, alto)}`, que se muestrea en cada `reset`.
- Determinismo: la misma seed da la misma trayectoria.
