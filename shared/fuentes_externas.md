# Fuentes externas de código

| Fuente | Licencia | Qué se tomó | Dónde |
|---|---|---|---|
| Farama MPE2, `mpe2/_mpe_utils/simple_env.py` (https://github.com/Farama-Foundation/MPE2) | MIT | Patrón de render pygame: superficie fuera de pantalla, ventana sólo en modo `human`, `rgb_array` vía `surfarray.pixels3d` transpuesto. Reescrito, no copiado | `src/magswarm/render.py` |
| Gymnasium, `envs/box2d/lunar_lander.py` (https://github.com/Farama-Foundation/Gymnasium) | MIT | Convención `metadata` / `render()` / `close()` | `src/magswarm/env.py`, `render.py` |
| Magpylib (Ortner & Coliado Bandeira 2020, https://github.com/magpylib/magpylib) | BSD-2 | Fórmula cerrada del campo de un cuboide uniformemente polarizado (Yang 1990 / Engel-Herbert & Hesjedal 2005), reescrita en numba. Se usa además como oráculo en los tests | `src/magswarm/field.py`, `tests/test_physics.py` |
| MuJoCo (DeepMind, https://github.com/google-deepmind/mujoco) | Apache-2.0 | Motor de cuerpos rígidos: contacto y fricción de los robots. Se usa como biblioteca, sin copiar código | `src/magswarm/physics.py` |
| rliable (Agarwal et al. 2021, https://github.com/google-research/rliable) | Apache-2.0 | IQM y media con IC por bootstrap estratificado, probabilidad de mejora y perfiles de desempeño. Se usa como biblioteca, sin copiar código | `scripts/comparar.py` |
| Stable-Baselines3 (Raffin et al. 2021, https://github.com/DLR-RM/stable-baselines3) | MIT | SAC, `HerReplayBuffer` y `MultiInputPolicy` como biblioteca, sin copiar código | `scripts/sac_her_gather.py`, `scripts/hold_success.py`, `scripts/train.py`, `scripts/sac_joaco.py`, `scripts/evaluate_joaco.py` |
