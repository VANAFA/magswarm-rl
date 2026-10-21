# Algoritmos: puntos de partida (Layer 3)

Valores iniciales razonables, no óptimos. Cambiarlos sólo con evidencia del registro.

| Algoritmo | Cuándo | Arranque |
|---|---|---|
| PPO (SB3) | baseline on-policy, entornos vectorizados baratos | 16 envs, n_steps 256, batch 1024, lr 3e-4, γ 0.99, GAE λ 0.95, clip 0.2, ent_coef 0 |
| SAC (SB3) | off-policy continuo, eficiencia en muestras | lr 3e-4, buffer 1e6, batch 256, τ 0.005, γ 0.98, ent auto, learning_starts 10 k |
| TD3 (SB3) | comparación con SAC | ruido de acción 0.1, policy_delay 2, target noise 0.2 |
| SAC + HER | objetivos con recompensa rala | `HerReplayBuffer`, n_sampled_goal 4, estrategia `future`, obs `Dict` |
| gSDE | exploración suave | `use_sde=True`, `sde_sample_freq` 4–8 (sirve con PPO y SAC) |
| BC | pre-entrenamiento | regresión MSE sobre (obs, acción) del baseline; después ajuste fino con RL. Ojo: el crítico arranca sin entrenar |
| CEM-MPC | baseline de control óptimo | horizonte 20–40 pasos, 256 muestras, 4 iteraciones, élite 10 %, con el simulador como modelo |

## Redes

- Vector: MLP 2×256, ReLU.
- Imagen 64×64: CNN tipo NatureCNN o más chica (3 conv + 1 FC). `normalize_images=True`.

## Diagnóstico rápido

- La recompensa sube pero el éxito no → reward hacking: mirar video.
- Q explota (SAC/TD3) → revisar escala de la recompensa y que `terminated` y `truncated` estén separados
  (truncar por tiempo **no** es terminal).
- PPO se estanca enseguida → normalizar observaciones (`VecNormalize`) y revisar la escala de la acción.
