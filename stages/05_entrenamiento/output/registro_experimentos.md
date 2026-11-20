# Registro de experimentos (etapa 05)

Se acumula: una entrada por corrida, la más nueva abajo. Checkpoints y logs en `runs/<nombre>/`.

| Fecha | Config | Commit | Seeds | Resultado | Decisión |
|---|---|---|---|---|---|
| 2026-11-12 | `configs/sac_gather_n10.yaml` (SAC, N2 gather, 10 robots, 8 envs, sin HER) | 66a7d6b + cambios sin commitear (dirty) | 0 | Cortada a 233 k pasos (`runs/sac_gather_n10`). Mejor eval −552 a 75 k, éxito 0 %, sin tendencia clara (−565 a 225 k) | Descartada: el actuador era el del 05/11 (imanes independientes con cardán), que no es el del paper. Se reentrena con el nuevo |
| 2026-11-12 | `configs/sac_gather_n10.yaml` con `name: sac_gather_rig_n10` (SAC, N2 gather, 10 robots, 8 envs, sin HER, **actuador del paper**: barra que gira + stage x/y/z con límites reales) | 66a7d6b + cambios sin commitear (dirty) | 0 | Cortada a ~55 k pasos (`runs/sac_gather_rig_n10`). Mejor eval −650, éxito 0 % | Descartada: el equipo pidió respetar el paper a rajatabla (física completa) |
| 2026-11-12 | `configs/sac_gather_n10.yaml` con `name: sac_gather_paper_n10` (SAC, N2 gather, 10 robots FF, obs `swarm`, 5 envs, sin HER; **física del paper**: robots reales en MuJoCo, fricción calibrada con la Fig. S23) | 66a7d6b + cambios sin commitear (dirty) | 0 | En curso (`runs/sac_gather_paper_n10`). Piso del baseline: 0/6 éxito, 50–86 % adentro | Evaluar el mejor modelo con 200 robots (`watch.py --n 200`) |
