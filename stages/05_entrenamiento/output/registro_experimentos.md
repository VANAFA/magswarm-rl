# Registro de experimentos (etapa 05)

Se acumula: una entrada por corrida, la más nueva abajo. Checkpoints y logs en `runs/<nombre>/`.

| Fecha | Config | Commit | Seeds | Resultado | Decisión |
|---|---|---|---|---|---|
| 2026-11-12 | `configs/sac_gather_n10.yaml` (SAC, N2 gather, 10 robots, 8 envs, sin HER) | 66a7d6b + cambios sin commitear (dirty) | 0 | Cortada a 233 k pasos (`runs/sac_gather_n10`). Mejor eval −552 a 75 k, éxito 0 %, sin tendencia clara (−565 a 225 k) | Descartada: el actuador era el del 05/11 (imanes independientes con cardán), que no es el del paper. Se reentrena con el nuevo |
| 2026-11-12 | `configs/sac_gather_n10.yaml` con `name: sac_gather_rig_n10` (SAC, N2 gather, 10 robots, 8 envs, sin HER, **actuador del paper**: barra que gira + stage x/y/z con límites reales) | 66a7d6b + cambios sin commitear (dirty) | 0 | Cortada a ~55 k pasos (`runs/sac_gather_rig_n10`). Mejor eval −650, éxito 0 % | Descartada: el equipo pidió respetar el paper a rajatabla (física completa) |
| 2026-11-12 | `configs/sac_gather_n10.yaml` con `name: sac_gather_paper_n10` (SAC, N2 gather, 10 robots FF, obs `swarm`, 5 envs, sin HER; **física del paper**: robots reales en MuJoCo, fricción calibrada con la Fig. S23) | 66a7d6b + cambios sin commitear (dirty) | 0 | Cortada a ~50 k pasos (`runs/sac_gather_paper_n10`). Mejor eval 100 % de éxito, pero junta los robots en ~1.6 s aprovechando un deslizamiento con campo débil que el paper no muestra. Con la física del 20/11: 70 % (10 episodios) y 0 % con μ = 1 | Descartada: reentrenar con la física del 20/11 (`stages/03_entorno/output/reporte_entorno.md`) y con randomización de la fricción |
