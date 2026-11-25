# Registro de corridas de Joaco — entradas para etapa 05

Agregar al registro grupal sin reemplazar las entradas anteriores. Configuración exacta y metadatos en `corridas/`.

| Fecha | Config | Commit | Seed | Resultado | Decisión |
|---|---|---|---|---|---|
| 2026-11-23/24 | `configs/sac_reach.yaml` | `199bcb78`; dirty=false | 0 | 100000 pasos; éxito periódico 100.0% | Evaluado sobre 100 escenarios independientes; conservar checkpoints |
| 2026-11-23/24 | `configs/sac_reach.yaml` | `199bcb78`; dirty=true | 1 | 100000 pasos; éxito periódico 95.0% | Evaluado sobre 100 escenarios independientes; conservar checkpoints |
| 2026-11-23/24 | `configs/sac_reach.yaml` | `199bcb78`; dirty=true | 2 | 100000 pasos; éxito periódico 100.0% | Evaluado sobre 100 escenarios independientes; conservar checkpoints |
| 2026-11-23/24 | `configs/sac_reach.yaml` | `199bcb78`; dirty=true | 3 | 100000 pasos; éxito periódico 90.0% | Evaluado sobre 100 escenarios independientes; conservar checkpoints |
| 2026-11-23/24 | `configs/sac_reach.yaml` | `199bcb78`; dirty=true | 4 | 100000 pasos; éxito periódico 100.0% | Evaluado sobre 100 escenarios independientes; conservar checkpoints |
| 2026-11-23/24 | `configs/sac_her_reach.yaml` | `199bcb78`; dirty=true | 0 | 100000 pasos; éxito periódico 70.0% | Evaluado sobre 100 escenarios independientes; conservar checkpoints |
| 2026-11-23/24 | `configs/sac_her_reach.yaml` | `199bcb78`; dirty=true | 1 | 100000 pasos; éxito periódico 100.0% | Evaluado sobre 100 escenarios independientes; conservar checkpoints |
| 2026-11-23/24 | `configs/sac_her_reach.yaml` | `199bcb78`; dirty=true | 2 | 100000 pasos; éxito periódico 100.0% | Evaluado sobre 100 escenarios independientes; conservar checkpoints |
| 2026-11-23/24 | `configs/sac_her_reach.yaml` | `199bcb78`; dirty=true | 3 | 100000 pasos; éxito periódico 100.0% | Evaluado sobre 100 escenarios independientes; conservar checkpoints |
| 2026-11-23/24 | `configs/sac_her_reach.yaml` | `199bcb78`; dirty=true | 4 | 100000 pasos; éxito periódico 95.0% | Evaluado sobre 100 escenarios independientes; conservar checkpoints |
| 2026-11-24 | `configs/sac_sparse_reach.yaml` | `7d2f7340`; dirty=false | 0 | 100000 pasos; éxito periódico 75.0% | Ablación HER; evaluación independiente y respaldo |
| 2026-11-24 | `configs/sac_sparse_reach.yaml` | `7d2f7340`; dirty=true | 1 | 100000 pasos; éxito periódico 70.0% | Ablación HER; evaluación independiente y respaldo |
| 2026-11-24 | `configs/sac_sparse_reach.yaml` | `7d2f7340`; dirty=true | 2 | 100000 pasos; éxito periódico 75.0% | Ablación HER; evaluación independiente y respaldo |
| 2026-11-24 | `configs/sac_sparse_reach.yaml` | `7d2f7340`; dirty=true | 3 | 100000 pasos; éxito periódico 20.0% | Ablación HER; evaluación independiente y respaldo |
| 2026-11-24 | `configs/sac_sparse_reach.yaml` | `7d2f7340`; dirty=true | 4 | 100000 pasos; éxito periódico 90.0% | Ablación HER; evaluación independiente y respaldo |

Benchmark exploratorio CPU/GPU: `corridas/benchmark_sparse_{cpu,gpu}.csv`, 15.000 pasos, seed 0, excluido de curvas oficiales. Se eligió CPU para mantener comparabilidad.
