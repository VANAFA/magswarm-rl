# Comparación con la física del 1/12 (no oficial)

Corrida el 4/12 por Santi para saber qué esperar con la física nueva. **No reemplaza a las curvas de cada uno**:
sirve de referencia hasta que estén las oficiales en `../curvas/`.

## Llevar (`curvas/`, `comparacion.csv` y las dos figuras)

100.000 pasos, semillas 0 a 4, protocolo de `_config/equipo.md`, sobre `main` en `be0c255`.

| Algoritmo | Éxito final por semilla (%) | Media [IC 95 %] | IQM [IC 95 %] | De dónde sale |
|---|---|---|---|---|
| SAC | 100 / 100 / 100 / 95 / 100 | 99 [97, 100] | 100 [97, 100] | script y config de `algo-joaco` (`7fde523`), sin tocar, en GPU |
| SAC + HER | 100 / 95 / 95 / 90 / 95 | 95 [92, 98] | 95 [92, 98] | ídem |
| Controlador a mano | 90 / 95 / 85 / 95 / 95 | 92 [88, 95] | 93 [87, 95] | `reach_baseline`, tandas de 20 episodios del protocolo |
| SAC con recompensa rala, sin HER | 75 / 70 / 70 / 55 / 65 | 67 [61, 72] | 68 [58, 73] | script y config de `algo-joaco`, en GPU |
| PPO de SB3 | 30 / 70 / 75 / 55 / 50 | 56 [42, 69] | 58 [37, 73] | script y config de `algo-cipriano` (`cf7adf5`, PR #7), sin tocar, en CPU |
| PPO propio | 85 / 50 / 15 / 10 / 45 | 41 [19, 64] | 37 [12, 73] | `scripts/ppo_propio.py`: estas sí son las curvas oficiales |

Qué tener en cuenta:

- Los scripts de Joaco y de Cipriano se corrieron en una copia aparte, sin tocar sus ramas. Esa copia ya no existe:
  quedan las curvas, no los modelos ni los logs.
- SAC se corrió en GPU (RTX 3070, torch 2.14.0+cu130). En CPU los números pueden cambiar un poco.
- El PPO de SB3 todavía tiene los 3 problemas marcados en la revisión del PR #7. Con eso arreglado puede cambiar.
- El comando exacto con el que se generó `baseline_s*.csv` no quedó guardado. Da 92 %, lo mismo que midió Nallib.

## Juntar con 3 robots (`juntar_n3/`)

Acá las curvas sí son las de cada uno, todas con la física del 1/12; solo se juntaron en una carpeta:

| Algoritmo | Éxito final por semilla (%) | Media [IC 95 %] | De dónde sale |
|---|---|---|---|
| SAC + HER | 100 / 100 / 100 / 100 / 100 | 100 | `algo-nallib`, `curvas/n3/sac_her_gather_s*.csv` |
| Controlador a mano | 25 / 15 / 35 / 50 / 25 | 30 [21, 40] | `algo-nallib`, `experimentos_extra/baseline_fisica_0112/n3/` |
| PPO propio | 5 / 0 / 0 / 5 / 20 | 6 [1, 13] | `algo-santi`, `curvas/n3/ppo_propio_gather_s*.csv` |

La comparación no es pareja en todo: PPO usa la recompensa densa y SAC + HER la rala. Falta el PPO de SB3.

## Cómo se rehace

```bash
python scripts/comparar.py --curvas stages/05_entrenamiento/output/comparacion_no_oficial_0112/curvas --salida /tmp/llevar
```

`scripts/comparar.py` está en la rama `comparar-rliable` (PR #6). Los IC son por bootstrap estratificado de `rliable`,
con 10.000 remuestreos.
