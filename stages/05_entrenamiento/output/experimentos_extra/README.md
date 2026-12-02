# Experimentos extra de SAC + HER en Juntar

No son las corridas del protocolo: esas están en `../curvas/n3/` y `../curvas/n5/`. Todo con la física del 01/12.

- `utd4/`: la configuración del protocolo salvo dos cosas, 4 pasos de gradiente por paso de entorno y lotes de 1024
  (`configs/sac_her_gather_utd4.yaml`). Mismo presupuesto de 100 k pasos y mismas columnas que las curvas oficiales.
- `baseline_fisica_0112/`: el controlador a mano (`magswarm.baselines`) medido con la física del 01/12, con las
  tandas de semillas del protocolo (10.000 + 20·k). Las líneas de base de algo-joaco son de la física anterior.
- `robustez_n3.csv`: las 5 políticas oficiales de N = 3 (100 k pasos), en los 20 episodios de evaluación, con un
  parámetro físico movido por vez.
