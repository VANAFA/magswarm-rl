# Protocolo de evaluación (Layer 3)

- **Seeds:** entrenamiento con seeds 0–4 (mínimo); evaluación con seeds 1000–1099 fijas para todos los métodos.
- **Política determinista** (media de la gaussiana) salvo que se evalúe explícitamente la estocástica.
- **Agregación:** IQM entre seeds de entrenamiento, IC 95 % por bootstrap estratificado (`rliable`).
  Para curvas de aprendizaje: media ± IC sombreado, eje x en pasos del entorno **y** en tiempo de pared.
- **Métricas:** éxito, error final, pasos hasta el éxito, energía, suavidad. Calcularlas desde `info`, no desde la recompensa.
- **Fuera de distribución:** grilla sobre un parámetro a la vez (χ, μ_s, h, N), manteniendo el resto en el
  valor nominal. Graficar el éxito en función del parámetro, con la región de entrenamiento sombreada.
- **Baselines:** evaluados con exactamente las mismas seeds de evaluación.
- **Reproducibilidad:** cada figura se genera con un script de `scripts/` que lee de `runs/`.
