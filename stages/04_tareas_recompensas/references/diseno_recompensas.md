# Diseño de recompensas (Layer 3)

## Reglas

- **Shaping por potencial** (Ng et al. 1999): r' = r + γΦ(s') − Φ(s), con Φ = −distancia al objetivo.
  Preserva la política óptima. Preferirlo a "−distancia" crudo cuando hay bono de éxito.
- **Versión rala** para HER: r = 0 si éxito, −1 si no. `compute_reward` tiene que funcionar con lotes.
- **Penalizaciones comunes:** energía λ_E·Σuₖ², suavidad λ_S·‖aₜ − aₜ₋₁‖². Empezar con λ chicos (1e-3) y
  subirlos sólo si la política "vibra".
- **Escala:** recompensa por paso en el orden de [−1, 1]. Normalizar distancias por L.
- **Métrica ≠ recompensa:** el éxito se mide con una métrica fija, aunque la recompensa cambie entre versiones.

## Distancias entre conjuntos (N2, N4)

- *Fracción dentro* (N2): simple, pero rala; combinarla con −dispersión media al centro objetivo.
- *Chamfer* entre partículas y puntos de la figura: barata, O(N·M). Da gradiente aunque la asignación cambie.
- *Sinkhorn / EMD* (librería `POT`): penaliza que todas las partículas se amontonen en un solo punto de la
  figura, que es justo el reward hacking típico de Chamfer unidireccional. Usar Chamfer **bidireccional** o Sinkhorn.
- *IoU de ocupación* (N4): métrica de evaluación interpretable; mala recompensa porque es ruidosa.

## Baselines por tarea

- N0: llevar la fuente bajo la partícula (equilibrio en ρ = 0) y trasladarla a la meta a velocidad
  menor que la de escape.
- N2: pastor scripteado (buscar la partícula más lejana y arrastrarla al centro).
- N3: aprovechar que las grandes se mueven más rápido: barrido a una velocidad que arrastra a las grandes y
  deja atrás a las chicas.
- N4: asignación partícula→punto (algoritmo húngaro) + pastoreo secuencial. Es lento pero sirve de referencia.
