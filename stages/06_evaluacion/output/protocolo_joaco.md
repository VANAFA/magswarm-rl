# Protocolo implementado — etapas 04 y 06

- Curvas de aprendizaje: 100.000 transiciones de entorno totales por seed de entrenamiento 0–4. Evaluación determinista cada 5.000 pasos con reset(seed=10000…10019), 20 episodios. `exito` es porcentaje (0–100); `recompensa_media` es retorno acumulado no descontado. `model.predict(deterministic=True)` en SAC usa la acción de la media transformada por tanh, sin muestrear ruido.
- Baseline: 5 tandas k, semillas 10000+20k…10019+20k, una fila `pasos=0` por tanda. Para Reach `curvas/baseline_s{k}.csv`; para Gather `curvas/n3/baseline_gather_s{k}.csv` y `curvas/n5/baseline_gather_s{k}.csv`. Coordinar estos subdirectorios con Cipriano para evitar mezclar N.
- Evaluación final independiente: seeds 1000–1099, comunes para cada checkpoint y baseline, de acuerdo con la referencia de etapa 06. Esto resuelve la diferencia con `equipo.md` (20 episodios de monitoreo durante entrenamiento). No usar evaluación final para seleccionar hiperparámetros o mejor checkpoint. Comparar políticas usando el checkpoint medido a 100k, no elegir retrospectivamente por rendimiento en test.
- Éxito de episodio: al menos un `info.is_success` (incluido reset si aplica). En las tareas nominales termina al éxito. Guardar distancia final o fracción dentro/centroide/spread, pasos hasta éxito (vacío si fallo), energía media (`info.energy`, proxy magnético y motor, no joules), suavidad media (Δa², primer comando respecto de cero), terminated/truncated.
- Para cada seed del algoritmo conservar métricas individuales; no tratar 500 episodios del mismo conjunto de 5 políticas como 500 seeds independientes. En `rliable` Cipriano puede computar IQM e IC 95% estratificado sobre seeds de entrenamiento, separar tareas y N y usar una escala coherente de éxito. La referencia manual no se entrena; las cinco tandas son variabilidad de escenarios, no inicialización de redes. La comparación final pareada usa los mismos 100 escenarios para cada método.
- No comparar retornos absolutos de SAC denso y SAC+HER ralo: distinta definición. Comparar éxito. El experimento cambia dos factores (recompensa y HER); no aisla el efecto de HER. Una ablación SAC ralo sin HER, acordada con el equipo y con mismas seeds y presupuesto, permitiría separar esos factores.
- Para Juntar: comparar sólo políticas con mismo entorno, N y parámetros; si se evalúa otro N, reportar como generalización, no como resultado nominal.
- `compare_joaco.py` genera tabla descriptiva por checkpoint contra baseline. La agregación rliable, figuras conjuntas y PPO propio son de otros roles; importar `evaluate` para evaluación de la política propia de Santiago. Evaluación fuera de distribución, gifs y análisis definitivo quedan pendientes de checkpoints reales.

## Estado del registro

- Diez entrenamientos completados: cinco SAC y cinco SAC + HER.
- 100.000 pasos por entrenamiento.
- 1.200 episodios de evaluación independiente completados.
- Treinta checkpoints guardados y respaldados.
- Diagnóstico de HER, semilla 0, completado.
- Evidencias y análisis disponibles en `evidencias_joaco/`.
- Comparación grupal con rliable, videos y evaluación de
  robustez pendientes.
- Gate de recompensas pendiente de revisión grupal.
