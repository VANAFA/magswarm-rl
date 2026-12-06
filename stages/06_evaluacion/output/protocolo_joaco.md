# Protocolo implementado — etapas 04 y 06

- Curvas de aprendizaje: 100.000 transiciones de entorno totales por seed de entrenamiento 0–4. Evaluación determinista cada 5.000 pasos con reset(seed=10000…10019), 20 episodios. `exito` es porcentaje (0–100); `recompensa_media` es retorno acumulado no descontado. `model.predict(deterministic=True)` en SAC usa la acción de la media transformada por tanh, sin muestrear ruido.
- Baseline: 5 tandas k, semillas 10000+20k…10019+20k, una fila `pasos=0` por tanda. Para Reach `curvas/baseline_s{k}.csv`; para Gather `curvas/n3/baseline_gather_s{k}.csv` y `curvas/n5/baseline_gather_s{k}.csv`. Coordinar estos subdirectorios con Cipriano para evitar mezclar N.
- Evaluación final independiente: seeds 1000–1099, comunes para cada checkpoint y baseline, de acuerdo con la referencia de etapa 06. Esto resuelve la diferencia con `equipo.md` (20 episodios de monitoreo durante entrenamiento). No usar evaluación final para seleccionar hiperparámetros o mejor checkpoint. Comparar políticas usando el checkpoint medido a 100k, no elegir retrospectivamente por rendimiento en test.
- Éxito de episodio: al menos un `info.is_success` (incluido reset si aplica). En las tareas nominales termina al éxito. Guardar distancia final o fracción dentro/centroide/spread, pasos hasta éxito (vacío si fallo), energía media (`info.energy`, proxy magnético y motor, no joules), suavidad media (Δa², primer comando respecto de cero), terminated/truncated.
- Para cada seed del algoritmo conservar métricas individuales; no tratar 500 episodios del mismo conjunto de 5 políticas como 500 seeds independientes. En `rliable` Cipriano puede computar IQM e IC 95% estratificado sobre seeds de entrenamiento, separar tareas y N y usar una escala coherente de éxito. La referencia manual no se entrena; las cinco tandas son variabilidad de escenarios, no inicialización de redes. La comparación final pareada usa los mismos 100 escenarios para cada método.
- No comparar retornos absolutos de SAC denso y SAC+HER ralo: distinta definición. Comparar éxito. La comparación original cambia dos factores. Se completó SAC Sparse (ralo sin HER) con las mismas semillas, arquitectura, presupuesto e hiperparámetros comunes para separar el efecto de HER.
- Para Juntar: comparar sólo políticas con mismo entorno, N y parámetros; si se evalúa otro N, reportar como generalización, no como resultado nominal.
- La comparación estadística oficial utiliza `scripts/comparar.py` y rliable sobre las curvas finales del protocolo común. Las evaluaciones independientes complementan esa comparación con métricas físicas por episodio.

## Alcance de la evaluación definitiva — 05/12/2026

- Física del 01/12, con optimización compilada del 03/12.
- SAC denso, SAC + HER y SAC Sparse: cinco semillas por
  algoritmo y 100.000 pasos por corrida, utilizando CUDA.
- Comparación oficial mediante rliable, con 10.000
  réplicas de bootstrap.
- Evaluación independiente de Llevar sobre semillas
  1000–1099.
- Comparaciones de Juntar separadas para N=3 y N=5.
- Gate de recompensas incumplido: Llevar 89 %,
  Juntar N=3 51 % y Juntar N=5 41 %.
- Se mantienen las recompensas originales para preservar
  la comparabilidad entre algoritmos.
- Los resultados de la física del 20/11 fueron archivados
  y no forman parte de la comparación definitiva.
- El benchmark y la robustez de Llevar de noviembre
  no se utilizan como evidencia de la física nueva.
- Los registros dirty=true limitan la reconstrucción
  exacta del estado del repositorio durante las corridas.
