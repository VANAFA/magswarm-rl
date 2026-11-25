# MagSwarm RL — aporte al informe: SAC, HER y evaluación

Borrador para integrar al informe grupal. Resultados de las corridas del 23–24/11/2026, commit de entrenamiento `199bcb782adf0e548e88f5409acf6bcfdd2309a8` (la evaluación final registra el mismo HEAD y un árbol de trabajo modificado, incluida la corrección de carga con `env=env`). No incluye resultados de PPO ni de RL en Juntar.

## Desarrollo y método

Para Llevar se entrenó SAC de Stable-Baselines3 con observaciones de tipo Dict y acciones continuas de cuatro dimensiones. SAC es un método actor-crítico, model-free y off-policy que optimiza el retorno y la entropía de la política. Se compararon dos configuraciones: SAC con recompensa densa (distancia al objetivo y bonificación de éxito) y SAC + Hindsight Experience Replay (HER) con recompensa rala (−1 fuera de la tolerancia de 5 mm y 0 dentro). HER reutiliza transiciones cambiando el objetivo por uno alcanzado posteriormente, y recalcula la recompensa. Esta comparación no aísla el efecto de HER, ya que también cambia la recompensa.

Se utilizaron cinco semillas de entrenamiento (0–4), 100.000 interacciones por corrida y 20 episodios de evaluación determinística cada 5.000 pasos (semillas de entorno 10000–10019). Los hiperparámetros comunes fueron: learning rate 3·10⁻⁴, gamma 0,98, tau 0,005, batch de 256, replay buffer de capacidad 10⁶, dos capas de 256 neuronas, coeficiente de entropía automático y 10.000 pasos iniciales de recolección. HER empleó cuatro objetivos virtuales por transición en su configuración y estrategia `future`.

Al finalizar, las diez políticas correspondientes al último checkpoint evaluado (`last_model.zip`) y el controlador manual se evaluaron determinísticamente sobre 100 escenarios nuevos comunes (semillas 1000–1099). El controlador manual usa acceso directo al estado del simulador; no es una comparación de métodos con idéntica información. Los resultados se calcularon con las métricas físicas del entorno, independientemente de la escala de recompensa.

## Resultados de Llevar

A los 100.000 pasos, las evaluaciones periódicas dieron 97 % de éxito medio para SAC y 93 % para SAC + HER. En las cinco tandas de 20 escenarios del protocolo del equipo, el controlador manual obtuvo 97 % (95 % en la primera tanda, común a las evaluaciones periódicas de RL). HER alcanzó por primera vez un éxito medio ≥90 % a los 45.000 pasos, frente a 60.000 para SAC; el umbral se sostuvo desde 65.000 y 60.000 pasos, respectivamente. Las corridas duraron en promedio 20,93 y 21,42 min en CPU, incluyendo evaluaciones. No se midió una comparación con GPU.

| Métrica (evaluación independiente) | Manual | SAC | SAC + HER |
|---|---:|---:|---:|
| Episodios | 100 | 500 | 500 |
| Éxito (%) | 96 | 98 | 97,4 |
| Pasos hasta el éxito, solo exitosos | 68,41 | 40,82 | 31,46 |
| Pasos por episodio, incluidos fallidos | 77,67 | 46,00 | 38,44 |
| Indicador medio de energía | 0,692 | 0,356 | 0,296 |
| Variación cuadrática media de acciones | 0,093 | 0,400 | 0,443 |
| Distancia final (mm) | 4,74 | 4,93 | 6,42 |
| Distancia final de éxitos (mm) | 4,68 | 4,57 | 4,22 |

SAC y SAC + HER redujeron los pasos hasta el éxito aproximadamente 40 % y 54 %. En cada comparación se encontraron 86 escenarios en los que el manual y las cinco políticas del algoritmo fueron exitosos; en ellos SAC requirió 39,80 frente a 68,44 pasos del manual, y HER 30,10 frente a 67,52 (los conjuntos de 86 no tienen por qué coincidir). El indicador energético corresponde a la suma de los cuadrados de la intensidad de campo y la frecuencia normalizadas; se promedia primero dentro de cada episodio y luego entre episodios. No mide joules. La variación de acciones es el promedio de ||a_t − a_(t−1)||², incluyendo la transición inicial desde cero. Los agentes fueron más rápidos y de menor esfuerzo estimado, pero menos suaves. El retorno denso y el ralo no son directamente comparables.

### Estadística exploratoria

Media recortada al 25 % con `scipy.stats.trim_mean` (cinco observaciones: conserva las tres centrales; no es el IQM fraccional exacto de rliable). IC percentiles del 95 %, 50.000 réplicas, semilla bootstrap 42. En la evaluación independiente se remuestrean las cinco semillas de entrenamiento, manteniendo fijo el conjunto de 100 escenarios.

| Evaluación independiente | Media recortada (%) | IC 95 % condicionado a escenarios (%) |
|---|---:|---:|
| SAC | 98,33 | 96,00–99,67 |
| SAC + HER | 97,33 | 95,33–99,33 |

El manual es una sola política, no cinco entrenamientos: su éxito es 96 % (IC bootstrap por escenario: 92–99 %). Un bootstrap exploratorio de la diferencia de medias, remuestreando conjuntamente escenarios comunes y semillas de entrenamiento, dio SAC menos manual +2 pp (IC −2,2 a +6,8 pp) y HER menos manual +1,4 pp (IC −2,6 a +6,0 pp). Por tanto no se demostró superioridad estadística en éxito. Estos intervalos son aproximados con cinco semillas y no se ejecutaron mediante la biblioteca rliable.

Para el protocolo periódico común de `equipo.md`, usando las cinco puntuaciones finales de cada configuración (para el manual, cinco tandas de escenarios), media recortada e IC exploratorios: SAC 98,33 [91,67; 100], HER 98,33 [78,33; 100], manual 96,67 [95; 100]. La comparación oficial con PPO y rliable queda pendiente de integración con Cipriano. El perfil empírico adjunto muestra la fracción de políticas que alcanzan cada umbral de éxito en los 100 escenarios independientes; no es un perfil multitarea.

## Caso de estudio de diagnóstico: fluctuación de HER

**Síntoma.** En la semilla 0 de SAC + HER, el éxito periódico pasó del 95 % a los 90.000 y 95.000 pasos al 70 % a los 100.000. El mejor checkpoint fue guardado a los 90.000 pasos (primera vez que alcanzó el máximo de la corrida).

**Hipótesis.** A: las últimas actualizaciones deterioraron la capacidad de la política para resolver la tarea en general. B: la caída dependía del conjunto reducido de 20 escenarios de evaluación y no era representativa de su rendimiento en escenarios nuevos.

**Experimento discriminante.** Se cargaron los dos checkpoints sin entrenarlos nuevamente y se ejecutó cada política determinísticamente sobre los mismos 100 escenarios independientes (semillas 1000–1099), conservando el entorno y la recompensa del entrenamiento. Se comparó el éxito de ambas políticas en los mismos escenarios.

**Evidencia y solución metodológica.** En los 20 escenarios periódicos, el checkpoint final perdió seis éxitos respecto del de 90.000 pasos y ganó uno (95 % → 70 %). En los 100 nuevos escenarios, el checkpoint final ganó ocho éxitos y perdió cuatro (92 % → 96 %); ambos resolvieron 88 escenarios. La prueba exacta de McNemar para esos 12 pares discordantes da p≈0,388, por lo que no demuestra una mejora general del checkpoint final. La caída periódica fue real para aquellos escenarios, pero no se reprodujo en la evaluación independiente. La evidencia favorece B frente a una degradación general. No se modificó SAC ni se ajustaron hiperparámetros. La solución fue ampliar la evaluación y mantener ambos checkpoints, en lugar de seleccionar uno basándose únicamente en una muestra reducida. Los resultados se encuentran en `runs/sac_her_s0/eval_episodes.csv`, `runs/sac_her_s0/best.json`, `stages/06_evaluacion/output/joaco_sac_her_s0_best/` y `.../joaco_sac_her_s0_last/`.

**Lección.** Evaluar políticas sobre escenarios suficientes, separados de los usados para monitoreo y selección de checkpoints, conservar los pares por escenario y no interpretar cada fluctuación de éxito como inestabilidad del aprendizaje. El resultado no garantiza robustez frente a otras distribuciones ni a cambios físicos.

## Juntar y validación de recompensas

Sobre 100 episodios por configuración, el controlador manual obtuvo 34 % de éxito con tres robots y 14 % con cinco, frente al 13 % de la política aleatoria en ambos casos. La fracción media final dentro de la región fue 69,3 % y 63,8 % para el manual frente a 24 % y 20,8 % para la aleatoria. Por ello el éxito binario no refleja todo el progreso físico. El gate de la etapa 04 (retorno del manual estrictamente superior al aleatorio en al menos el 95 % de pares) no fue alcanzado: 93 % en Llevar, 53 % en Juntar con tres robots y 58 % con cinco. Esto requiere revisión grupal; no permite decidir por sí solo que la recompensa sea defectuosa. No se cambió la física, la recompensa ni la definición de éxito. No se observó explotación del criterio de éxito de Juntar en las evaluaciones manuales, aunque existe un contraejemplo geométrico. Falta comparar con políticas RL en Juntar.

## Conclusión

Ambas configuraciones resolvieron Llevar con alta tasa de éxito y buena generalización a condiciones iniciales nuevas de la distribución simulada. La principal ventaja observada respecto del manual fue la reducción de pasos y esfuerzo estimado; la principal desventaja, el aumento de variación de acciones. Queda como extensión estudiar suavidad y robustez a variaciones físicas, además de la comparación en Juntar. No se puede atribuir exclusivamente a HER la diferencia entre configuraciones sin una ablación que mantenga fija la recompensa.

## Trazabilidad y pendientes

- CSV periódicos: `stages/05_entrenamiento/output/curvas/`; datos por episodio y tiempos: `runs/{sac,sac_her}_s{0,1,2,3,4}/`.
- Evaluación independiente: `stages/06_evaluacion/output/joaco_*/` (12 carpetas con `episodes.csv`, `summary.csv`, `metadata.json`).
- Validación manual/aleatoria: `stages/04_tareas_recompensas/output/`.
- Figuras adjuntas: `magswarm_curvas_llevar.png`, `joaco_comparacion_fisica.png`, `joaco_diagnostico_her.png`, `joaco_perfil_desempeno.png`.
- Declarar el uso de ChatGPT (GPT-6.2) para asistencia en programación, depuración, análisis estadístico, figuras y redacción; integrar con la declaración grupal y verificar el texto final.

## Copia de trazabilidad en Git

Los archivos de configuración, tiempos, metadatos y evaluaciones periódicas de `runs/` están también en `corridas/` junto a este documento. Nueve corridas registraron `dirty: true`; aunque el HEAD coincide, no se verificó el diff exacto de cada corrida. Los modelos no están incluidos en esta carpeta.

## Actualización — 25/11/2026

Este borrador conserva los resultados originales de los diez agentes. Las extensiones ya completadas se detallan en `joaco_ablacion_resultados.md` (cinco SAC Sparse, éxito independiente 74,4 % frente a 97,4 % de HER con recompensa rala) y `joaco_robustez_resultados.md` (fricción ±20 %). El benchmark CPU/GPU exploratorio se realizó posteriormente; no es necesario para la comparación principal. Los baselines independientes de Juntar obtuvieron 37 % (N=3) y 18 % (N=5), ambos con 100 escenarios; ver `tarea_N2.md` de etapa 04. Pendientes: comparación RL en Juntar, decisión grupal sobre gate y estadística oficial.
