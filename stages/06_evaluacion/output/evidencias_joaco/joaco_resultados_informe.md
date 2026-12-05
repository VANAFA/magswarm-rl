# Resultados experimentales — Llevar y Juntar

**Fecha:** 05/12/2026.
**Responsable:** Joaquín.
**Entorno:** física actualizada del 01/12 y optimización del 03/12.

## 1. Diseño experimental

Se entrenaron tres variantes de SAC para la tarea Llevar:

- SAC con recompensa densa.
- SAC con recompensa rala y HER.
- SAC con recompensa rala sin HER (ablación).

Cada variante utilizó cinco semillas de entrenamiento (0–4)
y un presupuesto de 100.000 pasos por semilla.

En total se realizaron 15 entrenamientos y 1.500.000 pasos
de interacción con el entorno.

Las evaluaciones periódicas utilizaron 20 episodios por agente.
Las evaluaciones independientes utilizaron 100 episodios por
agente, con semillas de entorno 1000–1099 y acciones deterministas.

Para la evaluación independiente se utilizó el último modelo
de cada entrenamiento, sin seleccionar la mejor semilla.

## 2. Comparación estadística de Llevar

Resultados a los 100.000 pasos mediante rliable.
Intervalos de confianza del 95 %.

| Algoritmo | Corridas | IQM (%) | IC del IQM | Media (%) | IC de la media | P. de superar al manual |
|---|---:|---:|---|---:|---|---:|
| Manual | 5 | 93,3 | [86,7; 95] | 92 | [88; 95] | — |
| PPO propio | 5 | 36,7 | [11,7; 73,3] | 41 | [19; 64] | 0,02 |
| SAC denso | 5 | 100 | [100; 100] | 100 | [100; 100] | 1,00 |
| SAC + HER | 5 | 95 | [90; 100] | 95 | [91; 99] | 0,66 |
| SAC rala sin HER | 5 | 68,3 | [60; 78,3] | 69 | [62; 76] | 0,00 |

SAC denso presentó el mejor desempeño observado.
HER recuperó gran parte del desempeño perdido al utilizar
una recompensa rala.

El intervalo [100; 100] refleja la ausencia de variabilidad
en las cinco corridas observadas, no una garantía universal.

La comparación grupal deberá incorporar el PPO de SB3
cuando estén disponibles sus resultados oficiales.

## 3. Evaluación independiente de Llevar

| Semilla | SAC denso (%) | SAC + HER (%) | SAC rala sin HER (%) |
|---|---:|---:|---:|
| 0 | 98 | 97 | 68 |
| 1 | 97 | 99 | 47 |
| 2 | 99 | 94 | 71 |
| 3 | 97 | 98 | 61 |
| 4 | 96 | 99 | 69 |
| Media | 97,4 | 97,4 | 63,2 |

### Métricas físicas

| Métrica | Manual | SAC | SAC + HER | SAC rala sin HER |
|---|---:|---:|---:|---:|
| Episodios | 100 | 500 | 500 | 500 |
| Éxitos | 88 | 487 | 487 | 316 |
| Éxito (%) | 88 | 97,4 | 97,4 | 63,2 |
| Pasos medios totales | 110,04 | 43,72 | 35,07 | 155,36 |
| Pasos hasta el éxito | 84,14 | 36,88 | 28,00 | 71,14 |
| Tiempo hasta el éxito (s) | 4,21 | 1,84 | 1,40 | 3,56 |
| Indicador energético medio | 0,8672 | 0,3750 | 0,4832 | 0,5167 |
| Variación media de acción | 0,1056 | 0,6920 | 0,9322 | 1,0826 |
| Distancia final media (mm) | 5,42 | 4,97 | 5,73 | 20,73 |

Los tiempos se calcularon utilizando un paso de control de
0,05 segundos. Los pasos hasta el éxito se promediaron
únicamente sobre episodios exitosos.

SAC denso incrementó el éxito en 9,4 puntos porcentuales
respecto del manual y redujo un 56,2 % los pasos hasta el éxito.

SAC + HER obtuvo el mismo éxito promedio observado que SAC
denso y redujo un 66,7 % los pasos hasta el éxito respecto
del controlador manual.

SAC denso presentó el menor indicador energético, mientras
que el controlador manual presentó acciones más suaves.

El indicador energético es una métrica de simulación,
no una medición de energía eléctrica en joules.

## 4. Ablación de HER

Hipótesis: HER facilita el aprendizaje cuando las recompensas
positivas o informativas son escasas.

Experimento: comparar SAC con y sin HER manteniendo la
recompensa rala, arquitectura, hiperparámetros generales
y presupuesto de entrenamiento.

| Evaluación | Sin HER | Con HER | Mejora observada |
|---|---:|---:|---:|
| Periódica | 69 % | 95 % | +26 pp |
| Independiente | 63,2 % | 97,4 % | +34,2 pp |

HER superó a SAC sin HER en las cinco semillas de entrenamiento
en la evaluación independiente.

El resultado respalda la hipótesis de que el relabeling de
objetivos mejora el aprovechamiento de las experiencias
en tareas con recompensa rala.

La comparación entre SAC denso y SAC + HER no permite
aislar por sí sola el efecto de HER, ya que también cambia
la función de recompensa.

## 5. Comparación de Juntar

Resultados mediante rliable sobre las curvas disponibles.

| Partículas | Algoritmo | IQM (%) | IC 95 % del IQM | Media (%) |
|---:|---|---:|---|---:|
| 3 | Manual | 28,3 | [18,3; 45] | 30 |
| 3 | PPO propio | 3,3 | [0; 15] | 6 |
| 3 | SAC + HER | 100 | [100; 100] | 100 |
| 5 | Manual | 10 | [10; 13,3] | 11 |
| 5 | SAC + HER | 100 | [100; 100] | 100 |

SAC + HER, desarrollado por Nallib para Juntar, presentó
un desempeño superior al controlador manual en ambas
cantidades de partículas.

Las diferencias entre PPO y SAC + HER no deben atribuirse
exclusivamente al algoritmo, porque también existen
diferencias en las recompensas utilizadas.

## 6. Validación de recompensas

El porcentaje medio de episodios en los que el controlador
manual superó al aleatorio en recompensa fue:

| Tarea | Resultado | Gate requerido |
|---|---:|---:|
| Llevar | 89 % | 95 % |
| Juntar, N=3 | 51 % | 95 % |
| Juntar, N=5 | 41 % | 95 % |

El gate no se alcanzó en ninguna de las tres configuraciones.

Esto constituye una limitación del proceso de validación
de recompensas. No se modificaron unilateralmente las
recompensas compartidas después del entrenamiento.

## 7. Tiempos de entrenamiento

GPU: NVIDIA RTX 4070 SUPER.
Cinco semillas ejecutadas simultáneamente por algoritmo.

| Algoritmo | Duración de la tanda |
|---|---|
| SAC denso | 21 min 37 s |
| SAC + HER | 25 min 16 s |
| SAC rala sin HER | 23 min 50 s |
| Total | 1 h 10 min 43 s |

Estos tiempos corresponden a tandas paralelas completas,
no al tiempo individual de cada entrenamiento.

## 8. Limitaciones

- Cinco semillas de entrenamiento por variante.
- Los agentes fueron evaluados sobre los mismos 100 escenarios
  independientes del entrenamiento; las 500 evaluaciones por
  variante no representan 500 escenarios distintos.
- Los lotes del controlador manual en la comparación periódica
  utilizan escenarios diferentes entre sí.
- Igualdad de éxito promedio no implica equivalencia estadística.
- Las recompensas densas y ralas no deben compararse directamente
  mediante sus retornos acumulados.
- Gate de validación de recompensas incumplido.
- Robustez de Llevar no reevaluada con la física definitiva.
- Metadatos registrados sobre el commit 6a69689 con dirty=true.
- Resultados obtenidos en simulación, sin validación física real.

## 9. Evidencias y reproducibilidad

- Configuraciones: configs/sac_reach.yaml,
  configs/sac_her_reach.yaml y configs/sac_sparse_reach.yaml.
- Entrenamiento: scripts/sac_joaco.py.
- Evaluación: scripts/evaluate_joaco.py.
- Comparación estadística: scripts/comparar.py.
- Curvas: stages/05_entrenamiento/output/curvas/.
- Registro: stages/05_entrenamiento/output/registro_experimentos.md.
- Comparaciones: directorios comparacion_llevar,
  comparacion_juntar_n3 y comparacion_juntar_n5 de la etapa 06.
- Metadatos de los 15 entrenamientos: corridas/.
- Videos de demostración: videos/.
- Los 45 checkpoints se encuentran respaldados localmente,
  fuera del repositorio.

## 10. Conclusión

SAC denso presentó el mejor equilibrio observado entre éxito,
velocidad e indicador energético para Llevar.

SAC + HER presentó la mayor velocidad de resolución y permitió
alcanzar un desempeño elevado utilizando recompensa rala.

La ablación respaldó experimentalmente la utilidad de HER.
El controlador manual mantuvo una ventaja en suavidad, lo
que identifica una oportunidad de mejora para una eventual
implementación física.
