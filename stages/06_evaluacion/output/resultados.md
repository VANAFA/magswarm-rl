# Resultados experimentales consolidados

## 1. Protocolo experimental

Los resultados oficiales corresponden a la física del 01/12/2026.

Se utilizaron cinco semillas de entrenamiento (0–4) por
configuración de RL y 100.000 pasos nominales por corrida.

SAC completó 100.000 pasos efectivos, PPO propio y su
validación equivalente en SB3 completaron 100.352,
y PPO SB3 alternativo completó 102.400.

Las evaluaciones periódicas de RL utilizan 20 episodios
deterministas con semillas de entorno 10.000–10.019.
El controlador manual utiliza cinco tandas de 20 episodios
con semillas distintas entre tandas.

La comparación utiliza el éxito final, IQM, media e
intervalos de confianza del 95 % mediante 10.000
remuestreos bootstrap con rliable.

La probabilidad de mejora considera los empates con peso 0,5.

## 2. Comparación entre RL y control manual en Llevar


| Algoritmo | Corridas | IQM (%) [IC 95 %] | Media (%) [IC 95 %] | P. mejora vs. manual [IC 95 %] |
|---|---:|---|---|---|
| Controlador manual | 5 | 93,3 [86,7; 95,0] | 92,0 [88,0; 95,0] | — |
| PPO propio | 5 | 36,7 [11,7; 73,3] | 41,0 [19,0; 64,0] | 0,02 [0,00; 0,12] |
| PPO de SB3 | 5 | 35,0 [11,7; 51,7] | 34,0 [18,0; 49,0] | 0,00 [0,00; 0,00] |
| SAC denso | 5 | 100,0 [100,0; 100,0] | 100,0 [100,0; 100,0] | 1,00 [1,00; 1,00] |
| SAC + HER | 5 | 95,0 [90,0; 100,0] | 95,0 [91,0; 99,0] | 0,66 [0,28; 0,94] |
| SAC rala sin HER | 5 | 68,3 [60,0; 78,3] | 69,0 [62,0; 76,0] | 0,00 [0,00; 0,00] |


![IQM y media con IC 95 %](comparacion_llevar/comparacion_iqm.png)

![Perfiles de desempeño](comparacion_llevar/comparacion_perfiles.png)



SAC denso obtuvo el mayor éxito final observado: 100 %,
frente al 92 % del controlador manual.

SAC + HER alcanzó 95 %, mientras que las configuraciones
evaluadas de PPO propio y PPO SB3 alternativo obtuvieron
41 % y 34 %, respectivamente.

El intervalo [100; 100] refleja la ausencia de variación
entre las cinco corridas observadas, no una garantía universal.

## 3. Comparación en Juntar

### Tres partículas


| Algoritmo | Corridas | IQM (%) [IC 95 %] | Media (%) [IC 95 %] | P. mejora vs. manual [IC 95 %] |
|---|---:|---|---|---|
| Controlador manual | 5 | 28,3 [18,3; 45,0] | 30,0 [21,0; 40,0] | — |
| PPO propio | 5 | 3,3 [0,0; 15,0] | 6,0 [1,0; 13,0] | 0,04 [0,00; 0,24] |
| PPO de SB3 | 5 | 1,7 [0,0; 15,0] | 5,0 [0,0; 13,0] | 0,04 [0,00; 0,24] |
| SAC + HER | 5 | 100,0 [100,0; 100,0] | 100,0 [100,0; 100,0] | 1,00 [1,00; 1,00] |


![IQM y media con IC 95 %](comparacion_juntar_n3/comparacion_iqm.png)

![Perfiles de desempeño](comparacion_juntar_n3/comparacion_perfiles.png)



### Cinco partículas


| Algoritmo | Corridas | IQM (%) [IC 95 %] | Media (%) [IC 95 %] | P. mejora vs. manual [IC 95 %] |
|---|---:|---|---|---|
| Controlador manual | 5 | 10,0 [10,0; 13,3] | 11,0 [10,0; 13,0] | — |
| SAC + HER | 5 | 100,0 [100,0; 100,0] | 100,0 [100,0; 100,0] | 1,00 [1,00; 1,00] |


![IQM y media con IC 95 %](comparacion_juntar_n5/comparacion_iqm.png)

![Perfiles de desempeño](comparacion_juntar_n5/comparacion_perfiles.png)



SAC + HER obtuvo 100 % de éxito observado tanto con tres
como con cinco partículas, frente al 30 % y 11 %
del controlador manual, respectivamente.

Con tres partículas, PPO propio obtuvo 6 % y su validación
equivalente en SB3 obtuvo 5 %.

La comparación entre PPO y SAC + HER no permite aislar
exclusivamente el efecto del algoritmo, ya que también
difieren las funciones de recompensa.

### Robustez ante variaciones fisicas

Las cinco politicas oficiales de SAC + HER para N=3
se evaluaron sin reentrenamiento, modificando un parametro
fisico por vez y utilizando los 20 episodios del protocolo.

| Configuracion | Exito medio (%) |
|---|---:|
| nominal | 100.0 |
| damping 50 | 100.0 |
| damping 200 | 100.0 |
| friction 0.30 | 99.0 |
| friction 0.50 | 100.0 |
| friction_robot 0.15 | 100.0 |
| friction_robot 0.35 | 100.0 |

El exito medio se mantuvo entre 99 y 100 % en las
configuraciones evaluadas. Esto aporta evidencia de
robustez en simulacion, no de transferencia fisica real
ni de robustez frente a cambios simultaneos.

### Mantenimiento del exito

Se evaluaron las cinco politicas oficiales de cada N
sin finalizar el episodio al alcanzar el primer exito.

| Metrica (%) | N=3 | N=5 |
|---|---:|---:|
| Exito alcanzado | 100.0 | 100.0 |
| Exito 1 s despues | 65.0 | 79.0 |
| Exito 3 s despues | 67.0 | 81.0 |
| Exito 5 s despues | 68.0 | 83.0 |
| Tiempo en exito despues del primero | 69.0 | 81.8 |
| Exito final | 65.0 | 84.0 |
| Todos los robots adentro al final | 100.0 | 100.0 |

Alcanzar el objetivo no garantiza mantener el criterio
de exito durante el resto del episodio.
El entrenamiento nominal finaliza al alcanzar el primer
exito y no optimiza explicitamente su mantenimiento.

Estos experimentos adicionales se presentan mediante
estadisticas descriptivas, sin intervalos de confianza.

Fuentes:
- `stages/05_entrenamiento/output/experimentos_extra/robustez_n3.csv`.
- `stages/05_entrenamiento/output/experimentos_extra/sostener_exito.csv`.
- `scripts/hold_success.py`.


## 4. Validación de la implementación propia de PPO

| Tarea | PPO propio, media [IC 95 %] | PPO SB3 equivalente, media [IC 95 %] |
|---|---|---|
| Llevar | 41 [19; 64] | 35 [9; 62] |
| Juntar, N=3 | 6 [1; 13] | 5 [0; 13] |

Las dos implementaciones utilizan configuraciones equivalentes
y cinco semillas por tarea.

La similitud del desempeño aporta evidencia de que las
dificultades observadas no son atribuibles exclusivamente
a la implementación propia. No demuestra equivalencia
estadística ni descarta todos los errores posibles.

La configuración alternativa de PPO SB3 en Llevar
(34 % de éxito medio) constituye un experimento distinto.

Fuente complementaria:
`stages/07_informe_defensa/output/seccion_06_metodos.md`.


## 5. Evaluación independiente y métricas físicas de Llevar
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


## 6. Ablación de HER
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



## 7. Análisis de estrategias y modos de fallo

En las evaluaciones del PPO propio se observaron dos
modos de fallo: mantener el imán alejado de la mesa
o terminar contra una pared.

En Juntar, las cinco políticas de PPO propio mantuvieron
el imán entre 41 y 42 mm durante las evaluaciones descritas
en el análisis de colapso.

La reutilización de experiencias de SAC y su objetivo
de máxima entropía son posibles explicaciones de su
mejor desempeño. No se realizó una ablación que permita
establecer ese mecanismo causal.

En Llevar, SAC denso presentó el menor indicador energético,
SAC + HER resolvió más rápidamente los episodios exitosos
y el controlador manual produjo acciones más suaves.

Evidencias:
- `stages/05_entrenamiento/output/colapso_ppo_propio.md`.
- Tabla de métricas físicas de la sección 5.
- Videos en `evidencias_joaco/videos/`.


## 8. Validación de recompensas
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


## 9. Tiempos de entrenamiento de SAC en Llevar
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



## 10. Limitaciones experimentales

- Cinco semillas de entrenamiento por configuración.
- Presupuestos efectivos ligeramente distintos por el tamaño
  de los rollouts de PPO.
- Los intervalos bootstrap describen la variabilidad observada
  entre corridas, condicionada a los escenarios evaluados.
- Las evaluaciones independientes de 100 episodios por política
  disponibles para SAC en Llevar no constituyen una evaluación
  independiente equivalente de todos los algoritmos.
- El controlador manual utiliza tandas diferentes de escenarios
  en la comparación periódica.
- Igualdad de medias no implica equivalencia estadística.
- Los retornos de recompensas densas y ralas no son directamente
  comparables.
- El gate interno de validación de recompensas no se alcanzó.
- Robustez de Llevar no reevaluada con la física definitiva.
- Metadatos de las corridas de SAC registrados sobre un árbol
  de trabajo con cambios sin confirmar.
- Resultados de simulación, sin validación física real.

## 11. Evidencias y trazabilidad

- Curvas por semilla:
  `stages/05_entrenamiento/output/curvas/`.
- Registro:
  `stages/05_entrenamiento/output/registro_experimentos.md`.
- Comparaciones estadísticas: los tres directorios
  `comparacion_llevar`, `comparacion_juntar_n3` y
  `comparacion_juntar_n5`.
- Evaluaciones independientes, configuraciones y metadatos
  de SAC en Llevar: `evidencias_joaco/`.
- Implementaciones y evaluación: `scripts/`.
- Configuraciones: `configs/`.

## 12. Conclusiones

Dentro de las configuraciones evaluadas, SAC presentó el
mejor desempeño en Llevar y SAC + HER en Juntar.

La ablación con recompensa rala aporta evidencia experimental
a favor del uso de HER.

La validación cruzada de PPO muestra dificultades similares
entre la implementación propia y Stable-Baselines3.

El controlador manual conserva una ventaja en suavidad
de las acciones, relevante para una futura implementación
física.
