# Por qué algunas semillas del PPO propio no aprenden Llevar (21/11)

Con el entorno del 20/11, el PPO propio (`scripts/ppo_propio.py`, 100.000 pasos) termina con 15 / 70 / 55 / 5 / 75 %
de éxito en las semillas 0 a 4. Media: 44 %, con IC 95 % de 4 a 84 %. La política sin entrenar logra 19 %.
Las semillas 0 y 3 terminan peor que sin entrenar. Esta nota explica por qué.

## La trampa

Cada episodio empieza con el imán lo más lejos posible de la mesa (gap de 42 mm, el campo más débil) y con el motor
parado (`TaskSpec.init_rig` en `src/magswarm/tasks.py`). Además, las acciones son velocidades que el actuador integra: el actor no dice "poné el imán
a 11 mm" sino "bajalo un poco". Un sesgo chico en la media, sostenido durante 300 pasos, lleva el gap o la mesa
hasta su tope.

Para mover el robot hay que bajar el imán y hacerlo girar. La política final de cada semilla, con la acción media,
en los 20 episodios de evaluación:

| Semilla | Éxito | Gap al final | Motor | Mesa al final |
|---|---|---|---|---|
| 1 (anda) | 85 % | baja hasta 11 mm, el mínimo | gira a ~4 Hz | cerca del centro |
| 0 | 15 % | 42 mm en los 20 episodios | gira a 4–8 Hz | contra la pared y = 120 mm |
| 3 | 5 % | 42 mm en los 20 episodios | parado | contra la pared y = 0 |

La semilla 0 aprendió a bajar el imán y llegó a 70 % de éxito a los 45.000 pasos. Después la media de la acción de
z se volvió negativa (≈ −0,2) y perdió lo aprendido. El éxito durante el entrenamiento, con azar, también cae (de 87 %
a ~20 %), así que no es un efecto de evaluar con la acción media. La semilla 3 nunca aprendió a bajarlo y terminó
apagando el motor.

## Por qué PPO no sale de ahí

Con el imán lejos, el robot casi no responde a lo que haga el agente. El retorno deja de depender de las acciones,
el crítico no puede predecirlo y las ventajas quedan en puro ruido, así que PPO no tiene gradiente para salir. En
las dos semillas el crítico explica ~0 % de la varianza de los retornos durante los primeros 45.000 pasos.

La exploración tampoco ayuda. El ruido gaussiano es independiente en cada paso (desvío de 0,9 a 1,0), así que el gap
hace una caminata al azar desde el tope y rara vez llega solo a la zona de campo fuerte. Si una semilla no descubre
temprano que bajar el imán sirve, queda atrapada.

## Lo que se descartó

- **La media del actor fuera de [−1, 1].** No pasa en la semilla 0. En la 3 pasa al final, en el motor, cuando ya había fallado.
- **El desvío de la política.** Apenas baja de 1,0 a 0,9.
- **Saltos de KL o de fracción recortada.** El KL queda por debajo de 0,012 y la fracción recortada por debajo de 0,23.

## Arreglos probados (semillas 0 y 3)

| Variante | Semilla 0 | Semilla 3 |
|---|---|---|
| Original | 15 % | 5 % |
| lr que baja linealmente hasta 0 (como CleanRL) | 15 % | 25 % |
| Lo anterior + tandas de 4.096 pasos (8 × 512, minibatch 1.024) | 0 % | 50 % |

En todas las corridas que fallan, el imán termina arriba (gap medio de 33 a 42 mm). La que llega a 50 % lo baja a
13 mm. Cambiar hiperparámetros no saca a PPO de la trampa: solo cambia qué semilla cae en ella.

## Qué hacer

- El PPO propio queda como está. En el informe, el IC ancho se explica por esta trampa.
- El arreglo de fondo está en el entorno: arrancar cada episodio con el gap (y quizás la frecuencia del motor) al
  azar dentro de sus rangos. Afecta a todos los algoritmos, así que hay que acordarlo con Nallib antes de las
  corridas finales.
- Cuando esté el PPO de SB3, ver si cae en la misma trampa.

El diagnóstico se hizo con una copia instrumentada de `ppo_propio.py` que no está en el repo.

## Con la física del 1/12 (4/12)

El 3/12 entró a `main` la física revisada: imanes más anchos, gap de 9,6 a 42 mm, fricción recalibrada y el eje z
3 veces más rápido (90 mm/s). Todo lo de arriba es del entorno del 20/11. Con la física nueva, y sin tocar el
algoritmo:

**Llevar.** Éxito final 85 / 50 / 15 / 10 / 45 %, media 41 % (IC 95 % de 3 a 79 %). Sin entrenar: 28 %. Es el mismo
resultado que antes (44 %), con otras semillas fallando. La política final de cada semilla, en los 20 episodios de
evaluación:

| Semilla | Éxito | Gap al final | Motor | Mesa al final (episodios que fallan) |
|---|---|---|---|---|
| 0 | 85 % | baja al mínimo (9,6 mm) | ~3,5 Hz | lejos de las paredes |
| 1 | 50 % | 21 mm de media; arriba en 4 de 20 | ~2,5 Hz | hacia la pared x = 120 mm |
| 2 | 15 % | baja al mínimo | ~2,4 Hz | en la esquina (119, 120) mm |
| 3 | 10 % | 42 mm en los 20 episodios | parado | en la esquina (0, 0) |
| 4 | 45 % | baja al mínimo | ~2,3 Hz | cerca de la pared x = 120 mm |

La semilla 3 cae en la misma trampa que antes: imán arriba y motor parado. Las semillas 2 y 4 fallan de otra forma:
bajan el imán y giran el motor, pero llevan la mesa hacia una pared o una esquina. Es el mismo mecanismo de fondo
(la acción es una velocidad, y un sesgo sostenido de la media lleva el actuador a su tope), ahora en x e y. Que el
eje z sea más rápido no alcanzó para que todas las semillas descubran que conviene bajar el imán.

**Juntar con 3 robots** (`--tarea gather --n 3`, recompensa densa). Éxito final 5 / 0 / 0 / 5 / 20 %, media 6 %
(IC 95 % de 0 a 16 %). Sin entrenar: 18 %. No aprende: el retorno no mejora en ninguna semilla. En las 5 semillas
la política final deja el imán a 41–42 mm en los 20 episodios. Con la misma física y los mismos episodios,
SAC + HER llega a 100 % en las 5 semillas y el controlador a mano a 30 % (rama `algo-nallib`).
SAC + HER trabaja con los imanes a 20–25 mm y el campo a 15 Hz, justo la zona a la que este PPO no llega.

La comparación en Juntar no es pareja en todo: PPO usa la recompensa densa y los hiperparámetros de Llevar sin
ajustar, y SAC + HER la recompensa rala. Falta el PPO de SB3 en Juntar para separar el algoritmo de esta
implementación.

Para mirar las políticas se usó `scripts/mirar_politica.py`: carga los pesos de `runs/` y juega los 20 episodios de
evaluación con la acción media. Juega los episodios de a uno, así que puede diferir en un episodio del CSV, que los
juega en paralelo.
