# 6. Métodos

Esta sección describe qué algoritmos usamos y por qué, cómo es el PPO que implementamos nosotros y cómo
comprobamos que está bien hecho. Los resultados de la comparación están en la sección 7.

## 6.1 Qué algoritmos y por qué

El agente elige 4 números continuos por paso (velocidad del motor y velocidades de la mesa en x, y, z) y tiene
que llevar el estado a un objetivo que cambia en cada episodio. Es control continuo condicionado por objetivo.
La pregunta 2 de la propuesta es qué familia rinde más ahí con el mismo presupuesto de pasos: una que aprende
solo de la experiencia de la política actual (*on-policy*) o una que guarda y reutiliza la experiencia vieja
(*off-policy*). Elegimos un algoritmo de cada familia y los comparamos con un controlador que no aprende.

| Algoritmo | Familia | Implementación | Recompensa | Tareas | Para qué está |
|---|---|---|---|---|---|
| PPO propio | on-policy | nuestra, un solo archivo | densa | Llevar; Juntar con 3 robots | el algoritmo que escribimos desde cero |
| PPO de SB3, configuración equivalente | on-policy | Stable-Baselines3 | densa | Llevar; Juntar con 3 robots | validar el PPO propio |
| PPO de SB3, configuración alternativa | on-policy | Stable-Baselines3 | densa | Llevar | evaluar otra configuración de PPO |
| SAC | off-policy | Stable-Baselines3 | densa | Llevar | el representante off-policy |
| SAC + HER | off-policy | Stable-Baselines3 | rala | Llevar; Juntar con 3 y 5 robots | aprender solo con "llegó / no llegó"; pedido del profesor |
| SAC con recompensa rala, sin HER | off-policy | Stable-Baselines3 | rala | Llevar | separar el efecto de HER del efecto de cambiar la recompensa |
| Controlador a mano | no aprende | `src/magswarm/baselines.py` | — | Llevar; Juntar con 3 y 5 robots | piso de referencia (sección 5) |

**PPO** (Schulman et al., 2017) es un método de gradiente de política con actor y crítico. Corre con varios
entornos en paralelo y entra entero en un archivo, por eso es el que implementamos nosotros.

**SAC** (Haarnoja et al., 2018) guarda todas las transiciones en un *replay buffer* y entrena con ellas muchas
veces. Con 100.000 pasos de entorno, SAC hace 90.000 actualizaciones de gradiente; nuestro PPO hace 3.920
(sección 6.3). Por eso esperábamos que rindiera más por muestra.

**HER** (Andrychowicz et al., 2017) resuelve el problema de la recompensa rala. Si el robot no llegó al
objetivo, la transición igual se guarda una segunda vez como si el objetivo hubiera sido el lugar al que sí
llegó, y ahí la recompensa es de éxito. HER necesita un *replay buffer*: cambiar el objetivo después de actuar
solo tiene sentido en un algoritmo off-policy. Por eso PPO usa la recompensa densa y no tiene versión con HER.

La recompensa densa de Llevar es $-d/20 + 1$ al llegar, con $d$ la distancia al objetivo en mm. La rala es
$-1$ fuera de la tolerancia de 5 mm y $0$ adentro. Como las dos recompensas no se pueden comparar entre sí,
todos los algoritmos se comparan por porcentaje de éxito.

## 6.2 Protocolo común

Todos los algoritmos se corren igual, para que las curvas se puedan comparar:

- **Presupuesto:** 100.000 pasos de entorno nominales por corrida. SAC completa 100.000; el PPO propio y su validación equivalente en SB3 completan 100.352; el PPO alternativo de SB3 completa 102.400, para finalizar el último rollout.
- **Semillas de entrenamiento:** 0 a 4 (5 corridas por algoritmo).
- **Evaluación:** aproximadamente cada 5.000 pasos, según el tamaño de los rollouts, 20 episodios con las semillas de entorno 10.000 a 10.019. Son los mismos 20 episodios para todas las políticas de RL. La política actúa sin azar: se usa la media de la acción.
- **Métrica:** porcentaje de episodios con éxito. También se anota el retorno medio.
- **Estadística:** media intercuartil (IQM) y media del éxito final sobre las 5 semillas, con intervalo de
  confianza del 95 % por *bootstrap* estratificado, calculados con `rliable` (Agarwal et al., 2021).
- **Controlador a mano:** no entrena. Su "semilla" $k$ es la tanda de 20 episodios con semillas de entorno
  $10.000 + 20k$ a $10.019 + 20k$.

Cada episodio dura como mucho 300 pasos (15 s simulados) y termina antes si hay éxito.

## 6.3 PPO propio

Está en `scripts/ppo_propio.py`: un solo archivo de 231 líneas, sin clases auxiliares, al estilo de CleanRL
(Huang et al., 2022). No usa Stable-Baselines3; solo PyTorch y Gymnasium.

### El ciclo

Se repite hasta gastar el presupuesto:

1. **Juntar experiencia.** 8 entornos en paralelo corren la política actual durante 128 pasos cada uno:
   1.024 transiciones por tanda.
2. **Calcular ventajas con GAE** (Schulman et al., 2016). La ventaja $A_t$ dice cuánto mejor salió la acción de
   lo que esperaba el crítico. Con $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$,
   $A_t = \delta_t + \gamma\lambda A_{t+1}$, calculado de atrás hacia adelante y cortando en el fin de episodio.
3. **Actualizar.** 10 pasadas sobre esas 1.024 transiciones, en lotes mezclados de 256: 40 pasos de gradiente
   por tanda. Después la experiencia se descarta.

Con 100.000 pasos son 98 tandas (100.352 pasos reales) y 3.920 pasos de gradiente.

### La pérdida

$$L = L^{\text{clip}} + c_v \,\big(V_\theta(s_t) - R_t\big)^2 - c_e\, H[\pi_\theta(\cdot \mid s_t)]$$

$$L^{\text{clip}} = -\min\big(\rho_t \hat{A}_t,\ \text{clip}(\rho_t,\ 1-\epsilon,\ 1+\epsilon)\,\hat{A}_t\big), \qquad
\rho_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{vieja}}(a_t \mid s_t)}$$

$\rho_t$ mide cuánto cambió la probabilidad de la acción respecto de la política que juntó los datos. El recorte
hace que alejarse más de $\epsilon$ no dé ganancia, y eso permite reusar la misma tanda 10 veces sin que la
política se vaya lejos de la que generó los datos. $R_t = A_t + V(s_t)$ es el objetivo del crítico y
$\hat{A}_t$ es la ventaja normalizada dentro del lote (media 0, desvío 1).

### Redes y política

- Actor y crítico son dos redes separadas, cada una con 2 capas ocultas de 64 neuronas y activación tanh.
- La entrada es la observación aplanada: 445 números en Llevar y 447 en Juntar con 3 robots.
- El actor devuelve la media de las 4 acciones. La acción se sortea de una gaussiana con esa media y un desvío
  que no depende del estado: es un parámetro aprendido por acción, que arranca en 1.
- Inicialización ortogonal, con ganancia 0,01 en la última capa del actor, para que al principio las medias
  queden cerca de 0.

### Detalles de implementación que importan en este entorno

- **Observación a $[-1, 1]$.** Las posiciones llegan en mm (0 a 120) y el resto ya está en $[-1, 1]$. Se
  reescala todo con los límites del espacio de observación, que son fijos. No hay estadísticas móviles.
- **Recompensa por 0,1.** Mantiene chicos los valores que tiene que predecir el crítico. Solo se aplica al
  entrenar: el retorno que se informa es el del entorno.
- **Truncar no es terminar.** Si el episodio se corta por tiempo sin éxito, el futuro sigue existiendo. En ese
  caso se suma $\gamma V(s_{\text{final}})$ a la última recompensa, como si el episodio siguiera (Pardo et al.,
  2018). Solo el éxito cuenta como estado terminal.
- **Acción sin recortar.** El entorno recorta la acción a $[-1, 1]$. En el lote se guarda la acción sorteada,
  que es la que corresponde a la probabilidad que se usa en $\rho_t$.
- **Norma del gradiente** recortada a 0,5 y Adam con $\epsilon = 10^{-5}$.

### Hiperparámetros

| Hiperparámetro | Valor |
|---|---|
| Entornos en paralelo × pasos por tanda | 8 × 128 |
| Pasadas por tanda / tamaño de lote | 10 / 256 |
| Tasa de aprendizaje | $3 \cdot 10^{-4}$, fija |
| $\gamma$ / $\lambda$ de GAE | 0,99 / 0,95 |
| Recorte $\epsilon$ | 0,2 |
| Coeficiente del crítico $c_v$ / de entropía $c_e$ | 0,5 / 0 |
| Escala de la recompensa | 0,1 |

La tasa de aprendizaje, $\gamma$, $\lambda$, $\epsilon$, los coeficientes y las 10 pasadas son los valores por
defecto de Stable-Baselines3. No se ajustaron para esta tarea, y en Juntar se usaron los mismos. Dos variantes
que se probaron en las semillas que fallan (tasa de aprendizaje que baja hasta 0, y tandas de 4.096 pasos) no
cambiaron el resultado. Esas dos pruebas son con el entorno del 20/11 (`colapso_ppo_propio.md`).

## 6.4 Validación del PPO propio

Para saber si el PPO propio está bien implementado lo comparamos con el PPO de Stable-Baselines3 configurado
igual (`scripts/validar_ppo_propio.py`): los hiperparámetros de la tabla anterior, la misma red, la misma
observación reescalada, la misma recompensa por 0,1, las mismas semillas y el mismo protocolo de evaluación. Lo
que SB3 hace por defecto ya coincide con nuestra implementación: tanh, inicialización ortogonal, desvío inicial
1, ventajas normalizadas por lote y el mismo tratamiento del corte por tiempo. Si las dos son el mismo algoritmo,
tienen que rendir parecido.

| Implementación | Éxito final por semilla (%) | Media [IC 95 %] | IQM [IC 95 %] | Media de toda la curva [IC 95 %] |
|---|---|---|---|---|
| PPO propio | 85 / 50 / 15 / 10 / 45 | 41 [19, 64] | 37 [12, 73] | 33 [20, 46] |
| PPO de SB3, misma configuración | 75 / 0 / 15 / 15 / 70 | 35 [9, 62] | 33 [5, 73] | 31 [17, 45] |

*Tabla 6.1. Llevar, física del 1/12, 100.000 pasos, semillas 0 a 4, éxito en los 20 episodios de evaluación.
Media e IQM del éxito final con `rliable` (bootstrap estratificado, 10.000 remuestreos). "Media de toda la
curva" es el promedio del éxito en las 20 evaluaciones posteriores al paso 0, con bootstrap sobre las 5 semillas.
Sin entrenar, las dos políticas logran 28 % y 27 %.*

- Los intervalos se superponen casi enteros, en el éxito final y en el promedio de la curva.
- Una corrida del PPO propio termina mejor que una de SB3 en 0,56 de los 25 pares posibles. Si fueran iguales,
  sería 0,5.
- Las dos muestran el mismo patrón: algunas semillas aprenden (45 a 85 %) y otras terminan por debajo de la
  política sin entrenar (0 a 15 %). La dispersión también se observa con la implementación de SB3.
- Con 5 semillas y esta dispersión, la comparación aporta evidencia de consistencia entre implementaciones, pero no demuestra equivalencia estadística ni descarta todos los posibles errores.

Otras dos comprobaciones:

- **Determinismo.** Con la misma semilla, `ppo_propio.py` escribe el mismo CSV byte a byte. Se comprobó en las 5
  semillas de Llevar y en la semilla 0 de Juntar, corridas el 2/12 y repetidas el 4/12.
- **Tamaño de las actualizaciones.** En las corridas con el entorno del 20/11, la divergencia KL aproximada
  entre la política vieja y la nueva quedó por debajo de 0,012 y la fracción de muestras recortadas por debajo
  de 0,23. No hay saltos de política.

### Validación en Juntar (3 robots)

| Implementación | Media [IC 95 %] | IQM [IC 95 %] |
|---|---|---|
| PPO propio | 6 [1, 13] | 3,3 [0, 15] |
| PPO de SB3, misma configuración | 5 [0, 13] | 1,7 [0, 15] |

Ambas implementaciones completaron 100.352 pasos efectivos por semilla.
El PPO de SB3 obtuvo 20 / 0 / 0 / 5 / 0 % de éxito final.
Se utilizaron cinco semillas y el mismo protocolo de evaluación.

### Configuración alternativa de PPO en Llevar

El PPO de SB3 de configuración alternativa, con 16 entornos,
rollouts de 256 pasos y redes de 256 neuronas, obtuvo
45 / 45 / 55 / 15 / 10 % de éxito final.

Su media fue 34 % [18, 49] y su IQM fue 35 % [11,7, 51,7],
con IC del 95 % calculados mediante rliable.
Cada semilla completó 102.400 pasos efectivos.

En conjunto, los resultados de Llevar y Juntar indican que
el bajo rendimiento observado no parece atribuible exclusivamente
a la implementación propia de PPO. Esto no implica que PPO sea
incapaz de resolver las tareas con otras configuraciones.

## 6.5 SAC y SAC + HER

Usamos las implementaciones de Stable-Baselines3 (Raffin et al., 2021), sin modificarlas.

SAC es un actor-crítico off-policy que maximiza el retorno más la entropía de la política. Aprende dos funciones
$Q$ y usa la menor de las dos para no sobreestimar; cada una tiene una copia lenta (red objetivo) que se
actualiza con $\tau$. El peso de la entropía se ajusta solo durante el entrenamiento.

| Hiperparámetro | SAC y SAC + HER en Llevar | SAC + HER en Juntar |
|---|---|---|
| Tasa de aprendizaje | $3 \cdot 10^{-4}$ | igual |
| *Replay buffer* | $10^6$ transiciones | $10^5$ |
| Tamaño de lote | 256 | igual |
| $\gamma$ / $\tau$ | 0,98 / 0,005 | igual |
| Coeficiente de entropía | automático | igual |
| Pasos al azar antes de entrenar | 10.000 | igual |
| Pasos de gradiente por paso de entorno | 1 | igual |
| Redes | 2 capas de 256, ReLU | igual |
| HER | 4 objetivos cambiados por transición, estrategia `future` | igual |

- La observación se pasa como diccionario (`MultiInputPolicy`), con el objetivo logrado y el objetivo pedido
  aparte. HER los necesita para cambiar el objetivo y recalcular la recompensa.
- La estrategia `future` toma como objetivo nuevo un estado alcanzado más adelante en el mismo episodio.
- En Juntar el *buffer* es de $10^5$ porque con $10^6$ cada corrida reservaba unos 3,6 GB de memoria. Como el
  presupuesto es de 100.000 pasos, guarda las mismas transiciones.
- Los hiperparámetros son los puntos de partida de `stages/05_entrenamiento/references/algoritmos.md`. Tampoco
  se ajustaron.

El PPO de SB3 alternativo que entra en la comparación de Llevar usa su propia configuración (16 entornos × 256 pasos,
lotes de 1.024, redes de 2 capas de 256 con ReLU, observación en diccionario con los objetivos reescalados a [-1, 1]). No es la misma que
la del PPO propio; la corrida con la misma configuración es la de la sección 6.4.

## 6.6 Qué limita a PPO en este entorno

Las acciones son velocidades que el actuador integra, y cada episodio arranca con el imán lo más lejos posible
de la mesa (42 mm), donde el campo es más débil. Para mover un robot hay que bajar el imán y girar el motor
durante muchos pasos seguidos. Con el imán arriba, el retorno casi no depende de lo que haga el agente, lo que podría reducir la señal de aprendizaje disponible para PPO. El ruido de exploración es independiente en cada
paso, y rara vez baja el imán por sí solo.

Al mirar la política final de cada semilla en los 20 episodios de evaluación se ven dos formas de fallar: el
imán queda arriba con el motor parado, o el imán baja pero la mesa termina contra una pared. En Juntar, las 5
semillas del PPO propio dejan el imán entre 41 y 42 mm en los 20 episodios. El detalle por semilla y los arreglos que se
probaron están en `stages/05_entrenamiento/output/colapso_ppo_propio.md`.

No hicimos un experimento que aísle por qué SAC no cae ahí. Dos diferencias del algoritmo apuntan en esa
dirección: SAC guarda y reutiliza las transiciones en las que el imán bajó, mientras que PPO las usa en una tanda
y las descarta; y el término de entropía sostiene la exploración durante todo el entrenamiento.

## Referencias de esta sección

Datos bibliográficos contrastados con los registros de publicación.

- Schulman, Wolski, Dhariwal, Radford, Klimov. "Proximal Policy Optimization Algorithms." arXiv:1707.06347, 2017.
- Schulman, Moritz, Levine, Jordan, Abbeel. "High-Dimensional Continuous Control Using Generalized Advantage
  Estimation." ICLR 2016. arXiv:1506.02438.
- Haarnoja, Zhou, Abbeel, Levine. "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning
  with a Stochastic Actor." ICML 2018.
- Andrychowicz et al. "Hindsight Experience Replay." NeurIPS 2017.
- Pardo, Tavakoli, Levdik, Kormushev. "Time Limits in Reinforcement Learning." ICML 2018. PMLR 80.
- Huang et al. "CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms."
  JMLR, 23(274), 2022.
- Raffin et al. "Stable-Baselines3: Reliable Reinforcement Learning Implementations." JMLR, 22(268), 2021.
- Agarwal et al. "Deep Reinforcement Learning at the Edge of the Statistical Precipice." NeurIPS 2021.

---

## Pendientes antes de entregar (esto no va en el informe)

- Las pruebas de KL y de variantes de hiperparámetros son con el entorno del 20/11. No se repitieron con la
  física del 1/12.
- La explicación de por qué SAC no cae en la trampa (sección 6.6) es una hipótesis, no un resultado.
