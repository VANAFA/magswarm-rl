# MagSwarm-RL: dos imanes que aprenden a pastorear un enjambre

**Proyecto final — I404 Aprendizaje por Refuerzo, UdeSA, Primavera 2026**
Grupo de 3 · Borrador v0.1 · 2026-10-21 · _estado: para revisión del equipo_

---

## 1. Resumen

Construimos un simulador de una mesa con **dos fuentes magnéticas móviles debajo** (electroimanes montados
en pórticos XY, con intensidad y polaridad controlables) y **N partículas ferromagnéticas encima**.
Entrenamos con RL una política que mueve las dos fuentes para que el enjambre haga lo que le pedimos:
llevar una partícula a un punto, juntar el enjambre, separarlo por tamaño, formar una figura dibujada por
nosotros o empujar una carga no magnética.

El problema es interesante porque está **sub-actuado**: 2 actuadores (6 grados de libertad continuos)
controlan N ≫ 2 partículas que además interactúan entre sí. No existe un controlador clásico obvio para
"formá la letra U con 30 partículas". Para resolverlo, la política tiene que encontrar estrategias como
barrer, partir el enjambre o usar la interferencia entre las dos fuentes. Eso es lo que queremos que
aprenda.

## 2. De dónde sale la idea

Yang et al. (*Device*, 2024) fabrican en masa microrobots magnéticos que se auto-ensamblan por interacción
dipolar y, conducidos por un campo rotante, trepan obstáculos, transportan carga y desobstruyen tubos.
Los propios autores señalan la limitación: el sistema **depende de un campo externo que alguien diseña a
mano y no tiene autonomía**. La plataforma MagMan (CTU Praga) muestra lo mismo a escala de mesa: un arreglo
de bobinas mueve bolitas de acero, pero con un controlador basado en invertir un modelo, pensado para pocas
bolitas. Abbasi et al. (*Nat. Mach. Intell.*, 2024) mostraron que RL entrenado en simulación puede controlar
un microrobot magnético real mejor que un PID, pero con **un** robot.

**Nuestro hueco:** que la política aprendida reemplace al humano que diseña el campo, con **muchas**
partículas y **pocas** fuentes, y con un objetivo que se le pueda cambiar en tiempo de ejecución.

## 3. Cómo moldeamos la idea original

| Idea original | Qué cambiamos | Por qué |
|---|---|---|
| "Dos puntos de una mesa magnetizada" | Dos **fuentes móviles** (posición + intensidad con signo) a una profundidad *h* bajo la mesa | Con fuentes fijas y partículas blandas, cada fuente sólo atrae hacia sí misma y el espacio de control casi no existe. Moviéndolas, el problema es rico. La polaridad relativa importa porque los campos se suman y el término cruzado 2·B₁·B₂ cambia de signo |
| "Que hagan lo que le pidamos" | Política **condicionada por objetivo**: el objetivo es un mapa de ocupación (una imagen) | Una sola política resuelve cualquier figura, y en el oral podemos dibujar una figura nueva con el mouse y ver al enjambre formarla |
| "Entrenar un modelo con RL" | Comparación de familias de algoritmos + currículum de tareas + transferencia | La cátedra evalúa que entendamos fortalezas y debilidades de cada familia, no sólo que algo funcione |
| Partículas genéricas | Esferas de hierro **blandas** (se imantan por inducción) de 1 o 2 tamaños | Física simple y correcta. Además, la fuerza escala ~a³ y el arrastre ~a, entonces las partículas grandes son más rápidas y se pueden **clasificar por tamaño**. Las imantadas (NdFeB, como en el paper) quedan como extensión |

## 4. El entorno

Detalle de ecuaciones y parámetros en la etapa 02. Resumen:

- **Mesa:** cuadrado de lado L con paredes; opcionalmente obstáculos y una carga no magnética.
- **Fuentes (k = 1, 2):** dipolos verticales a profundidad *h*, en posición sₖ ∈ ℝ², con momento uₖ·m_max,
  uₖ ∈ [−1, 1]. Velocidad máxima de pórtico, distancia mínima entre pórticos y límite de variación de corriente.
- **Partículas (i = 1…N):** esferas blandas. Momento inducido ∝ B (con saturación) y fuerza
  F = (Vχ/2μ₀)·∇|B|² proyectada en el plano. Además, interacción dipolo-dipolo entre partículas (forman
  cadenas, como en el paper), repulsión de contacto, arrastre viscoso (dinámica sobreamortiguada) y fricción
  estática opcional (zona muerta).
- **Acción:** a ∈ [−1, 1]⁶ = (vₓ, v_y, u) para cada fuente. Frecuencia de control ~20 Hz, con sub-pasos de
  integración.
- **Observación (dos variantes):**
  - *vector:* posiciones de las fuentes, intensidades, partículas (padding a N_max) y objetivo. Para tareas
    con pocas partículas.
  - *imagen:* grilla 64×64 con canales {ocupación de partículas, objetivo, fuentes}, procesada con CNN.
    Para enjambres y figuras arbitrarias. Con ruido y oclusión de "cámara" es un POMDP.
- **Episodio:** 200–500 pasos; termina al cumplir el criterio de éxito o por tiempo.

## 5. Tareas (currículum)

| Nivel | Tarea | Objetivo | Recompensa base | Alcance |
|---|---|---|---|---|
| N0 | **Llevar** | 1 partícula a un punto aleatorio | −distancia (shaping por potencial) + bono de éxito; versión rala para HER | núcleo |
| N1 | **Seguir** | 1 partícula recorre una trayectoria (dibujar una letra) | −error de seguimiento | extensión |
| N2 | **Juntar** | N = 10–30 partículas dentro de un círculo objetivo | fracción dentro + −dispersión | núcleo |
| N3 | **Clasificar** | partículas de 2 tamaños a 2 zonas distintas | fracción correctamente ubicada | núcleo si N2 sale rápido |
| N4 | **Formar** | el enjambre ocupa una figura objetivo (letra, anillo, línea) | −distancia de Chamfer/Sinkhorn entre partículas y figura | núcleo (es la demo) |
| N5 | **Transportar** | el enjambre empuja una caja no magnética a una meta, con obstáculos | −distancia caja–meta | extensión |

Siempre se suma una penalización de energía λ·Σuₖ² y otra de cambio brusco de acción.

## 6. Preguntas que el proyecto responde

1. **Sub-actuación:** ¿puede una política controlar N partículas con 2 fuentes? ¿Cómo cae el desempeño al
   crecer N? ¿Aprende a usar la polaridad relativa?
2. **Familias de algoritmos:** en control continuo condicionado por objetivo, ¿qué rinde más por muestra y
   por hora de cómputo: on-policy (PPO) u off-policy (SAC, TD3, SAC + HER)?
3. **Exploración:** ¿gSDE produce movimientos de fuente más suaves y realistas que el ruido i.i.d. sin
   perder desempeño?
4. **Generalización:** con domain randomization (χ, fricción, *h*, N), ¿la política transfiere a parámetros
   físicos y figuras que no vio?
5. **Interpretación:** ¿qué estrategias emergen? Las caracterizamos visualmente y con métricas (por ejemplo,
   distancia entre fuentes a lo largo del episodio, uso de polaridad opuesta).

## 7. Algoritmos y experimentos

| Exp. | Pregunta | Qué comparamos | Tarea | Tema del programa |
|---|---|---|---|---|
| E1 | 2 | PPO vs SAC vs TD3 | N0, N2 | PG avanzado, actor-crítico avanzado |
| E2 | 2 | SAC denso vs SAC + HER ralo | N0, N4 | objetivos, replay |
| E3 | 3 | ruido gaussiano vs gSDE | N2 | exploración (SDE) |
| E4 | — | desde cero vs pre-entrenado con BC sobre demostraciones del baseline scripteado | N2 | imitación |
| E5 | — | RL vs MPC (CEM con el simulador como oráculo) vs controlador analítico | N0, N2 | control óptimo |
| E6 | 4 | entrenado con/sin domain randomization, evaluado fuera de distribución | N2, N4 | transferencia |
| E7 | 1 | desempeño vs N ∈ {5, 10, 20, 40} | N2 | — |
| E8* | — | 2 agentes independientes (IPPO) vs 1 controlador central | N3 | extensión |

**Implementación propia:** el grupo implementa SAC (o PPO) desde cero en estilo CleanRL y lo valida contra
Stable-Baselines3 en N0. Así mostramos que entendemos el algoritmo y no sólo la API. El resto de las
comparaciones usan SB3 para ahorrar tiempo.

**Baselines no-RL** (sin ellos no sabemos si la política es buena):
- *Analítico (N0):* la fuerza de un dipolo vertical sobre una partícula tiene forma cerrada y el máximo de
  |B|² está justo encima de la fuente. Basta con llevar la fuente bajo la partícula y después a la meta.
- *Pastor scripteado (N2):* ir a la partícula más alejada y arrastrarla hacia el centro objetivo.
- *MPC/CEM:* planificación con el simulador real como modelo. Es la cota superior "con trampa".

## 8. Métricas

Tasa de éxito, error final (distancia o Chamfer), tiempo hasta el éxito, energía Σu², suavidad
(Σ‖aₜ − aₜ₋₁‖²), eficiencia en muestras (área bajo la curva de aprendizaje) y tiempo de pared. Comparaciones
con ≥ 5 seeds, IQM e IC 95 % por bootstrap. Las métricas se calculan **aparte** de la recompensa, para
detectar reward hacking.

## 9. Alcance

- **Mínimo aprobable:** entorno validado + N0 y N2 resueltos + E1, E5 + informe.
- **Objetivo:** lo anterior + N4 condicionado por objetivo + E2, E3, E4, E6, E7 + demo interactiva + SAC propio.
- **Extensión:** N1, N3, N5, E8, partículas imantadas con campo rotante (acercándonos al paper),
  model-based con modelo aprendido, offline RL sobre el buffer acumulado.

## 10. Plan de trabajo (8 semanas, fechas a confirmar)

| Semana | Desde | A — Física/entorno | B — Algoritmos | C — Tareas/evaluación |
|---|---|---|---|---|
| S1 | 26/10 | modelo físico + tests analíticos | setup del repo, SB3, logging, configs | métricas, baseline analítico N0 |
| S2 | 02/11 | `MagSwarmEnv` N0 + render + `check_env` | PPO/SAC en N0 | recompensa N0 (densa y rala), pastor N2 |
| S3 | 09/11 | multipartícula + dipolo-dipolo + vectorizar | SAC propio, HER | recompensa N2, protocolo de evaluación |
| S4 | 16/11 | observación por imagen, ruido de cámara | E1, E3 (gSDE) | demostraciones + BC (E4) |
| S5 | 23/11 | domain randomization, obstáculos | N4 condicionado por figura | MPC/CEM (E5) |
| S6 | 30/11 | extensiones (N3/N5) | E2, E6, E7 | figuras y análisis de estrategias |
| S7 | 07/12 | congelar código | corridas finales con seeds | informe |
| S8 | 14/12 | demo interactiva | slides | ensayo del oral (todos rotan temas) |

**Hito de control (fin de S3):** si N2 no aprende para entonces, recortamos N4 a figuras fijas y priorizamos
N3. El objetivo es tener resultados completos, no un sistema ambicioso a medias.

## 11. Riesgos

| Riesgo | Mitigación |
|---|---|
| Simulación inestable (contacto rígido, fuerzas que divergen) | Unidades adimensionales, sub-pasos, límite de velocidad, tests contra la solución analítica de 1 partícula |
| Simulación lenta con N grande | Fuerzas pares vectorizadas en NumPy, `numba` si hace falta, N ≤ 40, entornos en paralelo |
| N4 demasiado difícil | Currículum N0 → N2 → N4, BC desde el pastor scripteado, HER, figuras fáciles primero |
| Reward hacking | Métricas independientes de la recompensa y revisión de videos en cada gate |
| Poco tiempo | Alcance en tres niveles y hito de control en S3 |
| Uso de IA no permitido | Confirmar con la cátedra y mantener `shared/declaracion_ia.md` |

## 12. Decisiones abiertas para el equipo

1. ¿Fuentes móviles (esta propuesta) o arreglo fijo de bobinas tipo MagMan? Las móviles son más ricas y
   más cercanas a la idea original. Las bobinas, más fáciles de llevar a hardware.
2. ¿Medio viscoso (partículas en líquido, como microrobots) o mesa seca con fricción? Propuesta:
   sobreamortiguado con fricción estática opcional.
3. ¿Qué algoritmo implementamos desde cero, SAC o PPO?
4. ¿La demo del oral es "dibujá una figura" (N4) o "clasificación por tamaño" (N3)?

## Problemas aguas arriba

Ninguno (primera etapa).

## Referencias

Ver `shared/bibliografia.md`.
