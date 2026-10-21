# Programa I404 y cobertura del proyecto (Layer 3)

Cada tema del programa, y dónde lo toca el proyecto. "Núcleo" = está en el alcance mínimo;
"extensión" = sólo si sobra tiempo; "oral" = no se implementa pero hay que poder discutirlo con el proyecto
como ejemplo.

| Tema del programa | Cómo aparece en MagSwarm-RL | Nivel |
|---|---|---|
| MDP total y parcialmente observable, benchmarks | Formulación del entorno; observación por imagen con ruido de cámara = POMDP | núcleo |
| Behavioral cloning / imitación | Pre-entrenar la política con demostraciones del controlador scripteado | núcleo |
| Policy gradient básico (REINFORCE, baselines, ARS) | ARS como baseline barato en la tarea de 1 partícula | extensión |
| Actor-crítico (Q, V, ventaja) | Base de PPO/SAC/TD3; GAE en PPO | núcleo |
| Métodos de valor (DQN, Double DQN, Rainbow) | Variante con acciones discretizadas (8 direcciones × 3 intensidades) para comparar | extensión |
| PG avanzado (TRPO, PPO) | PPO con entornos vectorizados | núcleo |
| Actor-crítico avanzado (TD3, SAC) | SAC y TD3 en control continuo; SAC + HER para objetivos | núcleo |
| Exploración (ruido paramétrico, SDE) | Ruido gaussiano i.i.d. vs gSDE: suavidad del movimiento de las fuentes | núcleo |
| Control óptimo, HJB | Caso de 1 partícula con fuerza en forma cerrada: controlador analítico y MPC como referencia | núcleo (MPC) / oral (HJB) |
| Model-based (aprender modelo, modelo + política) | MPC con modelo aprendido de la dinámica del enjambre | extensión |
| RLHF | Preferencias humanas sobre "qué tan bien formó la figura" | oral |
| RL con modelos secuenciales | Política con memoria (LSTM/transformer) bajo observación parcial | extensión |
| Inferencia y control | Interpretación de SAC como inferencia (máxima entropía) | oral |
| Offline RL | Entrenar con el buffer de demostraciones + corridas viejas (IQL/CQL) | extensión |
| Inverso, transferencia, meta-aprendizaje | Domain randomization y transferencia a parámetros físicos / N no vistos | núcleo (transferencia) |
| Problemas abiertos | Sim-to-real, control de enjambres sub-actuados | oral |
