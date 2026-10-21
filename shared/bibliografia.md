# Bibliografía (Layer 3)

Formato: referencia — qué tomamos. Marcado [verificar] = cita armada de memoria o desde un abstract; leer
el original antes de citarlo en el informe.

## Paper disparador

- K. Yang, S. Won, J. E. Park, J. Jeon, J. J. Wie. "Magnetic swarm intelligence of mass-produced,
  programmable microrobot assemblies for versatile task execution." *Device* (Cell Press), dic. 2024.
  DOI: 10.1016/j.device.2024.100626.
  — Microrobots cúbicos (~600 µm, partículas NdFeB) que se auto-ensamblan por interacción dipolar y se
  conducen con un campo rotante global. Tareas: trepar obstáculos ~5× su altura, mover carga ~350× su
  peso, desobstruir tubos. Limitación declarada: dependen de un campo externo y no tienen autonomía.
  **Nuestro aporte en esa dirección:** el "cerebro" que decide el campo es una política aprendida.

## Manipulación magnética en el plano

- J. Zemánek, Z. Hurák et al. Plataforma MagMan (CTU Praga): arreglo planar de bobinas con núcleo de hierro
  que mueve bolitas de acero; control por linealización por realimentación invirtiendo un modelo de fuerza.
  Tesis doctoral de J. Zemánek (2018), CTU. — Valida que el problema físico es real y da un modelo de
  fuerza simplificado; es nuestro baseline "clásico" conceptual.

## RL para control magnético

- M. Abbasi et al. "Autonomous 3D positional control of a magnetic microrobot using reinforcement
  learning." *Nature Machine Intelligence*, 2024. DOI: 10.1038/s42256-023-00779-2.
  — Entrenan en simulación y transfieren a un sistema real de bobinas; superan a PID.
- M. R. Behrens, W. C. Ruder. "Smart magnetic microrobots learn to swim with deep reinforcement
  learning." *Advanced Intelligent Systems*, 2022. arXiv:2201.05599. — SAC con un arreglo de 6 bobinas.

## Control de enjambres con entrada global (sub-actuación)

- A. Becker et al. "Massive uniform manipulation: controlling large populations of simple robots with a
  common input signal." IROS 2013. [verificar] — Muchos robots, una sola entrada: hay que romper la
  simetría con obstáculos/paredes. Es exactamente nuestro problema con 2 fuentes y N partículas.

## RL (técnicas que usamos)

- Sutton & Barto, *Reinforcement Learning: An Introduction* (bibliografía obligatoria).
- Graesser & Keng, *Foundations of Deep RL* (bibliografía obligatoria).
- Schulman et al. 2017, PPO. — Haarnoja et al. 2018, SAC. — Fujimoto et al. 2018, TD3.
- Andrychowicz et al. 2017, Hindsight Experience Replay.
- Raffin et al. 2022, "Smooth exploration for robotic RL" (gSDE).
- Ng, Harada, Russell 1999, reward shaping basado en potencial.
- Tobin et al. 2017, domain randomization.
- Agarwal et al. 2021, "Deep RL at the edge of the statistical precipice" (IQM, `rliable`).

## Metodología de trabajo

- J. Van Clief, D. McDermott. "Interpretable Context Methodology: Folder Structure as Agent
  Architecture." arXiv:2603.16021, 2026. — Estructura de este workspace.
