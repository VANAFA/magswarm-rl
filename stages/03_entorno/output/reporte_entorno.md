# Reporte de la etapa 03 — Entorno

Borrador hecho con asistencia de IA (ver `shared/declaracion_ia.md`), 2026-11-05. Pendiente del review gate.

## Qué se implementó

Código en `src/magswarm/` (paquete instalable con `pip install -e .`, Python ≥ 3.11).

| Archivo | Contenido |
|---|---|
| `physics.py` | Campo de dipolos verticales con jacobiano analítico, fuerza sobre partículas, dipolo-dipolo, contacto blando, paredes, integrador sobreamortiguado, acción de las fuentes |
| `tasks.py` | `TaskSpec` y dos tareas: `ReachTask` (N0) y `GatherTask` (N2), con recompensa vectorizada para HER |
| `env.py` | `MagSwarmEnv` (Gymnasium) según `references/api_entorno.md`, y `make_env("reach" \| "gather", ...)` |
| `render.py` | Render pygame `human` y `rgb_array`, con estilo "dark" y estilo "paper" |
| `baselines.py` | Baseline analítico N0 y pastor N2 (leen el estado verdadero del simulador) |
| `scripts/demo.py` | Ventana interactiva: teclado, baseline o acciones aleatorias |

Para correr la demo:

```bash
.venv/bin/python scripts/demo.py --task gather --n 20 --kind permanent --style paper
```

Teclas: WASD y Q/E mueven y regulan la fuente 1. Las flechas y coma/punto hacen lo mismo con la fuente 2.
Tab cambia de controlador. F, G, V, M y H prenden y apagan capas. P cambia el estilo. Espacio pausa,
R reinicia y Esc sale.

### Dos modelos de partícula (`PhysicsParams.particle_kind`)

- `"soft"` (por defecto, el núcleo de la propuesta): hierro blando con momento inducido `m = s³B`
  (con saturación) y fuerza `s³∇|B|²`.
- `"permanent"` (como los microrobots NdFeB de Yang et al. 2024): momento fijo en el plano, de tamaño
  `m_perm·s³` y ángulo θᵢ. La fuerza es `∇(m·B)`. El torque `(m×B)_z`, que incluye el campo de las demás
  partículas, lo hace girar contra el arrastre rotacional de Stokes `(4/3)a²γ`. En la observación
  vectorial se agregan `(cos θᵢ, sin θᵢ)`.

Consecuencia física: una partícula blanda se queda justo encima de la fuente. Una permanente orbita en
ρ = 0.5 h, donde |B_xy| es máximo, y forma cadenas cabeza-cola entre las dos fuentes. Esto se parece al
"orbital dragging" del paper.

### Representación del campo

- **Estilo "dark"** (por defecto): la mesa se tiñe según |B|. El tono sale de B_z: rojo es norte hacia
  arriba, azul es sur hacia arriba y blanco es campo en el plano. Encima van líneas de campo trazadas desde
  cada fuente, con flechas. Las fuentes se dibujan como bobinas con N/S. Cada partícula muestra su
  momento: una flecha para la parte en el plano, un punto para la parte vertical y una línea blanca cuando
  forma cadena.
- **Estilo "paper"**: fondo claro, partículas oscuras y anotaciones en rojo, como en los videos de
  Yang et al. 2024. Por defecto no muestra el mapa de |B|.

Nota: según lo recuperado del paper, no dibujan líneas de campo ni mapas. El campo se describe por
B_max y la frecuencia de rotación, y cada robot lleva una flecha "M". El fulltext no fue accesible
(HTTP 403), así que esto sale de captions, del abstract y de prensa. Hay que verificarlo con el original.

## Tests

`SDL_VIDEODRIVER=dummy .venv/bin/python -m pytest -q` da **31 tests en verde**.

- `test_physics.py` (15): los 7 tests mínimos de `fisica_magnetica.md` (‖B‖² y ∇‖B‖² contra la forma
  cerrada y contra diferencias finitas, máximo de fuerza en ρ ≈ 0.342 h, convergencia sobre la fuente,
  cabeza-cola atrae y lado a lado repele, Σ fuerzas internas = 0, convergencia en Δt, nadie atraviesa
  paredes en 10³ pasos aleatorios). Además: polaridad relativa, cadenas, partículas grandes más rápidas,
  y 4 tests de partículas permanentes (fuerza = ∇(m·B), alineación y órbita en ρ = 0.5, consistencia
  campo/fuerza dipolar y cadena cabeza-cola).
- `test_env.py` (12): `check_env` sin warnings para reach/gather × vector/imagen y para permanentes,
  formas de los espacios, determinismo con seed, `compute_reward` de HER igual a la recompensa de `step`,
  `options` de `reset`, domain randomization, terminación por éxito y render `rgb_array`.
- `test_baselines.py` (4): los baselines resuelven sus tareas.

## Baselines (20 seeds)

| Tarea | Partículas | Éxito | Largo medio | Nota |
|---|---|---|---|---|
| N0 reach | soft | 20/20 | 27 pasos | |
| N0 reach | permanent | 20/20 | 72 pasos | |
| N2 gather (N=10) | soft | 20/20 | 199 pasos | 90 % adentro al cerrar |
| N2 gather (N=10) | permanent | 5/20 | 482 pasos | 96 % adentro, pero orbitan en anillo y el criterio de dispersión no se cumple |

## Throughput (un proceso, sin render, acciones aleatorias)

| Partículas | N = 1 | N = 10 | N = 40 |
|---|---|---|---|
| soft, pasos/s | 347 | 198 | 76 |
| permanent, pasos/s | 329 | 158 | 56 |

Render y paso juntos dan ~25 fps con N = 20.

**No se alcanza la meta de 2 000 pasos/s con N = 10.** Cada paso son 25 sub-pasos, y con N chico el
costo es overhead de NumPy por llamada. Los 25 sub-pasos hacen falta por estabilidad del contacto
(Δt < γ/k_c = 1/400). Propuesta, en orden: (1) `numba` en `total_forces` + `integrate_particles`;
(2) bajar `contact_stiffness` y los sub-pasos juntos; (3) `SubprocVecEnv` con 8 procesos, que da
~1 500 pasos/s ya.

## Videos para el review gate

- `random_gather_soft.gif` — acciones aleatorias, N = 10.
- `baseline_reach_soft.gif` — baseline analítico N0.
- `baseline_gather_soft.gif` — pastor N2 con partículas blandas.
- `baseline_gather_permanent_paper.gif` — pastor N2 con partículas permanentes, estilo "paper".

## Desvíos respecto de la especificación

- Las fuentes arrancan apagadas (u = 0) y u cambia como máximo 0.25 por paso. El baseline N2 depende de
  esto: tiene que esperar a que la fuente se apague antes de soltar la carga.
- Observación imagen: no codifica la orientación de las partículas permanentes.
- Las partículas permanentes tienen el momento siempre en el plano. No pivotean ni trepan como en el
  paper, porque la simulación es 2D. Son esferas, no cuboides, así que no se distinguen las cadenas
  HT/SC/FF.
- El desplazamiento por sub-paso está limitado a un radio y el giro a 0.2 rad, para que nada atraviese
  contactos. Es un artificio numérico.

## Problemas aguas arriba

- `stages/02_modelo_fisico/output/modelo_fisico.md` **no existe**. La física se implementó directo desde
  `02_modelo_fisico/references/fisica_magnetica.md`, con unidades adimensionales (largo h, campo
  μ₀m_max/4πh³). Los valores de parámetros están en `PhysicsParams` y no pasaron por el review de la
  etapa 02. Falta que Persona A los valide o los cambie.
- Etapa 04: con partículas permanentes, el criterio de éxito de N2 (dispersión ≤ R/2) casi nunca se
  cumple, porque orbitan en anillo. Hay que definir el éxito por modelo de partícula.
- Etapa 01: la propuesta deja las partículas imantadas como extensión. Ya están implementadas detrás de
  un flag. Falta decidir si pasan al núcleo.
