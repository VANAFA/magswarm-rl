# Modelo físico (etapa 02)

Borrador hecho con asistencia de IA a partir del código (`src/magswarm/physics.py`, `field.py`) y del reporte de la
etapa 03 (ver `shared/declaracion_ia.md`). Fecha: 2026-12-03. **Pendiente del review gate:** Nallib lo presenta al
equipo.

Esta especificación se escribió después del código: el modelo cambió cuatro veces por pedidos del equipo (05/11,
12/11, 20/11 y 01/12; la historia está en `stages/03_entorno/output/reporte_entorno.md`). Lo que sigue es el modelo
de la física del **2026-12-01**, la única con la que se pueden comparar curvas.

## 1. Qué se modela y qué cambió respecto de la propuesta

| Propuesta (etapa 01) | Modelo actual | Por qué |
|---|---|---|
| Dos fuentes dipolares móviles a una profundidad *h*, con intensidad y signo | El actuador de Yang et al. 2024: una barra con dos bloques de NdFeB de polaridad opuesta que gira en sentido horario sobre un eje vertical, montada en un stage x/y/z | El equipo pidió reproducir el paper "a rajatabla" (12/11) |
| Esferas de hierro blandas | Cuboides de 0.6 × 0.3 × 0.3 mm de epoxi + NdFeB, con momento remanente (robots HT, SC o FF) y una parte inducida | Son los robots del paper |
| Dinámica sobreamortiguada en un líquido | Cuerpos rígidos con inercia en una mesa seca, con fricción de Coulomb (MuJoCo) | El paper trabaja en seco; el pivoteo, el lanzamiento y la pérdida del arrastre orbital arriba de 7 Hz dependen de la inercia |
| Unidades adimensionales | mm, mg, s y mT | Cada parámetro se contrasta directamente con un número del paper |

Las consecuencias de este cambio para el resto del proyecto están en "Problemas aguas arriba".

## 2. Unidades

Longitud en mm, masa en mg, tiempo en s, campo en mT. Así la fuerza sale en nN (mg·mm/s² = 10⁻⁹ N), el torque en
nN·mm y el momento magnético en nA·m² (10⁻⁹ A·m²), y las ecuaciones de abajo no llevan factores de conversión salvo
μ₀/4π = 10⁻⁴ mT·mm³/(nA·m²).

## 3. Actuador

Estado: posición del eje (x, y), gap g (distancia de la mesa a la cara de los imanes), ángulo de la barra θ,
frecuencia f y velocidades del stage (vₓ, v_y, v_z). Acción a ∈ [−1, 1]⁴, convertida en consignas:

- f* = ½(a₀ + 1) · 15 Hz (−1 = parado, +1 = 15 Hz);
- vₓ* = 20 mm/s · a₁, v_y* = 20 mm/s · a₂;
- ġ* = −90 mm/s · a₃ (a₃ > 0 acerca los imanes y refuerza el campo).

Dinámica, integrada cada 0.5 ms (`step_rig`):

- **Motor:** f se acerca a f* con rampa de 15 Hz/s y queda en [0, 15] Hz; θ ← (θ − 2π f Δt) mod 2π (sólo sentido
  horario, como el paper).
- **Stage, por eje:** la velocidad se acerca a la consigna con aceleración acotada (200 mm/s² en x/y, 900 mm/s² en
  z) y frena antes del final de carrera, como un controlador de movimiento: la velocidad máxima hacia un tope es
  √(2 a d) − aΔt, con d la distancia al tope. Recorrido: x, y ∈ [0, 120] mm; g ∈ [9.6, 42] mm.

## 4. Campo de los imanes (`field.py`)

Cada imán es un cuboide uniformemente polarizado (semiejes a, b, c; polarización J vertical). Fórmula cerrada
(Yang 1990; Engel-Herbert y Hesjedal 2005), la que usa Magpylib, en el marco del bloque:

- Bₓ = −(J/4π) Σ sᵢⱼₖ ln(yⱼ + r), B_y = −(J/4π) Σ sᵢⱼₖ ln(xᵢ + r), B_z = (J/4π) Σ sᵢⱼₖ atan2(xᵢ yⱼ, zₖ r),

con la suma sobre los 8 vértices, xᵢ = x ∓ a (ídem y, z), r = √(xᵢ² + yⱼ² + zₖ²) y sᵢⱼₖ = (−1)^(i+j+k). Los dos
bloques están a ±R del eje sobre la barra, uno con el norte hacia arriba y el otro con el sur; el campo total es la
suma rotada por θ y trasladada al eje. El jacobiano J_B = ∂B/∂x se calcula por diferencias centrales (paso
10⁻³ mm) en el marco del bloque y se rota: J_B = Rot · J_local · Rotᵀ.

Geometría (el paper no da medidas): ajustada por cuadrados mínimos a todas sus mediciones de campo a la vez (perfil
de B_max de la Fig. 5A a 13 y 42 mm, Fig. S4 y Fig. S19). Bloques de 43.6 × 20.0 × 21.8 mm, centros a R = 34.8 mm
del eje, J = 1338 mT (NdFeB N42) y `gap_offset` = 4.2 mm entre la "distancia" de la Fig. S19 y la cara del imán.
Con el gap mínimo de 9.6 mm, B_max = 0.35 T, el máximo del sistema que da el paper.

**Relación con `references/fisica_magnetica.md`.** La referencia trata cada fuente como un dipolo vertical. Lejos
del bloque (distancia ≫ 44 mm) el cuboide tiende a un dipolo de momento J·V/μ₀ y la fórmula de la referencia vale;
a la distancia de trabajo (10–60 mm) no, y por eso se usa la fórmula cerrada. En lugar de comparar contra el
dipolo, los tests comparan contra Magpylib (coincide a 10⁻⁹).

## 5. Robots

Cuboides de 0.6 × 0.3 × 0.3 mm y 0.1 mg, cuerpos rígidos en MuJoCo (3 juntas prismáticas sin amortiguamiento y una
rótula con amortiguamiento rotacional), con gravedad, contacto caja–mesa y caja–caja y fricción seca.

**Momento.** m = m_rem · R(q) · (cos α, sin α, 0) + χ B, con m_rem = 1068 nA·m² (10.68 emu/g × 0.1 mg, Fig. 1C),
α = 0°, 45° o 90° (HT, SC, FF) y χ = 5 nA·m²/mT (≈ 5 emu/g por kOe, Fig. S1, zona lineal).

**Fuerza y torque de los imanes.**

- F = ∇(m_rem · B + χ |B|²/2) = J_Bᵀ (m_rem + χ B). Es la forma de la referencia para la parte blanda
  (F = (Vχ/2μ₀) ∇|B|²) más la del dipolo permanente.
- τ = m_rem × B. La parte inducida es paralela a B y no hace torque.

**Entre robots.** Cada momento se reparte en K dipolos puntuales en los centros de una grilla de celdas del cuerpo
(`pole_grid` = (2, 1): dos cubos de 0.3 mm, K = 2, cada uno con m/K). Entre los dipolos p del robot a y q del robot
c, con r = x_c,q − x_a,p, d = max(|r|, 0.3 mm) y u = r/d:

- F_c = 3·10⁻⁴/d⁴ · [(m_a·u) m_c + (m_c·u) m_a + (m_a·m_c) u − 5 (m_a·u)(m_c·u) u], la fórmula de la referencia;
- F_a = −F_c, y el torque sobre cada robot suma m × B_otro más el brazo de la fuerza (offset × F).

Se ignoran los pares a más de 3 mm (decae como 1/d⁴). Contra un prisma uniformemente imantado (grilla de
20 × 10 × 10 dipolos, convergida al ~1 %), las cuatro uniones de los ensambles del paper quedan entre −13 % y
−17 % (`fig_contacto.png`).

**Contacto y disipación (calibrados, ver § 7).** Fricción robot–mesa μ = 0.40, robot–robot μ = 0.25, cono
piramidal, `condim` = 3 (sólo fricción de deslizamiento); constante de tiempo del contacto 4·Δt_sim = 0.4 ms con
amortiguamiento crítico; amortiguamiento rotacional 100 nN·mm·s.

## 6. Integración

- MuJoCo con integrador `implicitfast`, Δt_sim = 0.1 ms.
- Cada `field_every` = 5 pasos (0.5 ms) se mueve el actuador y se recalculan fuerzas y torques magnéticos, que se
  mantienen constantes hasta la actualización siguiente.
- Paso de control: 50 ms (100 actualizaciones y 500 pasos de MuJoCo).
- **Criterio de estabilidad:** mantener el torque fijo es estable mientras field_every · Δt_sim < 2 c_rot/(m B)
  (0.72 ms a 260 mT con c_rot = 100 nN·mm·s); 0.5 ms cumple. Sin el amortiguamiento rotacional, un robot oscila a
  ~2 kHz (el torque magnético es ~1700 veces el de la gravedad).
- Un robot que salta el borde de la mesa vuelve adentro, apoyado y quieto (la placa del paper los contiene).

Desde el 2026-12-03 `World.step` ejecuta el actuador y las fuerzas compilados con numba en una sola llamada
(`advance_chunk`). Da bit a bit lo mismo que el lazo en Python (`step_rig` + `_update_forces`): lo verifica
`test_compiled_step_is_bit_identical_to_the_python_reference` y se comprobó en 9 escenarios (Juntar con 3, 5 y 10
robots, Llevar y el actuador contra sus topes). Las curvas entrenadas con la física del 01/12 siguen valiendo.

## 7. Parámetros

| Parámetro | Valor | Origen |
|---|---|---|
| Robots: tamaño, masa, m_rem | 0.6 × 0.3 × 0.3 mm, 0.1 mg, 1068 nA·m² | paper (Methods, Fig. 1C) |
| Susceptibilidad χ | 5 nA·m²/mT | paper (Fig. S1, zona lineal) |
| Frecuencia máxima, B_max del sistema | 15 Hz, 0.35 T | paper (Methods) |
| Gap | 9.6–42 mm | paper (Fig. S19 hasta 13 mm; 9.6 mm da 0.35 T) |
| Bloques: tamaño, R, J, `gap_offset` | 43.6 × 20.0 × 21.8 mm, 34.8 mm, 1338 mT, 4.2 mm | ajuste a la Fig. 5A, S4 y S19 (costo 0.26) |
| Velocidad del eje z | 90 mm/s, 900 mm/s² | acotada por la Fig. S22 y el Video S5 (gira → orbita en ~0.4 s) |
| Rampa del motor | 15 Hz/s | supuesto |
| Stage x/y | 20 mm/s, 200 mm/s² | supuesto (la balsa del paper va a 17.8 mm/s) |
| Mesa y borde | 120 mm, borde de 2 mm | supuesto |
| μ robot–mesa | 0.40 | calibrado: pivoteo a 3 cm (Fig. 2H, 2J) y arrastre orbital de 1 a 6 Hz (Fig. S23) |
| μ robot–robot | 0.25 | calibrado: Nmax HT = 14 (Fig. S7), enjambres de 200 a 10 Hz (Fig. 4D) |
| Amortiguamiento rotacional | 100 nN·mm·s | calibrado: desfase del giro (Fig. S13) |
| Δt_sim, `field_every`, Δt_control | 0.1 ms, 5, 50 ms | estabilidad (§ 6); el control es un supuesto |

**Domain randomization.** `PhysicsParams.randomize = {nombre: (bajo, alto)}` se muestrea en cada `reset`. Las
corridas oficiales no lo usan. Rangos sugeridos, del barrido de calibración: amortiguamiento 50–200, μ robot–mesa
0.30–0.50, μ robot–robot 0.15–0.35. En ese rango las políticas de SAC + HER de Juntar con 3 robots mantienen
99–100 % de éxito sin haberlo visto (`stages/05_entrenamiento/output/experimentos_extra/robustez_n3.csv`, rama
`algo-nallib`).

## 8. Simplificaciones y sus consecuencias

| Simplificación | Consecuencia |
|---|---|
| Imanes como bloques ideales con geometría ajustada (el paper no da medidas) | B_max queda 19–22 % corto a 27 y 38 mm de gap (Fig. S19), y no se cumplen a la vez los "gradientes de B_max" de la Fig. S19 y el perfil de la Fig. 5A (el paper no es coherente entre ambos) |
| Momento remanente fijo e inducido lineal e isótropo | No hay saturación ni histéresis. Hasta 0.35 T la Fig. S1 es casi lineal; un campo mayor sobreestimaría la atracción. Sin anisotropía de forma, la parte inducida no hace torque |
| Dos dipolos por robot, sin inducción mutua entre robots | Uniones 13–17 % más débiles que un prisma real; en cadenas largas la atracción queda algo subestimada |
| Corte de la interacción a 3 mm | Ensambles separados no se ven: despreciable (1/d⁴) |
| Fricción de Coulomb con el mismo μ estático y dinámico, sin adhesión | Las rupturas de ensambles son más abruptas; el arranque desde el reposo no tiene histéresis |
| Torque y fuerza fijos durante 0.5 ms | Estable (§ 6); con Δt/2 el radio de la órbita cambia menos de 2.5 % (`test_orbit_converges_with_half_the_time_step`) |
| Mesa plana, seca, sin obstáculos ni líquido | No se puede trepar, lanzar por encima de un obstáculo, empujar cargas ni formar la balsa |
| Régimen de 15 Hz | La revolución (1.0–1.9 mm contra 2.2–7 mm) y el lanzamiento (245 contra 648 mm/s) quedan cortos. Una política que use 15 Hz explota un régimen que el modelo no reproduce bien |
| Geometría que cumple los perfiles de campo | A 4–6 Hz la órbita se abre a 34–42 mm (paper ~30); la reunión después del arrastre orbital tarda 3–4 s (paper 1.3–2.5) |
| Enjambres de entrenamiento chicos (3 a 40 robots) | Al subir los imanes, un enjambre chico se va casi entero a un imán; el de 100–200 del paper se parte en dos |
| Campo estático débil | Con el motor parado, un robot a 60 mm del eje se desliza 24 mm en 2 s (el paper no lo reporta; a 20 y 40 mm no se mueve) |

Cumplimiento global: 73 de 96 números del paper dentro de tolerancia (`scripts/paper_check.py`,
`fig_cumplimiento.png`).

## 9. Tests

`SDL_VIDEODRIVER=dummy python -m pytest -q`: 34 tests en verde en `etapa-03-entorno` (2026-12-03). Contra los tests
mínimos de `references/fisica_magnetica.md`:

| Test mínimo | Cómo se cubre |
|---|---|
| 1. ‖B‖² = forma cerrada | Reemplazado: el campo coincide con Magpylib (`test_field_matches_magpylib`) y con las Fig. S4, S19 y 5A (`test_field_against_the_paper`). No hay dipolo vertical que comparar |
| 2. Gradiente analítico = diferencias finitas | `test_field_jacobian_is_the_derivative` y `test_force_from_the_magnets_is_the_gradient_of_the_energy` |
| 3. Captura en ρ = 0, fuerza máxima en 0.342 h | No aplica: es la propiedad de un dipolo vertical. La reemplazan el arrastre orbital (`test_orbital_dragging_follows_slow_and_is_lost_fast`) y la quietud en el campo débil (`test_a_lone_robot_stays_put_in_the_weak_static_field`) |
| 4. Cabeza-cola atrae, lado a lado repele | `test_robot_robot_forces_cancel_and_head_to_tail_attracts` y `test_robot_robot_bonds_match_a_uniformly_magnetised_prism` (incluye la repulsión HT de costado) |
| 5. Σ fuerzas internas = 0 | `test_robot_robot_forces_cancel_and_head_to_tail_attracts` |
| 6. Convergencia temporal con Δt/2 | `test_orbit_converges_with_half_the_time_step` (nuevo, 2026-12-03) |
| 7. Nadie atraviesa las paredes con acciones al azar | `test_robots_stay_on_the_workspace_under_random_actions` |

Además: actuador (rampa, sentido de giro, límites del stage), giro de ensambles en el lugar, equivalencia del paso
compilado y la API del entorno (`tests/test_env.py`).

## 10. Respuesta a la pregunta del review gate

**¿Es lo bastante rico para que la sub-actuación sea interesante?** Sí. Un único campo mueve a todos los robots, y
lo que hace depende del régimen: con los imanes lejos el enjambre gira en el lugar, cerca lo arrastran en órbita, y
moviendo el eje z el agente pasa de uno a otro en fracciones de segundo. Juntar exige combinar los dos.

**¿Es lo bastante simple para simular miles de pasos por segundo?** No. Con un proceso (Ryzen 7 5700, máquina
cargada, 2026-12-03) da 379 pasos/s con 1 robot, 176 con 3, 105 con 5 y 28 con 10. El 60–80 % del tiempo es MuJoCo,
que no se puede acelerar sin cambiar Δt_sim, o sea la física. Alcanza para el presupuesto del proyecto: SAC + HER
hizo 100 k pasos en ~67 min (3 robots) y ~89 min (5 robots) por semilla, con varias semillas en paralelo.

## Figuras

Generadas por `scripts/physics_figures.py` (los números del paper salen de `paper_check.json`):

- `fig_campo_mapa.png`: |B| en la mesa y líneas de campo a 13 y 42 mm de gap.
- `fig_campo_validacion.png`: B_max contra la distancia al eje (Fig. 5A) y contra el gap (Fig. S19).
- `fig_orbita.png`: radio del arrastre orbital por frecuencia contra la Fig. S23, y la pérdida arriba de 7 Hz.
- `fig_contacto.png`: fuerzas entre robots contra el prisma, con 2 cubos (ahora) y 3 celdas (antes).
- `fig_cumplimiento.png`: números del paper que reproduce el simulador, por grupo.
- `fig_entorno.png`: Juntar con 10 robots a 13 mm y 2.5 Hz. En la ampliación los robots están inclinados ~55°: se
  alinean con el campo, que cerca del imán es casi vertical (B_z/|B| ≈ 0.8).

## Problemas aguas arriba

- **Etapa 01:** la propuesta sigue describiendo fuentes dipolares móviles, partículas blandas, medio viscoso y
  clasificación por tamaño (que con robots idénticos no existe). Hay que actualizar las secciones 3, 4, 5 y 12.
- **`_config/convenciones.md`** pide física adimensional; el modelo usa unidades del paper (§ 2). Conviene cambiar la
  regla.
- **`references/fisica_magnetica.md`** describe el modelo de la propuesta (dipolos verticales, esferas blandas,
  sobreamortiguado). Las fórmulas dipolo–dipolo y de la parte blanda siguen valiendo; el resto conviene reemplazarlo
  por este documento.
