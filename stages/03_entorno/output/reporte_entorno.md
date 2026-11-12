# Reporte de la etapa 03 — Entorno

Borrador hecho con asistencia de IA (ver `shared/declaracion_ia.md`), 2026-11-05. Pendiente del review gate.

## Cambio de diseño pedido por el equipo (2026-11-05)

"Los imanes tienen que estar fijos en la mesa, no se tienen que mover; los dos juntos tienen que poder
cambiar el campo magnético para cambiar el movimiento de las partículas. Basate fuertemente en el paper de
los coreanos." Por eso las fuentes móviles de la propuesta se reemplazaron por **dos imanes fijos que
giran**, como el actuador de Yang et al. 2024: imanes permanentes girados por motores, con B_max regulado.
Las partículas pasaron a ser **microrobots imantados** (NdFeB en el paper) por defecto.

## Qué se implementó

Código en `src/magswarm/` (paquete instalable con `pip install -e .`, Python ≥ 3.11).

| Archivo | Contenido |
|---|---|
| `physics.py` | Campo de dipolos con momento arbitrario y jacobiano analítico, imanes fijos que giran, robots imantados (torque, rodadura, arrastre por gradiente), partículas blandas, dipolo-dipolo, contacto, paredes, integrador |
| `tasks.py` | `TaskSpec`, `ReachTask` (N0) y `GatherTask` (N2), con recompensa vectorizada para HER |
| `env.py` | `MagSwarmEnv` (Gymnasium) según `references/api_entorno.md` (actualizado), y `make_env(...)` |
| `render.py` | Render pygame `human` y `rgb_array`, estilos "dark" y "paper" |
| `baselines.py` | Baselines scripteados N0 y N2 con la fórmula de control del eje de giro |
| `scripts/demo.py` | Ventana interactiva: teclado, baseline o acciones aleatorias |

```bash
.venv/bin/python scripts/demo.py
```

Todos los parámetros para probar a mano están en `configs/sandbox.yaml`, comentados: escena, imanes,
robots, interacciones e integración. Se edita el archivo y se aprieta R en la ventana: se recarga sin
cerrarla. N sortea otra posición inicial y O muestra u oculta el objetivo, que por defecto está oculto.
Un test verifica que los valores por defecto del YAML coinciden con `PhysicsParams`.

### Actuación: imanes fijos que giran

Cada imán está en un punto fijo bajo la mesa, a profundidad h. La acción tiene 4 valores por imán, 8 en
total: el vector de giro del eje (ω_x, ω_y, ω_z), escalado a `omega_max`, y la intensidad u ∈ [0, 1].

- El imán está magnetizado en diámetro sobre el eje de un motor con cardán, así que su momento queda
  siempre perpendicular al eje.
- Si el giro es cero, el imán queda quieto en su orientación actual, lo que da un campo estático.
- u representa B_max, que en el paper se regula con la distancia entre imán y muestra.
- u cambia como máximo 0.25 por paso.

### Robots imantados (`particle_kind="permanent"`, por defecto)

- **Momento:** cada robot es un cuerpo rígido con momento fijo `m_perm·s³`. Forma un ángulo
  `magnetization_angle` (0, 45 o 90°, como en el paper) con su eje largo.
- **Giro:** el torque m×B, que incluye el campo de los otros robots, lo hace girar contra el arrastre
  rotacional de Stokes.
- **Rodadura:** girar sobre un eje horizontal lo hace rodar, `v = η·a·(ω × ẑ)`. Es el "walking/pivoting"
  del paper.
- **Spinning:** girar sobre el eje vertical lo hace girar en el lugar.
- **Arrastre:** la fuerza ∇(m·B) lo lleva hacia el campo fuerte. Es el "orbital dragging" del paper.
- **Cambio de modo por frecuencia:** con giro lento gana el arrastre hacia el imán. Con giro rápido gana
  la rodadura. El cruce depende de la distancia al imán, así que la frecuencia selecciona regiones de la
  mesa. Esto es lo que da riqueza al control con sólo dos imanes.
- **Cadenas:** la interacción dipolo-dipolo forma cadenas cabeza-cola.

La opción `particle_kind="soft"` conserva el hierro blando de la propuesta original. Esas partículas no
tienen torque ni rodadura.

### Control con forma cerrada (lo usa el baseline)

Para que un robot ruede hacia d, el campo en su posición tiene que girar alrededor de e = ẑ × d. Un
dipolo da B = T·m con T simétrica, y el campo gira alrededor de T⁻¹·Ω. Entonces el eje del imán tiene que
apuntar según T·e (`baselines.roll_action`). Justo encima del imán, T = diag(−1, −1, 2): el campo gira al
revés que el imán.

### Representación visual

- **Estilo "dark":**
  - La mesa se tiñe según el campo: rojo es campo hacia arriba, azul hacia abajo, blanco en el plano.
  - Encima van líneas de campo en el plano, con flechas.
  - Cada imán se dibuja como un rotor fijo con marcas de anclaje. Su momento aparece como un imán de
    barra (N rojo, S azul) y como un disco para la parte vertical. Su eje de giro va como línea punteada y
    el giro vertical como un arco con flecha.
  - Los robots son cuboides 2:1 vistos desde arriba, que se acortan cuando se paran. Llevan la flecha M,
    como la Fig. 1D del paper, y se unen con líneas cuando forman cadena.
- **Estilo "paper":** fondo claro, robots oscuros y anotaciones en rojo, como los videos del paper. No
  muestra el mapa de campo.

Nota: el fulltext del paper no fue accesible (HTTP 403). Lo visual sale de captions, abstract y prensa, así
que hay que verificarlo con el original.

## Tests

`SDL_VIDEODRIVER=dummy .venv/bin/python -m pytest -q` da **33 tests en verde**.

- `test_physics.py` (18):
  - Campo de un imán vertical contra la forma cerrada, imán horizontal y tensor T.
  - Jacobiano y ∇|B|² contra diferencias finitas, y máximo de fuerza en ρ ≈ 0.342 h.
  - La orientación relativa de los imanes importa.
  - Los imanes giran sobre su eje y nunca se mueven.
  - Una partícula blanda converge sobre el imán. Cabeza-cola atrae y lado a lado repele. Σ fuerzas
    internas = 0. Consistencia entre campo y fuerza dipolar.
  - Convergencia en Δt, nadie sale de la mesa, las partículas grandes son más rápidas.
  - Fuerza = ∇(m·B). El robot se alinea y es arrastrado. El giro horizontal hace rodar en la dirección
    predicha y el vertical no. La frecuencia cambia entre arrastre y rodadura. Cadena cabeza-cola.
- `test_env.py` (13): `check_env` sin warnings para las combinaciones de tarea, modo de observación y
  tipo de partícula, espacios, determinismo, HER, `options`, randomización, terminación, render, y que
  los imanes no se mueven.
- `test_baselines.py` (2).

## Baselines (20 seeds, robots imantados)

| Tarea | Éxito | Largo medio | Nota |
|---|---|---|---|
| N0 reach | 20/20 | 20 pasos | rodar el robot hacia la meta con el imán más cercano |
| N2 gather (N = 10) | 4/20 | ~480 pasos | 46 % adentro en promedio |

N2 es difícil a propósito. Rodar un robot mueve a todos los que sienten el mismo campo. Se probaron tres
heurísticas: centroide (0/20), el más lejano (2/20) y el más cercano de los de afuera (4/20, la que
quedó). Este es el piso que el RL tiene que superar.

## Throughput (un proceso, sin render)

Medido con la máquina cargada (load average ~9 por otras sesiones), así que los números son pesimistas.

| Partículas | N = 1 | N = 10 | N = 40 |
|---|---|---|---|
| permanent, pasos/s | 111 | 78 | 34 |
| soft, pasos/s | 195 | 111 | 55 |

Por capa: paso de física 19 ms, mapa de campo 7 ms y líneas de campo 12 ms con N = 20. Eso da ~22 fps sin
carga, suficiente para la ventana a 20 fps.

**No se alcanza la meta de 2 000 pasos/s con N = 10.** El costo es overhead de NumPy en 25 sub-pasos por
paso. Propuesta, en orden: (1) `numba` en `integrate`; (2) menos sub-pasos con menor rigidez de contacto;
(3) `SubprocVecEnv`.

## Videos para el review gate

- `random_gather.gif` — acciones aleatorias, N = 10.
- `baseline_reach.gif` — baseline N0.
- `baseline_gather_paper.gif` — baseline N2, estilo "paper".

## Desvíos respecto de la especificación

- Acción de 8 valores (era 6). `references/api_entorno.md` se actualizó.
- La observación no incluye la posición de los imanes, porque es constante.
- Simplificaciones de los robots:
  - El contacto es de esferas, así que las formas de cadena HT/SC/FF del paper no se distinguen. El
    ángulo de magnetización sólo cambia el dibujo.
  - La rodadura es cinemática (v = η·a·ω): no hay fricción que frene el giro ni pivoteo sobre aristas.
  - Simulación 2D: no hay trepado de obstáculos ni lanzamiento.
- El giro por sub-paso está limitado a 0.5 rad y el desplazamiento a un radio. Es un artificio numérico.

## Problemas aguas arriba

- **Etapa 01:** la propuesta (secciones 3 y 4) describe fuentes móviles en pórticos y partículas blandas
  como núcleo. El equipo pidió imanes fijos y basarse en el paper. Hay que actualizar la propuesta; no la
  edité porque es output de una etapa anterior.
- **Etapa 02:** `modelo_fisico.md` no existe, y `references/fisica_magnetica.md` describe dipolos
  verticales móviles. La física de imanes que giran y robots imantados está documentada en el docstring
  de `physics.py` y en este reporte. Falta que Persona A la valide y calibre los parámetros (`m_perm`,
  `roll_efficiency`, `omega_max`, radio).
- **Etapa 04:** los radios y tolerancias de N0/N2 se eligieron para que el baseline N0 funcione. El
  criterio de éxito de N2 se tiene que revisar con el nuevo modo de movimiento.
