# Santi se baja: qué queda hecho, qué falta y qué conviene saber

5/12/2026. Me bajo del TP porque recurso la materia. Dejo todo lo mío subido y este archivo para que no se
pierda nada. Cualquier duda me escriben, sigo estando.

## En una pantalla

- **Lo mío está terminado y en `main`:** PPO propio, su validación contra Stable-Baselines3, el script de rliable
  y el borrador de la sección 6 del informe. El 5/12 mergeé los PR #5 y #6 y la rama de Nallib. Nadie los revisó
  antes: mírenlos igual.
- **Lo que más falta es la etapa 07:** informe armado, slides, demo y banco de preguntas del oral. Hoy solo
  existe mi borrador de la sección 6.
- **Faltan curvas oficiales con la física del 1/12** de SAC, SAC + HER y SAC rala (Joaco) y del PPO de SB3
  (Cipriano). Corrí una versión no oficial de todas para saber qué esperar: está más abajo.
- **Alguien tiene que tomar dos cosas mías:** la coordinación y poder explicar el PPO en el oral.

## Dónde está cada cosa

| Rama | PR | Qué tiene | Estado al 5/12 |
|---|---|---|---|
| `main` | — | Entorno con la física del 1/12, el paso compilado y las tres ramas de abajo | Al día (5/12) |
| `algo-santi` | #5 | PPO propio, validación, sección 6, este archivo | En `main` desde el 5/12 |
| `comparar-rliable` | #6 | `scripts/comparar.py` (IQM, IC, probabilidad de mejora, perfiles) | En `main` desde el 5/12 |
| `algo-cipriano` | #7 | PPO de SB3, solo la semilla 0, física vieja | Le pedí cambios (abajo) |
| `algo-joaco` | no tiene | SAC, SAC + HER, SAC rala, evaluación, videos, robustez | Último commit 25/11, física del 20/11 |
| `algo-nallib` | no tiene | SAC + HER en Juntar con 3 y 5 robots, física del 1/12 | En `main` desde el 5/12 (la mergeé yo, sin PR) |

Los issues #1 a #4 (tareas de cada uno) siguen abiertos. En el #4, que es el mío, lo único sin tildar es
"recorrer el código para poder explicarlo en el oral".

## Resultados a hoy, con la física del 1/12

Éxito final a 100.000 pasos, 5 semillas, IC 95 % por bootstrap de rliable.

**Llevar**

| Algoritmo | Por semilla (%) | Media [IC 95 %] | ¿Oficial? |
|---|---|---|---|
| SAC | 100 / 100 / 100 / 95 / 100 | 99 [97, 100] | No: corrida mía del script de Joaco |
| SAC + HER | 100 / 95 / 95 / 90 / 95 | 95 [92, 98] | No: ídem |
| Controlador a mano | 90 / 95 / 85 / 95 / 95 | 92 [88, 95] | Coincide con lo que midió Nallib |
| SAC rala sin HER | 75 / 70 / 70 / 55 / 65 | 67 [61, 72] | No: ídem |
| PPO de SB3 (config de Cipriano) | 30 / 70 / 75 / 55 / 50 | 56 [42, 69] | No: corrida mía del script del PR #7 |
| PPO propio | 85 / 50 / 15 / 10 / 45 | 41 [19, 64] | Sí |
| PPO de SB3 con la config del propio | 75 / 0 / 15 / 15 / 70 | 35 [9, 62] | Sí (es la validación) |

**Juntar con 3 robots**

| Algoritmo | Por semilla (%) | Media [IC 95 %] | ¿Oficial? |
|---|---|---|---|
| SAC + HER | 100 × 5 | 100 | Sí, de Nallib |
| Controlador a mano | 25 / 15 / 35 / 50 / 25 | 30 [21, 40] | Sí, de Nallib |
| PPO propio | 5 / 0 / 0 / 5 / 20 | 6 [1, 13] | Sí |

Con 5 robots, SAC + HER da 100 % y el controlador 10 % (Nallib). No hay PPO con 5 robots.

Las curvas, tablas y figuras de todo esto están en
[`stages/05_entrenamiento/output/comparacion_no_oficial_0112/`](stages/05_entrenamiento/output/comparacion_no_oficial_0112/),
con un README que dice de dónde salió cada número.

Qué dice esto, en corto: SAC resuelve las dos tareas y PPO no. En Llevar, SAC es el único que le gana claro al
controlador (probabilidad de mejora 0,94). Sacar HER con recompensa rala baja de 95 % a 67 %.

## Qué hice

- **PPO propio** ([`scripts/ppo_propio.py`](scripts/ppo_propio.py)): un archivo, estilo CleanRL, comentado para
  estudiarlo. Corre Llevar y Juntar (`--tarea gather --n 3`). 5 semillas de cada uno con la física del 1/12.
- **Validación** ([`scripts/validar_ppo_propio.py`](scripts/validar_ppo_propio.py)): el PPO de SB3 con exactamente
  la misma configuración. Da 35 % contra 41 %, con el mismo patrón entre semillas. O sea: el techo es de PPO en
  este entorno, no un error del código.
- **Por qué PPO falla**
  ([`colapso_ppo_propio.md`](stages/05_entrenamiento/output/colapso_ppo_propio.md)): la trampa del imán arriba,
  qué se descartó y qué arreglos se probaron.
- **Mirar una política** ([`scripts/mirar_politica.py`](scripts/mirar_politica.py)): juega los 20 episodios de
  evaluación y dice dónde quedó el imán, el motor y la mesa.
- **Comparación con rliable** (`scripts/comparar.py`, PR #6): lo que pidió el profe. El 5/12 le agregué que
  entienda las curvas de Juntar (`*_gather_s<k>.csv`).
- **Sección 6 del informe, Métodos**
  ([`seccion_06_metodos.md`](stages/07_informe_defensa/output/seccion_06_metodos.md)): borrador completo. Al
  final tiene su propia lista de pendientes.
- **Revisión del PR #7** de Cipriano, con 3 problemas concretos (abajo).
- **Comparación no oficial** de los 6 algoritmos en Llevar con la física nueva.
- Todo está anotado en el registro de experimentos y en `shared/declaracion_ia.md`.

## Qué falta

Los dueños son sugerencias: decidan ustedes.

### De cada rama

1. **Revisar lo que mergeé el 5/12** (#5, #6 y `algo-nallib`). Entró sin revisión de nadie. Los tests pasan.
2. **Joaco: traer `main` a `algo-joaco`, volver a correr y abrir el PR.** Sus resultados del 24/11 son con la
   física del 20/11 y ya no se pueden comparar con el resto. Son 15 corridas (SAC, SAC + HER y SAC rala × 5
   semillas). Con GPU y 7 a la vez me tardó cerca de una hora; en CPU son unos 21 minutos cada una.
3. **Cipriano: arreglar el PR #7 y correr las semillas 1 a 4** con la física nueva. Los 3 problemas:
   - una corrida de prueba pisa la curva oficial `ppo_sb3_s{seed}.csv` (`scripts/ppo_sb3.py:183`);
   - los objetivos entran a la red sin normalizar (en mm, de 0 a 120);
   - `pytest` a secas falla al juntar los tests (`tests/test_ppo_sb3.py:10`).
   También falta su fila en la declaración de IA.
4. **Nallib: nada pendiente de merge.** Su rama ya está en `main`. Lo único que cambia en el código compartido
   es la opción `sparse` de Juntar, que por defecto queda apagada.
5. **PPO de SB3 en Juntar.** No lo corrió nadie. Sin eso, en Juntar no se puede separar "PPO no sirve acá" de
   "nuestro PPO no sirve acá". `validar_ppo_propio.py` hoy solo corre Llevar: hay que cambiarle el
   `make_env("reach")` por el de Juntar.
6. **Comparación oficial con rliable** cuando las curvas estén en `main`:
   `python scripts/comparar.py` para Llevar y `--curvas stages/05_entrenamiento/output/curvas/n3` para Juntar.

### Del informe y el oral (etapa 07)

7. **Armar el informe** según `stages/07_informe_defensa/references/estructura_informe.md`. Hoy hay: sección 6
   (mi borrador) y el aporte de Joaco para la sección 7
   (`stages/06_evaluacion/output/evidencias_joaco/joaco_resultados_informe.md` en su rama, con la física vieja).
   El resto no está escrito.
8. **Decir qué no se hizo de la propuesta.** La etapa 07 pide que cada pregunta esté respondida o declarada como
   no alcanzada. No se corrieron TD3, gSDE, imitación (BC), CEM-MPC ni IPPO, no se entrenó con *domain
   randomization*, y N llegó a 3 y 5 robots, no a 40.
9. **Slides** (máximo 15), **demo** con video de respaldo y **banco de preguntas** del oral. Nada empezado.
10. **Declaración de IA** revisada por todos e incorporada al informe.
11. **Referencias:** varias de la sección 6 están armadas de memoria y marcadas `[verificar]`.

### De coordinación

12. **Alguien que coordine.** `_config/equipo.md` todavía dice que coordino yo y me asigna tareas el 10/12
    (corridas finales y sección de algoritmos: las dos están hechas). Hay que actualizarlo.
13. **Fechas.** La entrega figura como "semana del 14/12" pero es un supuesto; la del oral tampoco está
    confirmada con la cátedra.
14. **Uso de IA.** `_config/reglas_catedra.md` dice que hay que confirmar con la cátedra qué uso está permitido en
    el PF. No sé si alguien lo confirmó.

## Lo que conviene saber y no está en otro lado

**Del entorno**

- La física cambió varias veces. Lo único comparable es lo corrido con la del 1/12 (en `main` desde el 3/12).
  Cualquier curva anterior hay que rehacerla.
- El paso compilado del 3/12 da los mismos bits que antes: repetí mis corridas y los CSV salen idénticos byte a
  byte. No hace falta volver a correr lo del 1/12 y 2/12.
- El controlador a mano lee el estado real del simulador. No tiene la misma información que el agente: es un
  piso de referencia, no una comparación pareja.

**De PPO**

- **La trampa.** Cada episodio arranca con el imán arriba (42 mm, campo débil) y las acciones son velocidades.
  Si la política no descubre temprano que hay que bajar el imán, el retorno deja de depender de lo que hace y no
  tiene gradiente para salir. Con la física nueva aparece otra forma de fallar: baja el imán pero lleva la mesa
  contra una pared.
- En Juntar, las 5 semillas dejan el imán a 41–42 mm. Nunca lo baja.
- Cambiar hiperparámetros no lo arregla (probé bajar la tasa de aprendizaje y tandas más grandes): cambia qué
  semilla cae. Esas pruebas son con la física del 20/11.
- El arreglo de fondo sería del entorno: arrancar con el imán a una altura al azar. Afecta a todos los
  algoritmos, así que no lo toqué. Queda como trabajo futuro o como algo para preguntarle al profe.
- Por qué SAC no cae ahí es una hipótesis (reutiliza la experiencia y tiene el término de entropía). Nadie lo
  probó con un experimento: no lo afirmen en el oral como resultado.

**De las comparaciones**

- En Llevar, PPO y SAC usan recompensa densa y SAC + HER usa rala. Por eso todo se compara por % de éxito.
- En Juntar la comparación no es pareja: PPO va con recompensa densa y los hiperparámetros de Llevar sin ajustar.
- Nallib marcó dos reparos de SAC + HER en Juntar (están en su registro): trabaja a 15 Hz con campo intermedio,
  un régimen que el paper no caracteriza, y el protocolo corta en el primer éxito, así que la política no aprendió
  a sostenerlo (los robots quedan adentro del círculo, pero el centroide se corre).
- Con 20 episodios de evaluación, el éxito se mueve de a 5 puntos y una curva puede saltar mucho entre dos
  evaluaciones sin que la política haya cambiado. Joaco lo mostró con SAC + HER (95 % → 70 % en los 20
  episodios, pero 92 % → 96 % en 100 episodios nuevos).
- **Ojo con los intervalos.** En el registro y en la nota del colapso, mi PPO figura con IC de 3 a 79 %. En la
  sección 6 y acá figura de 19 a 64 %. Son los mismos datos con dos métodos (t de Student y bootstrap de
  rliable). Para el informe usen uno solo: el de rliable es el que pidió el profe.

**Prácticas**

- Para correr varias semillas a la vez con SB3 en CPU, poner `OMP_NUM_THREADS=1`. Sin eso los procesos se pelean
  por los hilos y tarda 3 veces más.
- La GPU sirve para SAC (1,5 veces más rápido en una RTX 3070) y no para PPO.
- SAC + HER en Juntar con *buffer* de un millón reserva unos 3,6 GB por corrida. Nallib lo bajó a 100.000, que
  alcanza porque el presupuesto es de 100.000 pasos.
- El script de Joaco se niega a correr si ya existe la carpeta de la corrida o la curva. Hay que borrarlas o
  cambiar el nombre.
- `rliable` necesita `pandas<3`. Está puesto en el `pyproject.toml`.
- Los tests necesitan `magpylib`: instalar con `pip install -e ".[dev,rl]"`.
- Los pesos de mis políticas están en `runs/`, que git ignora: solo existen en mi máquina. Si los necesitan para
  un video, se rehacen en 3,5 minutos por semilla. En la misma máquina sale idéntico; en otra puede variar.

## Para el que tenga que explicar el PPO en el oral

Leer en este orden: la sección 6.3 y 6.4 del borrador, después `scripts/ppo_propio.py` (tiene 231 líneas y está
comentado paso a paso) y por último `colapso_ppo_propio.md`. Preguntas que seguro caen:

- **¿Por qué se llama "proximal"?** Porque la pérdida recorta el cociente entre la política nueva y la vieja a
  [0,8; 1,2]. Alejarse más no da ganancia, y eso permite usar la misma tanda 10 veces.
- **¿Qué es GAE?** Una forma de calcular la ventaja que mezcla sorpresas de 1 paso con las de muchos pasos. λ
  regula cuánto se confía en el crítico (λ = 0) o en lo que pasó de verdad (λ = 1).
- **¿Por qué truncar no es terminar?** Si el episodio se corta por tiempo, el futuro sigue existiendo, así que
  se suma γ·V del estado final. Solo el éxito es terminal.
- **¿Cómo saben que está bien implementado?** Porque SB3 con la misma configuración da lo mismo (35 % contra
  41 %, intervalos casi iguales) y porque es determinista.
- **¿Por qué PPO pierde contra SAC?** Hace 3.920 pasos de gradiente contra 90.000 de SAC con los mismos datos, y
  cae en la trampa del imán arriba.
- **¿Por qué no PPO con HER?** HER cambia el objetivo después de actuar, y eso solo vale en un algoritmo
  off-policy con *replay buffer*.

## Cómo correr lo mío

```bash
pip install -e ".[dev,rl]"
python scripts/ppo_propio.py --semilla 0                        # Llevar, ~3,5 min
python scripts/ppo_propio.py --semilla 0 --tarea gather --n 3   # Juntar con 3 robots, ~9 min
python scripts/validar_ppo_propio.py --semilla 0                # PPO de SB3 con la misma configuración, ~11 min
python scripts/mirar_politica.py runs/ppo_propio_s0.pt          # dónde queda el imán con esa política
```

## Uso de IA

Todo lo mío lo hice con Claude (figura como "Darla" en `shared/declaracion_ia.md`, fila por fila). Este archivo
también.
