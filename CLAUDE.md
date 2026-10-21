# MagSwarm-RL — Proyecto Final I404 Aprendizaje por Refuerzo (UdeSA, Primavera 2026)

Layer 0 (ICM). Leé esto primero, siempre. Después andá a `CONTEXT.md` para saber a qué etapa ir.

## Qué es este workspace

Workspace ICM (Interpretable Context Methodology) para el proyecto final de un grupo de 3 personas.
El proyecto: un simulador 2D de una mesa con **dos fuentes magnéticas móviles** debajo, que mueven
**partículas ferromagnéticas** encima, y un agente de RL que aprende a controlar esas fuentes para que
las partículas hagan lo que le pidamos (llevar, juntar, separar, formar figuras, transportar carga).

La definición del proyecto está en `stages/01_propuesta/output/propuesta.md`. Es la fuente de verdad
sobre alcance y decisiones; si algo de abajo la contradice, gana la propuesta.

## Mapa

```
tp_final/
├── CLAUDE.md                  L0  identidad (este archivo)
├── CONTEXT.md                 L1  ruteo: qué etapa resuelve qué pedido
├── setup/questionnaire.md     preguntas que el equipo responde una vez
├── _config/                   L3  decisiones del equipo (roles, convenciones, reglas de cátedra)
├── shared/                    L3  conocimiento común (programa, bibliografía) + log de uso de IA
├── stages/
│   ├── 01_propuesta/          idea → propuesta cerrada
│   ├── 02_modelo_fisico/      propuesta → especificación física + tests analíticos
│   ├── 03_entorno/            especificación → entorno Gymnasium en src/
│   ├── 04_tareas_recompensas/ entorno → tareas, recompensas, baselines scripteados
│   ├── 05_entrenamiento/      tareas → corridas de RL y log de experimentos
│   ├── 06_evaluacion/         corridas → evaluación, ablaciones, figuras
│   └── 07_informe_defensa/    todo → informe, slides, demo y guion del oral
└── src/                       código del proyecto (lo crea la etapa 03)
```

Cada etapa tiene `CONTEXT.md` (L2, contrato: Inputs / Process / Outputs / Verify),
`references/` (L3, reglas estables) y `output/` (L4, lo producido en esta corrida).

## Reglas

1. **Una etapa, un trabajo.** Leé sólo lo que el Inputs de la etapa pide. No cargues otras etapas.
2. **El output anterior manda.** Si un humano editó un `output/`, usá la versión editada tal cual.
3. **No edites outputs de etapas anteriores** salvo pedido explícito. Si encontrás un problema aguas
   arriba, anotalo en la sección "Problemas aguas arriba" de tu output.
4. **Idioma:** documentos en español rioplatense; código, identificadores y docstrings en inglés.
5. **Honestidad académica (obligatorio, ver `_config/reglas_catedra.md`):** cada vez que la IA produce
   o modifica algo, agregá una entrada a `shared/declaracion_ia.md`. Toda fuente externa de código se
   cita en el mismo archivo.
6. **Editá la fuente, no sólo el producto.** Si el equipo corrige lo mismo dos veces en un output,
   proponé el cambio en el `CONTEXT.md` o `references/` correspondiente.
