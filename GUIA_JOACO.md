# MagSwarm-RL — integración y defensa (rol C)

## Instalación y ejecución

Este paquete contiene sólo archivos nuevos para integrar sobre el repo, no el repo completo. Base: ZIP `magswarm-rl-main` del 21/11. Copiar conservando rutas a la raíz de la rama `algo-joaco` (revisar cambios recientes en main y evitar sobreescribir archivos nuevos de compañeros). No se tocó `env.py`, `tasks.py`, `baselines.py`, `physics.py` ni el entrenamiento de otros integrantes. Usar el entorno virtual de este proyecto; no reutilizar sin verificar el del TP2. Los comandos son desde la raíz `magswarm-rl` en PowerShell; no requieren WiFi Mecatronica (internet sólo para instalar dependencias).

```powershell
python --version
python -m pip show magswarm stable-baselines3 gymnasium mujoco
```

Si faltan dependencias, con Python compatible con las librerías (3.11 o 3.12 recomendado):

```powershell
python -m pip install -e ".[dev,rl]"
python -m pytest -q tests/test_evaluation_joaco.py tests/test_tasks_joaco.py
python -m pytest -q tests/test_env.py tests/test_baselines.py
```

Revisar los tests antes de entrenar. Se usa `check_env` también al inicio de cada SAC. Si falla una prueba compartida, avisar al responsable de física/entorno antes de modificarla. Hacer commit del código y configuraciones desde Source Control de VS Code, previo a las corridas, para tener trazabilidad. Si el simulador cambió desde el 21/11, repetir tests y acordar commit común de comparación.

Primera tanda del controlador (20 episodios, más 20 aleatorios y dos trazas):

```powershell
python scripts/evaluate_joaco.py baseline --case reach --batches 0
```

Smoke test de SAC (5k, verifica pipeline, todavía no aprende: learning_starts=10k):

```powershell
python scripts/sac_joaco.py configs/sac_reach.yaml --seed 0 --steps 5000
```

Smoke test de aprendizaje más útil: `--steps 50000`. Los smoke tests quedan en `runs/`, no en las curvas oficiales. Para evaluar HER después del warmup, también 50k con `configs/sac_her_reach.yaml`. Ejecutar primero seed 0 oficial y revisar curva. Después, con la misma configuración y el mismo número de entornos para ambas variantes:

```powershell
python scripts/sac_joaco.py configs/sac_reach.yaml --seed 0
python scripts/sac_joaco.py configs/sac_her_reach.yaml --seed 0
```

Si ambas pipelines funcionan, repetir para semillas 1–4. Se puede elegir `--n-envs 5` para paralelizar en CPU si la RAM y la velocidad lo justifican; fijarlo antes de las corridas comparativas (no mezclar variantes de vectorización). `--device cuda` es opcional si PyTorch tiene CUDA; el simulador sigue en CPU. Buffer de 1M según referencia; las observaciones dict hacen que pueda reservar varios GB de memoria. Si hay falta de RAM acordar 100k de buffer (suficiente para 100k pasos en una corrida sin rollover) para ambas variantes y registrar el cambio. No acortar el presupuesto oficial silenciosamente.

Cada corrida oficial guarda `stages/05_entrenamiento/output/curvas/sac_s0.csv` o `sac_her_s0.csv` y `runs/<nombre>/config.yaml`, `metadata.json`, `eval_episodes.csv`, `timing.csv`, `last_model.zip`, `best_model.zip` (por éxito, desempate primer modelo), `post_train_model.zip`. Los callbacks de SB3 se ejecutan antes de la actualización de gradiente del paso, de modo que `last_model` coincide con la última evaluación; `post_train_model` incluye la última actualización. Un run existente no se mezcla ni sobrescribe; archivar antes de repetir. `runs/` es gitignored: compartir checkpoints por el mecanismo acordado con el equipo; no forzar commit de binarios. Los 100k pasos y evaluaciones físicas pueden demorar considerablemente: medir tiempo de smoke antes de lanzar todas las seeds.

Para completar los baselines (correr sólo las tandas restantes de Reach si ya se ejecutó 0):

```powershell
python scripts/evaluate_joaco.py baseline --case reach --batches 1 2 3 4
python scripts/evaluate_joaco.py baseline --case gather3
python scripts/evaluate_joaco.py baseline --case gather5
```

Evaluación final sobre 100 escenarios independientes y comparación (ejemplo, repetir por seed):

```powershell
python scripts/evaluate_joaco.py final --task reach --label baseline_reach_final
python scripts/evaluate_joaco.py final --task reach --model runs/sac_s0/last_model.zip --config runs/sac_s0/config.yaml --label sac_s0_final
python scripts/evaluate_joaco.py final --task reach --model runs/sac_her_s0/last_model.zip --config runs/sac_her_s0/config.yaml --label sac_her_s0_final
python scripts/compare_joaco.py --baseline baseline_reach_final --models sac_s0_final sac_her_s0_final --output stages/06_evaluacion/output/comparacion_reach.csv
```

Para Gather, usar `--task gather --n 3` o `--n 5` y checkpoint/config reales del equipo (por defecto `--algo sac`; PPO de SB3 `--algo ppo`). Para un checkpoint con configuración física especial, evaluar también baseline con el mismo YAML (`--config ...` sin `--model`). El script exige configuración compatible al comparar. Si la política es PPO propio, integrar su inferencia determinista como `policy(env, obs)` en `magswarm.evaluation.evaluate` en vez de intentar cargarla como SB3. Evaluar el mismo commit y documentar cualquier OOD. Los nombres `--label` deben ser únicos.

## Defensa oral — ideas que tenés que poder explicar

- **MDP / POMDP** (clases 3 y 24): estado físico completo incluye posiciones, velocidades, orientaciones y actuador. La observación swarm agrega por celdas y no conserva todos los grados de libertad; por eso no podemos garantizar que sea Markoviana. La tarea está condicionada a la meta (clase 25). No es MARL: hay un solo controlador de campo para todos los robots (clase 26), no una política por robot.
- **Por qué SAC** (clase 11): las 4 acciones son continuas y un DQN estándar (tutorial 6) devuelve valores para acciones discretas. SAC es model-free, actor-crítico, off-policy y estocástico durante entrenamiento. El actor propone acciones; dos críticos Q estiman el retorno; el mínimo reduce sobreestimación. El objetivo incluye entropía con peso α (clase 22). La temperatura automática ajusta exploración; para evaluar se elimina el muestreo, no se desactiva la física.
- **Bellman y SAC moderno:** y = r + γ(1−d)[minᵢ Q_target,i(s',a') − α log π(a'|s')], a' ~ π; d marca una terminación real, no una truncación por tiempo. Los críticos minimizan error cuadrático del target; el actor minimiza E[α log π(a|s) − minᵢQᵢ(s,a)]. Las redes target usan actualización Polyak: θ_target ← (1−τ)θ_target + τθ. SB3 usa la variante sin red V separada. γ=0,98, τ=0,005, lr=3e−4, batch=256, learning_starts=10k, arquitectura 256×256; son puntos de partida, no valores óptimos demostrados.
- **HER:** guarda transición (s,a,r,s',g), elige un objetivo que sí se alcanzó más adelante en el mismo episodio (`future`, 4 objetivos virtuales por transición real como proporción de muestreo), cambia g y recalcula r. No inventa transiciones físicas ni agrega pasos de entorno. Requiere reward goal-conditioned y que la dinámica no dependa de la meta. Es reutilización off-policy (no offline RL: seguimos interactuando). En esta API los dones originales no se recalculan al relabel: limitación a discutir, no prometer solución universal. HER de Juntar no se ejecuta hasta que Nallib y el equipo validen la versión acordada.
- **PPO / REINFORCE** (clases 4, 5–6, 10): REINFORCE estima policy gradient a partir del retorno muestreado, alta varianza; baseline de valor reduce varianza; PPO usa ventaja y ratio de probabilidades con clipping para limitar cambios. PPO usa rollouts de la política reciente (on-policy), SAC reutiliza experiencias antiguas. No asegurar superioridad de ninguno antes de medir. No confundir baseline de policy gradient con controlador manual de comparación.
- **Control óptimo** (clases 17–20): el controlador manual aprovecha información del simulador y realimenta posiciones; no aprende ni optimiza horizonte. MPC/CEM optimizaría acciones futuras con un modelo, ejecutaría la primera y replanearía. El simulador usa un modelo físico, pero SAC no aprende ese modelo explícitamente ni lo usa para planear. Hay incertidumbre por parámetros y diferencias simulador-real; domain randomization y test OOD (clase 25) permiten estudiar robustez, sin afirmar transferencia real si no se hizo.
- **Recompensas** (clases 12–13, 23): distinguir reward denso/rala, success independiente y reward hacking. IRL inferiría recompensa desde expertos; BC imitaría sus acciones; ninguna está implementada aquí. Un shaping por potencial requiere diferencias de potencial, no simplemente penalizar la distancia. Explicar discrepancia de Gather con caso geométrico del test.
- **Estadística:** 5 seeds entrenan 5 políticas independientes, 20 escenarios fijos permiten comparar curvas. Las 100 seeds de test no eligen checkpoints; medir IQM e IC con rliable, distinguir variabilidad de entrenamiento de variabilidad de escenarios. Comparar el mismo presupuesto de transiciones y reportar tiempo real aparte. No comparar magnitudes de retornos densos y ralos.

## Caso de diagnóstico para el informe (propuesta, no corrida ejecutada)

Síntoma verificable en código: el proxy `is_success` de Juntar acepta una configuración con 80% dentro. Hipótesis para un futuro episodio con éxito alto: H1 realmente junta todos los robots; H2 explota el centroide/RMS y deja outliers. Experimento discriminante: registrar simultáneamente éxito oficial, `fraction_inside`, `todos_dentro_final` sobre idénticas semillas y reproducir episodios discrepantes en video. Evidencia disponible: contraejemplo geométrico, no frecuencia medida. Solución candidata si H2 se observa: acordar un criterio que represente todos dentro (por ejemplo, distancia máxima al centro objetivo con representación compatible con HER), validar API y reentrenar todos los métodos bajo mismo entorno. Lección: testear métricas y recompensas antes de entrenar. El caso final de la consigna debe agregar las corridas y commits reales (no presentar esta propuesta como trabajo ejecutado).

## Validaciones realizadas en la asistencia

Python compiló los nuevos scripts. 3 tests de protocolo pasaron usando un entorno simulado mínimo; 2 tests de recompensa/éxito pasaron usando el código real de `tasks.py` con sustituto mínimo de `PhysicsParams` (no MuJoCo). No se pudo instalar Gymnasium/SB3/MuJoCo/pygame en el entorno de ejecución de asistencia, por lo tanto no se verificaron imports completos, compatibilidad de SB3 en ejecución, física ni entrenamiento. No hay curvas ni pesos nuevos. Estas limitaciones no sustituyen las pruebas locales de arriba.
