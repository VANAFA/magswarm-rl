# MagSwarm-RL

Proyecto final de I404 Aprendizaje por Refuerzo (UdeSA, Primavera 2026).

Simulador de la mesa magnética de Yang et al., *Device* 2025 ("Magnetic swarm intelligence of mass-produced,
programmable microrobot assemblies"). Una barra con dos imanes de polaridad opuesta gira bajo la mesa y se
mueve en x/y/z. Arriba, microrobots de 300 × 300 × 600 µm se ensamblan y se mueven con el campo. Todo
respeta las limitaciones de un equipo real. Entrenamos con RL una política que comanda el actuador para que
el enjambre cumpla un objetivo. El alcance experimental final comprende Llevar (una partícula) y Juntar (tres y cinco partículas).

- Propuesta: [`stages/01_propuesta/output/propuesta.md`](stages/01_propuesta/output/propuesta.md)
- Estado de cada etapa: [`CONTEXT.md`](CONTEXT.md)

## Correr

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev,rl]"
.venv/bin/python scripts/demo.py        # ventana jugable; parámetros en configs/sandbox.yaml (R recarga)
SDL_VIDEODRIVER=dummy .venv/bin/python -m pytest -q                                     # tests
```

En Windows (PowerShell), con GPU NVIDIA conviene instalar antes torch con CUDA desde el índice de PyTorch:

```powershell
py -3.12 -m venv .venv; .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
.venv\Scripts\python -m pip install -e ".[dev,rl]"
.venv\Scripts\python scripts\demo.py
$env:SDL_VIDEODRIVER='dummy'; .venv\Scripts\python -m pytest -q
$env:PYTHONUTF8='1'; .venv\Scripts\python scripts\paper_check.py   # compara el simulador con el paper (~5 min)
```

## Resultados de la entrega

- [Resultados experimentales consolidados](stages/06_evaluacion/output/resultados.md).
- [Registro de experimentos](stages/05_entrenamiento/output/registro_experimentos.md).
- [Métodos](stages/07_informe_defensa/output/seccion_06_metodos.md).
- [Comparación de Llevar](stages/06_evaluacion/output/comparacion_llevar/).
- [Comparación de Juntar, N=3](stages/06_evaluacion/output/comparacion_juntar_n3/).
- [Comparación de Juntar, N=5](stages/06_evaluacion/output/comparacion_juntar_n5/).

Los resultados oficiales utilizan la física del 01/12/2026
y cinco semillas de entrenamiento por configuración (0–4).

## Reproducir los experimentos

Ejecutar los siguientes comandos desde la raíz del repositorio,
después de instalar las dependencias con `.[dev,rl]`.

Se recomienda Python 3.12.

**Importante:** realizar nuevos entrenamientos en una copia
separada del repositorio para preservar los resultados oficiales.
Algunos scripts escriben directamente en la carpeta de curvas.

### Llevar: SAC, SAC + HER y ablación sin HER

El repositorio incluye las curvas oficiales de entrenamiento.
El script protege los CSV y las carpetas de ejecución existentes
para evitar sobrescribir o mezclar experimentos.

Para repetir los entrenamientos se recomienda utilizar una copia
independiente del repositorio, con su propio entorno virtual.
Antes de ejecutar los comandos de entrenamiento, archivar las
curvas y las corridas anteriores:

~~~bash
backup="runs/respaldo_sac_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$backup/curvas" "$backup/corridas"

for alg in sac sac_her sac_sparse; do
    for seed in 0 1 2 3 4; do
        nombre="${alg}_s${seed}"
        curva="stages/05_entrenamiento/output/curvas/$nombre.csv"
        corrida="runs/$nombre"

        if [ -f "$curva" ]; then
            mv "$curva" "$backup/curvas/"
        fi

        if [ -d "$corrida" ]; then
            mv "$corrida" "$backup/corridas/"
        fi
    done
done
~~~

Las curvas oficiales quedan preservadas en el respaldo.
No reemplazar ni versionar los resultados oficiales con los
de una nueva ejecución experimental.

~~~bash
for seed in 0 1 2 3 4; do
    for config in sac_reach sac_her_reach sac_sparse_reach; do
        .venv/bin/python scripts/sac_joaco.py "configs/$config.yaml" --seed "$seed"
    done
done
~~~

Los entrenamientos oficiales de SAC en Llevar utilizaron CUDA.
Puede especificarse `--device cpu` si no se dispone de GPU,
o `--device cuda` con una instalación compatible de PyTorch.

### Llevar y Juntar: PPO propio

~~~bash
for seed in 0 1 2 3 4; do
    .venv/bin/python scripts/ppo_propio.py --semilla "$seed"
    .venv/bin/python scripts/ppo_propio.py --semilla "$seed" --tarea gather --n 3
done
~~~

### Validación del PPO propio contra Stable-Baselines3

~~~bash
for seed in 0 1 2 3 4; do
    .venv/bin/python scripts/validar_ppo_propio.py --semilla "$seed"
    .venv/bin/python scripts/validar_ppo_propio.py --semilla "$seed" --tarea gather --n 3
done
~~~

Esta validación utiliza hiperparámetros equivalentes a los
del PPO propio, tanto en Llevar como en Juntar.

### Llevar: PPO de SB3 con configuración alternativa

Esta implementación utiliza 16 entornos y redes de 256 neuronas.
El script rechaza intentos de sobrescribir archivos existentes.

En una copia nueva destinada exclusivamente a reproducir
experimentos, archivar primero las curvas oficiales:

~~~bash
backup=$(mktemp -d)
mv stages/05_entrenamiento/output/curvas/ppo_sb3_s{0..4}.csv "$backup/"
echo "Curvas originales respaldadas en $backup"

for seed in 0 1 2 3 4; do
    .venv/bin/python scripts/ppo_sb3.py --seed "$seed" --device cpu
done
~~~

Para una prueba corta, utilizar una ruta alternativa:

~~~bash
.venv/bin/python scripts/ppo_sb3.py --seed 99 --total-steps 8192 --eval-frequency 4096 --device cpu --output ../ppo_smoke_s99.csv
~~~

### Juntar: SAC + HER

~~~bash
for n in 3 5; do
    for seed in 0 1 2 3 4; do
        .venv/bin/python scripts/sac_her_gather.py configs/sac_her_gather.yaml --n "$n" --seed "$seed"
    done
done
~~~

### Controlador manual

~~~bash
.venv/bin/python scripts/evaluate_joaco.py baseline --case all --batches 0 1 2 3 4
~~~

### Evaluación independiente

Ejemplo para el modelo final de SAC denso en Llevar:

~~~bash
.venv/bin/python scripts/evaluate_joaco.py final --task reach --model runs/sac_s0/last_model.zip --algo sac --config configs/sac_reach.yaml --label reproduccion_sac_s0
~~~

Las evaluaciones independientes emplean 100 escenarios con
semillas distintas de las utilizadas en la evaluación periódica.

### Comparación estadística

Las comparaciones pueden reproducirse directamente a partir
de los CSV incluidos en el repositorio, sin volver a entrenar.

~~~bash
.venv/bin/python scripts/comparar.py --algoritmos baseline ppo_propio ppo_sb3 sac sac_her sac_sparse --curvas stages/05_entrenamiento/output/curvas --salida stages/06_evaluacion/output/comparacion_llevar

.venv/bin/python scripts/comparar.py --algoritmos baseline ppo_propio ppo_sb3 sac_her --curvas stages/05_entrenamiento/output/curvas/n3 --salida stages/06_evaluacion/output/comparacion_juntar_n3

.venv/bin/python scripts/comparar.py --algoritmos baseline sac_her --curvas stages/05_entrenamiento/output/curvas/n5 --salida stages/06_evaluacion/output/comparacion_juntar_n5
~~~

Se generan tablas de IQM, media e intervalos de confianza
del 95 %, además de figuras y perfiles de desempeño.
Los intervalos bootstrap pueden variar ligeramente entre ejecuciones.

### Presupuesto y archivos generados

El presupuesto nominal es de 100.000 pasos por corrida.
SAC completa 100.000 pasos efectivos, PPO propio y su
validación equivalente completan 100.352, y PPO de SB3
alternativo completa 102.400 para terminar su último rollout.

Las curvas y resultados experimentales se incluyen en Git.
Los checkpoints y logs se guardan en `runs/`, directorio
excluido de Git. Para obtener los pesos entrenados es necesario
reproducir las corridas o disponer de sus respaldos.

Los resultados pueden presentar diferencias numéricas entre
versiones de dependencias, sistemas operativos y dispositivos.

### Reproducción de figuras

Todas las figuras del informe y los principales gráficos
complementarios pueden regenerarse utilizando los datos
experimentales incluidos en el repositorio, sin volver a
entrenar los agentes.

~~~bash
# Figuras del informe y comparaciones estadísticas
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/generar_figuras_informe.py

# Figuras complementarias
.venv/bin/python scripts/generar_figuras_complementarias.py
~~~

El primer script reutiliza los generadores del modelo físico
y de comparación estadística, y genera las curvas de
diagnóstico de PPO.

El segundo genera doce figuras adicionales:

- Curvas de aprendizaje de Reach y Gather.
- Comparación de retornos con recompensas equivalentes.
- Ablación de HER.
- Métricas de evaluación independiente.
- Perfiles de desempeño.
- Robustez ante variaciones físicas.
- Mantenimiento del agrupamiento.
- Validación de recompensas.

Los resultados se guardan en:

- `runs/figuras_informe/`
- `runs/figuras_complementarias/`

Ambos scripts generan archivos ZIP con sus respectivas figuras.
Los datos experimentales originales no se modifican.

Las estimaciones puntuales son reproducibles. Los intervalos
de confianza pueden variar ligeramente entre ejecuciones
debido al remuestreo aleatorio del bootstrap.

### Compilación del informe

El informe y su código fuente se encuentran en la raíz:

- [Informe final (PDF)](MagSwarm_RL_Informe_Final.pdf)
- [Código fuente (LaTeX)](MagSwarm_RL_Informe_Final.tex)

Las seis figuras utilizadas se incluyen en `figures/`.

Para compilar localmente en Ubuntu, instalar:

~~~bash
sudo apt install texlive-latex-base texlive-lang-spanish texlive-latex-recommended texlive-latex-extra
~~~

Desde la raíz del repositorio:

~~~bash
mkdir -p runs/latex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=runs/latex MagSwarm_RL_Informe_Final.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=runs/latex MagSwarm_RL_Informe_Final.tex
~~~

El PDF compilado queda en `runs/latex/`. Se requieren dos
pasadas para resolver las referencias cruzadas.

La instalación de LaTeX es opcional y no es necesaria para
ejecutar el simulador, los entrenamientos ni las evaluaciones.

Los generadores de figuras protegen las salidas existentes.
Si se desea repetir la generación, mover previamente las
carpetas de salida anteriores a otra ubicación.

### Tests

~~~bash
SDL_VIDEODRIVER=dummy .venv/bin/python -m pytest -q
~~~

## Organización

El repo sigue la Interpretable Context Methodology (ICM): cada etapa del proyecto es una carpeta numerada
en `stages/` con su contrato (`CONTEXT.md`), material de referencia (`references/`) y lo producido
(`output/`). El código vive en `src/` (lo crea la etapa 03). Consultar [`CONTEXT.md`](CONTEXT.md) para conocer la organización del proyecto.
