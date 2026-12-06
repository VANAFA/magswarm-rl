"""Compara algoritmos con rliable (Agarwal et al. 2021, https://github.com/google-research/rliable).

Para cada algoritmo toma el % de éxito al final del entrenamiento (la última fila de cada CSV) y calcula:
    - IQM y media, con IC 95 % por bootstrap estratificado;
    - probabilidad de mejora contra el controlador a mano: P(una corrida del algoritmo > una del controlador);
    - perfiles de desempeño: qué fracción de corridas supera cada nivel de éxito tau.

Uso (desde TP_FInal):
    ../.venv-linux/bin/python scripts/comparar.py
    ../.venv-linux/bin/python scripts/comparar.py --algoritmos ppo_propio sac sac_her baseline
    ../.venv-linux/bin/python scripts/comparar.py --curvas stages/05_entrenamiento/output/curvas/n3   # Juntar, 3 robots

Entrada: stages/05_entrenamiento/output/curvas/<algoritmo>_s<k>.csv, un archivo por corrida. En el controlador a mano
(baseline) cada "corrida" es una tanda distinta de 20 episodios, porque no entrena.
Salida (por defecto en stages/06_evaluacion/output/):
    comparacion.csv            IQM, media y P(mejora contra el controlador), con sus IC
    comparacion_iqm.png        IQM y media con IC
    comparacion_perfiles.png   perfiles de desempeño
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import Patch
from rliable import library as rly, metrics, plot_utils

RAIZ = Path(__file__).resolve().parent.parent
CONTROLADOR = "baseline"
NOMBRES = {"ppo_propio": "PPO propio", "ppo_sb3": "PPO de SB3", "sac": "SAC", "sac_her": "SAC + HER",
           "sac_sparse": "SAC rala sin HER", CONTROLADOR: "Controlador a mano"}


def cargar(carpeta, elegidos):
    """{algoritmo: array (corridas, 1)} con el éxito final en [0, 1]. rliable pide (corridas, tareas): hay una tarea."""
    finales = defaultdict(list)
    for archivo in sorted(carpeta.glob("*_s*.csv")):
        m = re.fullmatch(r"(.+?)(?:_gather)?_s(\d+)\.csv", archivo.name)  # en Juntar el nombre lleva _gather
        if m and (not elegidos or m[1] in elegidos):
            with archivo.open() as f:
                finales[m[1]].append(float(list(csv.DictReader(f))[-1]["exito"]) / 100)
    faltan = set(elegidos or []) - set(finales)
    if faltan:
        raise SystemExit(f"no hay CSV de: {', '.join(sorted(faltan))}")
    orden = elegidos or sorted(finales)
    return {alg: np.array(finales[alg])[:, None] for alg in orden}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algoritmos", nargs="+", help="cuáles comparar y en qué orden (por defecto, todos los CSV)")
    p.add_argument("--curvas", type=Path, default=RAIZ / "stages/05_entrenamiento/output/curvas")
    p.add_argument("--salida", type=Path, default=RAIZ / "stages/06_evaluacion/output", help="carpeta de salida")
    p.add_argument("--reps", type=int, default=10_000, help="remuestreos del bootstrap (50.000 tarda ~5 min)")
    p.add_argument("--nombre-ppo-sb3", default="PPO de SB3",
                   help="Nombre visible de la configuración PPO de SB3")
    a = p.parse_args()
    NOMBRES["ppo_sb3"] = a.nombre_ppo_sb3

    datos = cargar(a.curvas, a.algoritmos)
    algs = list(datos)
    nombres = [NOMBRES.get(alg, alg) for alg in algs]
    a.salida.mkdir(parents=True, exist_ok=True)

    # IQM = media del 50 % central de las corridas: menos sensible que la media a una semilla que colapsa.
    iqm_y_media = lambda x: np.array([metrics.aggregate_iqm(x), metrics.aggregate_mean(x)])
    punto, ic = rly.get_interval_estimates(datos, iqm_y_media, reps=a.reps)

    # Probabilidad de mejora: con qué probabilidad una corrida del algoritmo saca más éxito que una del controlador
    # (los empates cuentan 1/2). 0,5 = empatan; el IC dice si la diferencia es clara.
    mejora = {}
    if CONTROLADOR in datos:
        pares = {alg: (datos[alg], datos[CONTROLADOR]) for alg in algs if alg != CONTROLADOR}
        p_mej, ic_mej = rly.get_interval_estimates(pares, metrics.probability_of_improvement, reps=a.reps)
        mejora = {alg: (float(np.ravel(p_mej[alg])[0]), *np.ravel(ic_mej[alg])) for alg in pares}

    filas = []
    for alg in algs:
        (iqm, media), (bajo, alto) = punto[alg], ic[alg]
        fila = {"algoritmo": alg, "corridas": len(datos[alg]),
                "iqm": 100 * iqm, "iqm_ic_bajo": 100 * bajo[0], "iqm_ic_alto": 100 * alto[0],
                "media": 100 * media, "media_ic_bajo": 100 * bajo[1], "media_ic_alto": 100 * alto[1]}
        if alg in mejora:
            fila.update(zip(["p_mejora_vs_controlador", "p_ic_bajo", "p_ic_alto"], mejora[alg]))
        filas.append(fila)
    campos = list(dict.fromkeys(k for fila in filas for k in fila))
    with open(a.salida / "comparacion.csv", "w", newline="") as f:
        escritor = csv.DictWriter(f, campos)
        escritor.writeheader()
        escritor.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in fila.items()} for fila in filas)

    print(f"{'algoritmo':20s} corr   IQM [IC 95 %]        media [IC 95 %]      P(> controlador) [IC 95 %]")
    for fila, nombre in zip(filas, nombres):
        linea = (f"{nombre:20s} {fila['corridas']:4d}  {fila['iqm']:5.1f} [{fila['iqm_ic_bajo']:5.1f}, {fila['iqm_ic_alto']:5.1f}]"
                 f"   {fila['media']:5.1f} [{fila['media_ic_bajo']:5.1f}, {fila['media_ic_alto']:5.1f}]")
        if "p_mejora_vs_controlador" in fila:
            linea += f"   {fila['p_mejora_vs_controlador']:.2f} [{fila['p_ic_bajo']:.2f}, {fila['p_ic_alto']:.2f}]"
        print(linea)

    paleta = sns.color_palette("colorblind")
    paleta = [paleta[i] for i in (0, 1, 2, 4, 7, 5, 9, 8, 3, 6)]  # sin los dos naranjas juntos
    colores = dict(zip(nombres, paleta))
    renombrar = lambda d: {NOMBRES.get(k, k): v for k, v in d.items()}

    # Estimaciones puntuales e intervalos de confianza de rliable.
    # El marcador permite visualizar también los IC de amplitud cero.
    fig, ejes = plt.subplots(
        1, 2,
        figsize=(8.8, max(2.8, 0.48 * len(algs) + 1.3)),
        sharey=True,
        layout="constrained",
    )

    for j, (ax, titulo) in enumerate(zip(ejes, ["IQM", "Media"])):
        for i, (alg, nombre) in enumerate(zip(algs, nombres)):
            bajo, alto = ic[alg]
            color = colores[nombre]

            ax.hlines(
                i, bajo[j], alto[j],
                color=color, linewidth=6, alpha=0.55,
            )
            ax.plot(
                punto[alg][j], i,
                marker="o", markersize=6,
                color=color, markeredgecolor="black",
                markeredgewidth=0.6, linestyle="none",
                zorder=3,
            )

        ax.set_title(titulo)
        ax.set_yticks(range(len(nombres)), nombres)
        ax.set_ylim(-0.5, len(nombres) - 0.5)
        ax.set_xlim(-0.04, 1.04)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        sns.despine(ax=ax, left=True)
        ax.tick_params(axis="y", length=0)

    fig.supxlabel("Éxito final")
    fig.savefig(a.salida / "comparacion_iqm.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    taus = np.linspace(0, 1, 101)
    perfiles, perfiles_ic = rly.create_performance_profile(renombrar(datos), taus, reps=a.reps)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    plot_utils.plot_performance_profiles(perfiles, taus, performance_profile_cis=perfiles_ic, colors=colores, ax=ax,
                                         xlabel=r"Éxito final $\tau$", ylabel=r"Fracción de corridas con éxito $> \tau$")
    ax.legend(handles=[Patch(color=colores[n], label=n) for n in nombres], loc="lower left", fontsize=9)
    fig.savefig(a.salida / "comparacion_perfiles.png", dpi=150, bbox_inches="tight")
    print(f"listo: {a.salida / 'comparacion.csv'} y las dos figuras")


if __name__ == "__main__":
    main()
