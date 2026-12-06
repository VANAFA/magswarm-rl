"""Regenera las seis figuras del informe MagSwarm-RL sin entrenar agentes.

Desde la raíz del repositorio:
    .venv/bin/python scripts/generar_figuras_informe.py

La salida nueva incluye las seis figuras para Overleaf, los resultados
intermedios y un ZIP. No modifica los resultados oficiales.
"""

import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CURVAS = ROOT / "stages/05_entrenamiento/output/curvas"


def cargar_ppo(carpeta, prefijo):
    """Una fila por evaluación; una serie por semilla, sin interpolación."""
    pasos_ref = None
    exitos = []
    for semilla in range(5):
        archivo = carpeta / f"{prefijo}_s{semilla}.csv"
        with archivo.open(encoding="utf-8", newline="") as f:
            filas = list(csv.DictReader(f))
        pasos = np.array([int(r["pasos"]) for r in filas])
        exito = np.array([float(r["exito"]) for r in filas])
        if not len(pasos) or np.any(np.diff(pasos) <= 0):
            raise ValueError(f"Pasos vacíos o no crecientes: {archivo}")
        if not np.all(np.isfinite(exito) & (exito >= 0) & (exito <= 100)):
            raise ValueError(f"Éxito fuera de [0, 100]: {archivo}")
        if pasos_ref is not None and not np.array_equal(pasos_ref, pasos):
            raise ValueError(f"Evaluaciones no alineadas: {archivo}")
        pasos_ref = pasos
        exitos.append(exito)
    return pasos_ref, np.stack(exitos)


def diagnostico_ppo(curvas, destino):
    """Cinco curvas individuales y su media en cada configuración de PPO."""
    casos = [
        ("PPO propio", curvas, "ppo_propio"),
        ("PPO SB3 equivalente", curvas / "validacion", "ppo_sb3"),
    ]
    with plt.rc_context({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.45), sharey=True,
                                 layout="constrained")
        for ax, (titulo, carpeta, prefijo) in zip(axes, casos):
            pasos, exitos = cargar_ppo(carpeta, prefijo)
            for semilla, exito in enumerate(exitos):
                ax.plot(pasos / 1000, exito, alpha=0.55, linewidth=1,
                        label=f"Semilla {semilla}")
            media = exitos.mean(axis=0)
            ax.plot(pasos / 1000, media, color="black", linewidth=2.5,
                    label="Media de 5 semillas")
            ax.set(title=titulo, xlabel="Pasos de entorno (miles)",
                   xlim=(0, max(pasos) / 1000 + 0.5), ylim=(-3, 103))
            ax.set_yticks(np.arange(0, 101, 20))
            ax.grid(alpha=0.22)
            print(f"{titulo}: éxito final por semilla = {exitos[:, -1].tolist()}; "
                  f"media = {media[-1]:.1f}%")
        axes[0].set_ylabel("Éxito (%)")
        axes[1].legend(loc="upper center", ncol=2, frameon=False, fontsize=8)
        fig.savefig(destino, dpi=220, bbox_inches="tight")
        plt.close(fig)


def generar_fisica(salida, env):
    # Reutiliza el generador original, redirigiendo OUT sin editarlo.
    # Ejecutarlo aparte evita que su estilo de matplotlib afecte otros gráficos.
    salida.mkdir()
    codigo = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path('scripts').resolve()))
import physics_figures as p
p.OUT = Path(sys.argv[1])
p.fig_field_map()
p.fig_field_validation()
p.fig_orbit(p.load_check())
p.fig_contact()
p.fig_compliance(p.load_check())
p.fig_environment()
"""
    subprocess.run([sys.executable, "-c", codigo, str(salida)],
                   cwd=ROOT, env=env, check=True)


def generar_comparaciones(salida, env, reps):
    casos = [
        ("reach", CURVAS, ["baseline", "ppo_propio", "ppo_sb3", "sac", "sac_her", "sac_sparse"]),
        ("gather3", CURVAS / "n3", ["baseline", "ppo_propio", "ppo_sb3", "sac_her"]),
        ("gather5", CURVAS / "n5", ["baseline", "sac_her"]),
    ]
    for nombre, curvas, algoritmos in casos:
        carpeta = salida / nombre
        etiqueta_ppo = (
            "PPO SB3 alternativo" if nombre == "reach"
            else "PPO SB3 equivalente"
        )
        subprocess.run([sys.executable, str(ROOT / "scripts/comparar.py"),
                        "--algoritmos", *algoritmos, "--curvas", str(curvas),
                        "--salida", str(carpeta), "--reps", str(reps),
                        "--nombre-ppo-sb3", etiqueta_ppo],
                       cwd=ROOT, env=env, check=True)
        shutil.copyfile(carpeta / "comparacion_iqm.png", salida / f"{nombre}_iqm.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=ROOT / "runs/figuras_informe",
                        help="Directorio nuevo de salida (no se sobrescribe)")
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--solo-ppo", action="store_true",
                        help="Generar solamente la figura de diagnóstico de PPO")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps debe ser positivo")
    salida = args.salida.resolve()
    salida.mkdir(parents=True, exist_ok=False)
    diagnostico_ppo(CURVAS, salida / "ppo_diagnostico.png")
    if args.solo_ppo:
        print(f"Figura: {salida / 'ppo_diagnostico.png'}")
        return

    env = dict(os.environ, SDL_VIDEODRIVER="dummy", MPLBACKEND="Agg",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    generar_fisica(salida / "fisica", env)
    shutil.copyfile(salida / "fisica/fig_entorno.png", salida / "entorno.png")
    shutil.copyfile(salida / "fisica/fig_cumplimiento.png", salida / "validacion.png")
    generar_comparaciones(salida, env, args.reps)
    nombres = ["entorno.png", "validacion.png", "reach_iqm.png", "gather3_iqm.png",
               "gather5_iqm.png", "ppo_diagnostico.png"]
    with ZipFile(salida / "figuras_overleaf.zip", "w", ZIP_DEFLATED) as z:
        for nombre in nombres:
            z.write(salida / nombre, arcname=nombre)
    print(f"Figuras y ZIP: {salida}")
    print("Los IC bootstrap pueden variar respecto de los originales.")


if __name__ == "__main__":
    main()
