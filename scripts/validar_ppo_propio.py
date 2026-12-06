"""Valida el PPO propio: corre el PPO de Stable-Baselines3 calcado a scripts/ppo_propio.py, en Llevar y Juntar.

Mismos hiperparámetros, misma red, misma normalización de la observación, misma escala de la recompensa y
mismo protocolo de evaluación. Si las dos implementaciones dan curvas parecidas, el PPO propio está bien hecho.

Uso (desde TP_FInal):
    ../.venv-linux/bin/python scripts/validar_ppo_propio.py --semilla 0

Salida: stages/05_entrenamiento/output/curvas/validacion/ppo_sb3_s<semilla>.csv (pasos, exito, recompensa_media)
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from gymnasium.wrappers import FlattenObservation, RescaleObservation, TransformReward
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from magswarm.env import make_env

RAIZ = Path(__file__).resolve().parent.parent


def crear_entorno(escala_recompensa=1.0, tarea="reach", n=3):
    # Igual que en ppo_propio.py: observación aplanada y llevada a [-1, 1] con los límites del espacio.
    extra = {"n_particles": n} if tarea == "gather" else {}
    env = RescaleObservation(FlattenObservation(make_env(tarea, **extra)), -1.0, 1.0)
    return TransformReward(env, lambda r: escala_recompensa * r)


def evaluar(modelo, env):
    """Los 20 episodios del equipo (semillas 10.000 a 10.019) con la acción media. Devuelve (% de éxito, retorno medio)."""
    exitos, retornos = [], []
    for i in range(20):
        obs, _ = env.reset(seed=10_000 + i)
        fin, retorno = False, 0.0
        while not fin:
            accion, _ = modelo.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(accion)
            retorno += r
            fin = term or trunc
        exitos.append(term)  # el episodio sólo "termina" (no "trunca") cuando hay éxito
        retornos.append(retorno)
    return 100.0 * np.mean(exitos), np.mean(retornos)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--semilla", type=int, default=0)
    p.add_argument("--tarea", default="reach", choices=["reach", "gather"])
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--pasos", type=int, default=100_000)
    a = p.parse_args()

    envs = make_vec_env(lambda: crear_entorno(0.1, a.tarea, a.n), n_envs=8, seed=a.semilla, vec_env_cls=SubprocVecEnv)
    env_eval = crear_entorno(1.0, a.tarea, a.n)  # el retorno que se anota es el del entorno, sin escalar
    # Lo que no se pasa ya coincide por defecto en SB3: tanh, inicialización ortogonal, desvío inicial 1,
    # Adam con eps 1e-5, ventajas normalizadas por minibatch y bootstrap al truncar por tiempo.
    modelo = PPO("MlpPolicy", envs, n_steps=128, batch_size=256, n_epochs=10, learning_rate=3e-4, gamma=0.99,
                 gae_lambda=0.95, clip_range=0.2, vf_coef=0.5, ent_coef=0.0, max_grad_norm=0.5,
                 policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}}, seed=a.semilla, device="cpu")

    salida = RAIZ / "stages/05_entrenamiento/output/curvas/validacion" / f"ppo_sb3_s{a.semilla}.csv"
    if a.tarea == "gather":
        salida = RAIZ / "stages/05_entrenamiento/output/curvas" / f"n{a.n}" / f"ppo_sb3_gather_s{a.semilla}.csv"
    salida.parent.mkdir(parents=True, exist_ok=True)
    with open(salida, "w", newline="") as archivo:
        tabla = csv.writer(archivo)
        tabla.writerow(["pasos", "exito", "recompensa_media"])

        def registrar():
            exito, retorno = evaluar(modelo, env_eval)
            tabla.writerow([modelo.num_timesteps, f"{exito:.1f}", f"{retorno:.2f}"])
            archivo.flush()
            print(f"pasos {modelo.num_timesteps:>7d} | exito {exito:5.1f} % | retorno medio {retorno:8.1f}", flush=True)

        prox_eval = 0
        while modelo.num_timesteps < a.pasos:
            if modelo.num_timesteps >= prox_eval:  # misma grilla que ppo_propio.py: 0, 5.120, 10.240, ...
                registrar()
                prox_eval += 5_000
            modelo.learn(8 * 128, reset_num_timesteps=False)  # una tanda de experiencia y su actualización
        registrar()
    if a.tarea == "gather":
        (RAIZ / "runs").mkdir(exist_ok=True)
        modelo.save(str(RAIZ / "runs" / f"ppo_sb3_validacion_gather_n{a.n}_s{a.semilla}"))
    envs.close()
    env_eval.close()
    print(f"listo: {salida.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
