"""PPO propio para MagSwarm, estilo CleanRL: un solo archivo, sin abstracciones.

Uso (desde TP_FInal):
    ../.venv-linux/bin/python scripts/ppo_propio.py --semilla 0                       # Llevar
    ../.venv-linux/bin/python scripts/ppo_propio.py --semilla 0 --tarea gather --n 3  # Juntar con 3 robots

Salidas:
    stages/05_entrenamiento/output/curvas/ppo_propio_s<semilla>.csv   columnas: pasos, exito, recompensa_media
    (en Juntar: curvas/n<robots>/ppo_propio_gather_s<semilla>.csv)
    runs/ppo_propio_s<semilla>.pt                                     pesos finales (git los ignora)
    (en Juntar: runs/ppo_propio_gather_n<robots>_s<semilla>.pt)

El ciclo de PPO, que se repite hasta gastar el presupuesto de pasos:
    1. Juntar experiencia: correr la política actual n_pasos en cada entorno y guardar todo.
    2. Calcular ventajas con GAE: cuánto mejor salió cada acción de lo que esperaba el crítico.
    3. Actualizar varias épocas sobre esos mismos datos, con el recorte (clip) que evita
       que la política nueva se aleje demasiado de la que juntó los datos.
"""

import argparse
import csv
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from gymnasium.wrappers import FlattenObservation

from magswarm.env import make_env

RAIZ = Path(__file__).resolve().parent.parent
MISMO_PASO = gym.vector.AutoresetMode.SAME_STEP  # al terminar un episodio, el entorno se reinicia en el mismo step
SEMILLA_EVAL = 10_000  # todos los algoritmos del grupo evalúan sobre los mismos 20 episodios


def crear_entorno(tarea, n):
    # La observación es un Dict (achieved_goal, desired_goal, observation): como un struct de C con 3 campos.
    # FlattenObservation lo aplana a un solo vector (445 números en Llevar), que es lo que entra a la red.
    extra = {"n_particles": n} if tarea == "gather" else {}  # en Juntar hay que decir cuántos robots
    return lambda: FlattenObservation(make_env(tarea, **extra))


def capa(entrada, salida, ganancia):
    """Capa lineal con inicialización ortogonal, como en CleanRL: ayuda a que PPO arranque estable."""
    lin = nn.Linear(entrada, salida)
    nn.init.orthogonal_(lin.weight, ganancia)
    nn.init.zeros_(lin.bias)
    return lin


class ActorCritico(nn.Module):
    """Dos redes separadas con la misma entrada.

    - Actor: devuelve la media de cada una de las 4 acciones. La acción se sortea de una gaussiana con esa
      media y un desvío exp(log_std) que también se aprende. A diferencia de CartPole (acciones discretas,
      una probabilidad por acción), acá cada acción es un número continuo.
    - Crítico: devuelve V(s), el retorno que espera obtener desde el estado s.
    """

    def __init__(self, n_obs, n_acc):
        super().__init__()
        self.actor = nn.Sequential(capa(n_obs, 64, 2**0.5), nn.Tanh(), capa(64, 64, 2**0.5), nn.Tanh(),
                                   capa(64, n_acc, 0.01))  # ganancia chica: al principio las medias quedan cerca de 0
        self.critico = nn.Sequential(capa(n_obs, 64, 2**0.5), nn.Tanh(), capa(64, 64, 2**0.5), nn.Tanh(),
                                     capa(64, 1, 1.0))
        self.log_std = nn.Parameter(torch.zeros(n_acc))  # desvío inicial = exp(0) = 1

    def valor(self, obs):
        return self.critico(obs).squeeze(-1)

    def accion_y_valor(self, obs, accion=None):
        """Si accion es None sortea una; si no, evalúa la que le pasan (eso se usa al actualizar)."""
        dist = torch.distributions.Normal(self.actor(obs), self.log_std.exp())
        if accion is None:
            accion = dist.sample()
        # Las 4 acciones se sortean independientes: la log-probabilidad conjunta es la suma de las 4.
        return accion, dist.log_prob(accion).sum(-1), dist.entropy().sum(-1), self.valor(obs)


def evaluar(modelo, normalizar, envs_eval):
    """Un episodio por entorno, usando la media del actor (sin azar). Devuelve (% de éxito, retorno medio)."""
    n = envs_eval.num_envs
    obs, _ = envs_eval.reset(seed=SEMILLA_EVAL)
    activo, exito, retorno = np.ones(n, bool), np.zeros(n, bool), np.zeros(n)
    while activo.any():
        with torch.no_grad():
            accion = modelo.actor(normalizar(obs)).numpy()
        obs, r, term, trunc, _ = envs_eval.step(accion)
        retorno += r * activo
        termino = (term | trunc) & activo
        exito[termino] = term[termino]  # el episodio sólo "termina" (no "trunca") cuando hay éxito
        activo &= ~termino
    return 100.0 * exito.mean(), retorno.mean()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--semilla", type=int, default=0)
    p.add_argument("--tarea", default="reach", choices=["reach", "gather"])
    p.add_argument("--n", type=int, default=3, help="robots en Juntar (el equipo usa 3 o 5); en Llevar no se usa")
    p.add_argument("--pasos", type=int, default=100_000, help="presupuesto total de pasos de entorno")
    p.add_argument("--n-entornos", type=int, default=8, help="entornos en paralelo (procesos)")
    p.add_argument("--n-pasos", type=int, default=128, help="pasos por entorno en cada recolección")
    p.add_argument("--epocas", type=int, default=10, help="pasadas sobre cada lote de experiencia")
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95, help="lambda de GAE")
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--coef-valor", type=float, default=0.5)
    p.add_argument("--coef-entropia", type=float, default=0.0)
    p.add_argument("--escala-recompensa", type=float, default=0.1,
                   help="la recompensa por paso llega a -6; escalarla mantiene chicos los valores del crítico")
    p.add_argument("--eval-cada", type=int, default=5_000)
    p.add_argument("--eval-episodios", type=int, default=20)
    a = p.parse_args()

    torch.manual_seed(a.semilla)
    np.random.seed(a.semilla)
    envs = gym.vector.AsyncVectorEnv([crear_entorno(a.tarea, a.n)] * a.n_entornos, autoreset_mode=MISMO_PASO)
    envs_eval = gym.vector.AsyncVectorEnv([crear_entorno(a.tarea, a.n)] * a.eval_episodios, autoreset_mode=MISMO_PASO)

    # Las posiciones vienen en mm, en [0, 120], y el resto en [-1, 1]: llevamos todo a [-1, 1] con los límites del espacio.
    bajo, alto = envs.single_observation_space.low, envs.single_observation_space.high
    def normalizar(obs):
        return torch.as_tensor(2.0 * (obs - bajo) / (alto - bajo) - 1.0, dtype=torch.float32)

    n_obs, n_acc = envs.single_observation_space.shape[0], envs.single_action_space.shape[0]
    modelo = ActorCritico(n_obs, n_acc)
    opt = torch.optim.Adam(modelo.parameters(), lr=a.lr, eps=1e-5)

    # Lote de experiencia: una fila por paso de recolección, una columna por entorno.
    T, E = a.n_pasos, a.n_entornos
    b_obs, b_acc = torch.zeros(T, E, n_obs), torch.zeros(T, E, n_acc)
    b_logp, b_val, b_rec, b_fin = torch.zeros(T, E), torch.zeros(T, E), torch.zeros(T, E), torch.zeros(T, E)

    curvas = RAIZ / "stages/05_entrenamiento/output/curvas"
    if a.tarea == "gather":  # igual que el resto del equipo: curvas/n<robots>/<algoritmo>_gather_s<semilla>.csv
        salida = curvas / f"n{a.n}" / f"ppo_propio_gather_s{a.semilla}.csv"
    else:
        salida = curvas / f"ppo_propio_s{a.semilla}.csv"
    salida.parent.mkdir(parents=True, exist_ok=True)
    archivo = open(salida, "w", newline="")
    tabla = csv.writer(archivo)
    tabla.writerow(["pasos", "exito", "recompensa_media"])

    def registrar(pasos):
        exito, retorno = evaluar(modelo, normalizar, envs_eval)
        tabla.writerow([pasos, f"{exito:.1f}", f"{retorno:.2f}"])
        archivo.flush()
        print(f"pasos {pasos:>7d} | exito {exito:5.1f} % | retorno medio {retorno:8.1f} | {time.time() - inicio:5.0f} s",
              flush=True)

    inicio = time.time()
    obs, _ = envs.reset(seed=a.semilla)
    obs = normalizar(obs)
    pasos, prox_eval = 0, 0
    while pasos < a.pasos:
        if pasos >= prox_eval:
            registrar(pasos)
            prox_eval += a.eval_cada

        # 1. Juntar experiencia con la política actual.
        for t in range(T):
            with torch.no_grad():
                acc, logp, _, val = modelo.accion_y_valor(obs)
            # El entorno recorta la acción a [-1, 1]; guardamos la sorteada sin recortar, que es la de logp.
            obs_sig, r, term, trunc, info = envs.step(acc.numpy())
            r = r * a.escala_recompensa
            # Cortar el episodio por tiempo NO es llegar a un estado terminal: el futuro sigue existiendo.
            # Por eso, si truncó sin terminar, sumamos gamma * V(estado final) como si el episodio siguiera.
            solo_trunc = trunc & ~term
            if solo_trunc.any():
                finales = normalizar(np.stack(info["final_obs"][solo_trunc]))
                with torch.no_grad():
                    r[solo_trunc] += a.gamma * modelo.valor(finales).numpy()
            b_obs[t], b_acc[t], b_logp[t], b_val[t] = obs, acc, logp, val
            b_rec[t] = torch.as_tensor(r, dtype=torch.float32)
            b_fin[t] = torch.as_tensor(term | trunc, dtype=torch.float32)
            obs = normalizar(obs_sig)
            pasos += E

        # 2. Ventajas con GAE, de atrás hacia adelante (como compute_returns del TP1, pero restando V).
        #    delta_t = r_t + gamma * V(s_t+1) - V(s_t): sorpresa de un paso.
        #    A_t = delta_t + gamma * lam * A_t+1: suma de sorpresas futuras, cada vez con menos peso.
        #    Si el episodio terminó en t, no se mira lo que viene después (sigue = 0).
        with torch.no_grad():
            v_siguiente = modelo.valor(obs)
        ventajas = torch.zeros(T, E)
        acum = torch.zeros(E)
        for t in reversed(range(T)):
            v_prox = v_siguiente if t == T - 1 else b_val[t + 1]
            sigue = 1.0 - b_fin[t]
            delta = b_rec[t] + a.gamma * v_prox * sigue - b_val[t]
            acum = delta + a.gamma * a.lam * sigue * acum
            ventajas[t] = acum
        retornos = ventajas + b_val  # lo que el crítico debería haber predicho

        # 3. Actualizar: varias épocas, en minibatches mezclados.
        o, ac, lp = b_obs.reshape(-1, n_obs), b_acc.reshape(-1, n_acc), b_logp.reshape(-1)
        ve, re = ventajas.reshape(-1), retornos.reshape(-1)
        for _ in range(a.epocas):
            for mb in torch.randperm(T * E).split(a.minibatch):
                _, logp_nueva, entropia, v_nuevo = modelo.accion_y_valor(o[mb], ac[mb])
                # ratio = pi_nueva(a|s) / pi_vieja(a|s): cuánto cambió la probabilidad de esa acción.
                ratio = (logp_nueva - lp[mb]).exp()
                v_mb = (ve[mb] - ve[mb].mean()) / (ve[mb].std() + 1e-8)  # ventajas normalizadas en el minibatch
                # Pérdida recortada: si la acción fue buena (ventaja > 0) se sube su probabilidad, pero el ratio
                # no cuenta más allá de 1 + clip; si fue mala, no más allá de 1 - clip. Por eso es "proximal".
                perdida_pol = torch.max(-v_mb * ratio, -v_mb * ratio.clamp(1 - a.clip, 1 + a.clip)).mean()
                perdida_val = ((v_nuevo - re[mb]) ** 2).mean()
                perdida = perdida_pol + a.coef_valor * perdida_val - a.coef_entropia * entropia.mean()
                opt.zero_grad()
                perdida.backward()
                nn.utils.clip_grad_norm_(modelo.parameters(), 0.5)
                opt.step()

    registrar(pasos)
    archivo.close()
    (RAIZ / "runs").mkdir(exist_ok=True)
    sufijo = f"_gather_n{a.n}" if a.tarea == "gather" else ""  # para que Juntar no pise los pesos de Llevar
    torch.save(modelo.state_dict(), RAIZ / "runs" / f"ppo_propio{sufijo}_s{a.semilla}.pt")
    envs.close()
    envs_eval.close()
    print(f"listo: {salida.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
