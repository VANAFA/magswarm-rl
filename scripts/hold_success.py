"""Does the SAC + HER swarm stay gathered? Not part of the team protocol: a check of the official Gather policies.

The protocol ends an episode at the first success (``terminate_on_success=True``), so the curves say nothing about
what happens next. Here each official policy (``runs/sac_her_gather_n<N>_s<seed>/last_model``, the checkpoint
measured at 100k steps) plays the 20 evaluation episodes (seeds 10,000-10,019) for the full 300 steps (15 s) without
stopping at success, and we record whether the success criterion still holds 1, 3 and 5 s after it is first met,
and at the end. Run from the repository root:

    python scripts/hold_success.py            # N = 3 and 5, seeds 0-4, one process per policy
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "stages/05_entrenamiento/output/experimentos_extra"
LAGS = {"1s": 20, "3s": 60, "5s": 100}  # control steps of 50 ms


def run_policy(job):
    import torch
    from stable_baselines3 import SAC

    from magswarm.env import make_env
    from magswarm.evaluation import EVAL_SEEDS

    torch.set_num_threads(1)
    n, seed = job
    env = make_env("gather", n_particles=n, task_kwargs={"sparse": True}, terminate_on_success=False)
    model = SAC.load(ROOT / f"runs/sac_her_gather_n{n}_s{seed}/last_model", env=env, device="cpu")
    rows = []
    for ep_seed in EVAL_SEEDS:
        obs, info = env.reset(seed=int(ep_seed))
        success, inside, centroid = [], [], []
        truncated = False
        while not truncated:
            obs, _, _, truncated, info = env.step(model.predict(obs, deterministic=True)[0])
            success.append(bool(info["is_success"]))
            inside.append(info["fraction_inside"])
            centroid.append(info["centroid_distance"])
        success = np.array(success)
        first = int(np.argmax(success)) if success.any() else None
        row = {"n": n, "semilla": seed, "episodio": int(ep_seed),
               "paso_primer_exito": None if first is None else first + 1}
        for name, lag in LAGS.items():
            row[f"exito_{name}_despues"] = None if first is None else int(success[min(first + lag, len(success) - 1)])
        after = success[first:] if first is not None else np.array([], dtype=bool)
        row.update({"fraccion_tiempo_en_exito_despues": float(after.mean()) if first is not None else None,
                    "exito_final": int(success[-1]), "fraccion_adentro_final": float(inside[-1]),
                    "distancia_centroide_final": float(centroid[-1])})
        rows.append(row)
    env.close()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, nargs="+", default=[3, 5])
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    from magswarm.evaluation import write_csv

    jobs = [(n, s) for n in args.n for s in args.seeds]
    with Pool(min(args.workers, len(jobs))) as pool:
        rows = [r for part in pool.map(run_policy, jobs) for r in part]
    write_csv(OUT / "sostener_exito_episodios.csv", rows)
    summary = []
    for n in args.n:
        for s in args.seeds:
            ep = [r for r in rows if r["n"] == n and r["semilla"] == s]
            reached = [r for r in ep if r["paso_primer_exito"] is not None]
            line = {"n": n, "semilla": s, "exito_alcanzado": 100.0 * len(reached) / len(ep)}
            for name in LAGS:
                line[f"exito_{name}_despues"] = 100.0 * np.mean([r[f"exito_{name}_despues"] for r in reached]) if reached else 0.0
            line["tiempo_en_exito_despues"] = 100.0 * np.mean([r["fraccion_tiempo_en_exito_despues"] for r in reached]) if reached else 0.0
            line["exito_final"] = 100.0 * np.mean([r["exito_final"] for r in ep])
            line["todos_adentro_final"] = 100.0 * np.mean([r["fraccion_adentro_final"] == 1.0 for r in ep])
            summary.append(line)
            print(" | ".join(f"{k} {v:.0f}" if isinstance(v, float) else f"{k} {v}" for k, v in line.items()), flush=True)
    write_csv(OUT / "sostener_exito.csv", summary)


if __name__ == "__main__":
    main()
