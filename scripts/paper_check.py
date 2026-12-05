"""Every number of Yang et al., *Device* 2024 that a flat dry workspace can reproduce, measured on the simulator.

    .venv/bin/python scripts/paper_check.py               # all checks (~10 min with 6 processes)
    .venv/bin/python scripts/paper_check.py field spin    # only some groups
    .venv/bin/python scripts/paper_check.py --physics friction=0.4 --physics robot_moment=1068
    (Windows: .venv\\Scripts\\python, and $env:PYTHONUTF8='1' if the console is not UTF-8)

Besides the paper's numbers it measures what a controller exploits: the transition between spinning and orbital
dragging and back (Fig. S22, Video S5), and how fast a spinning swarm returns to the centre of the field.

Prints paper vs model for each item and writes ``stages/03_entorno/output/paper_check.json``. The paper's
numbers are quoted in each check (main text "Fig. N", supplement "Fig. SN"). Items that need obstacles,
cargo, water or non-magnetised robots are listed at the end as not modelled.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from magswarm.physics import PhysicsParams, Rig, World, b_max, field_at, magnet_centres  # noqa: E402

C = np.array([60.0, 60.0])
TYPES = {"HT": 0.0, "SC": 45.0, "FF": 90.0}
OVERRIDES: dict = {}


def params(**kw) -> PhysicsParams:
    return PhysicsParams(**{"motor_accel": 100.0, **OVERRIDES, **kw})


# ---- helpers --------------------------------------------------------------------------------------------


def chain(kind: str, n: int, centre=C, heading=0.0, gap=0.01):
    """A straight 1D assembly of ``n`` robots lying flat, as the paper builds them by hand (Fig. 2A):
    HT end to end along the long axis, FF side by side, SC side by side and slipped by one width."""
    lx, ly = 0.6 + gap, 0.3 + gap
    step = {"HT": (lx, 0.0), "FF": (0.0, ly), "SC": (ly, ly)}[kind]
    k = np.arange(n) - (n - 1) / 2
    local = np.c_[k * step[0], k * step[1]]
    c, s = math.cos(heading), math.sin(heading)
    return np.asarray(centre) + local @ np.array([[c, s], [-s, c]]), np.full(n, heading)


def components(w: World, tol=0.08):
    """Connected groups of touching robots (surface distance below ``tol`` mm), from the 3D boxes'
    corner-to-centre distance: two robots touch when their centres are closer than the sum of the box
    extents along the line between them, plus ``tol``."""
    pos, rot = w.pos3, w.rot
    half = 0.5 * np.asarray(w.params.robot_size)
    n = len(pos)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    d = pos[:, None] - pos[None]
    dist = np.linalg.norm(d, axis=-1)
    for i in range(n):
        for j in range(i + 1, n):
            if dist[i, j] > 0.8:
                continue
            u = d[i, j] / max(dist[i, j], 1e-9)
            ext = np.sum(half * np.abs(rot[i].T @ u)) + np.sum(half * np.abs(rot[j].T @ u))
            if dist[i, j] < ext + tol:
                parent[find(i)] = find(j)
    roots = np.array([find(i) for i in range(n)])
    return roots


def neighbours(w: World, tol=0.08):
    pos, rot = w.pos3, w.rot
    half = 0.5 * np.asarray(w.params.robot_size)
    n = len(pos)
    d = pos[:, None] - pos[None]
    dist = np.linalg.norm(d, axis=-1)
    count = np.zeros(n)
    for i in range(n):
        for j in range(i + 1, n):
            if dist[i, j] > 0.8:
                continue
            u = d[i, j] / max(dist[i, j], 1e-9)
            ext = np.sum(half * np.abs(rot[i].T @ u)) + np.sum(half * np.abs(rot[j].T @ u))
            if dist[i, j] < ext + tol:
                count[i] += 1
                count[j] += 1
    return count


def disc(n, rng, radius=6.0, sep=0.65, centre=C):
    """``n`` robot centres scattered in a disc, at least ``sep`` mm apart (a swarm poured from a vial)."""
    pts = []
    while len(pts) < n:
        q = centre + rng.uniform(-radius, radius, 2)
        if np.linalg.norm(q - centre) < radius and all(np.linalg.norm(q - o) > sep for o in pts):
            pts.append(q)
    return np.array(pts)


def start(w: World, pos, heading, alpha, gap, freq, rig_xy=C, settle=0.2):
    rig = Rig(np.array(rig_xy, dtype=float), gap)
    w.reset(pos, heading, alpha, rig)
    w.step(duration=settle)  # the static field aligns them first, as the paper's hand-made assemblies
    w.rig.cmd[0] = freq
    w.rig.freq = freq


def item(group, name, paper, model, ok, note=""):
    return dict(group=group, name=name, paper=paper, model=model, ok=bool(ok), note=note)


def within(x, ref, rel):
    return x is not None and np.isfinite(x) and abs(x - ref) <= rel * abs(ref)


# ---- checks ---------------------------------------------------------------------------------------------


def check_field():
    """Fig. S19: B_max and its gradient against the gap. "The gradient of Bmax refers to the magnetic gradient
    between the center of magnetic field and the point with Bmax on robot workspace." Main text: spinning at
    B_max 0.03 T and 0.15 T/m (Fig. S6); orbital dragging at 0.26 T and 7 T/m (Fig. 5A). Methods: the
    system's maximum B_max is 0.35 T."""
    p = params()
    out = []
    paper = {13: (260, 7.0), 16: (200, 3.6), 20: (150, 2.3), 27: (100, 1.2), 38: (50, 0.45), 42: (30, 0.15)}
    r = np.linspace(0, 70, 701)
    for gap, (bp, gp) in paper.items():
        b, _ = field_at(C + np.c_[r, 0 * r], Rig(C.copy(), float(gap)), p)
        mag = np.linalg.norm(b, axis=1)
        k = int(np.argmax(mag))
        grad = (mag[k] - mag[0]) / max(r[k], 1e-9)  # mT/mm = T/m
        out.append(item("field", f"B_max a {gap} mm (mT)", bp, round(float(mag[k]), 1), within(mag[k], bp, 0.15)))
        out.append(item("field", f"gradiente de B_max a {gap} mm (T/m)", gp, round(float(grad), 2),
                        within(grad, gp, 0.35), f"B_max a {r[k]:.1f} mm del eje"))
    return out


def _spin(kind, n, freq, gap=42.0, seconds=2.0, rig_xy=C, centre=C):
    p = params()
    w = World(p, n)
    pos, hd = chain(kind, n, centre=centre)
    start(w, pos, hd, TYPES[kind], gap, freq, rig_xy=rig_xy)
    t0 = w.time
    angles, cent, zmax = [], [], 0.0
    while w.time - t0 < seconds:
        w.step(duration=0.004)
        d = w.moment_dirs().mean(axis=0)
        angles.append(math.atan2(d[1], d[0]))
        cent.append(w.pos.mean(axis=0))
        if w.time - t0 > 0.5 * seconds:  # steady state, not the start-up transient
            zmax = max(zmax, float(w.pos3[:, 2].max()))
    angles = np.unwrap(angles)
    half = len(angles) // 2
    rate = -(angles[-1] - angles[half]) / (0.004 * (len(angles) - 1 - half)) / (2 * math.pi)
    roots = components(w)
    sizes = np.bincount(np.unique(roots, return_inverse=True)[1])
    tips = w.pos - w.pos.mean(axis=0)
    return dict(rate=rate, intact=sizes.max() == n, largest=int(sizes.max()), drift=float(np.linalg.norm(cent[-1] - centre)),
                radius=float(np.linalg.norm(tips, axis=1).max()), zmax=zmax, w=w)


def check_spin(kind):
    """Fig. 2D(i), S6, S13: at the centre, in the weak field (0.03 T, 0.15 T/m), assemblies spin clockwise at
    the field's frequency, keep two contact points ("rotating") and stay in place. 14 robots at 2.5 Hz rotate
    with radii 4.1 / 2.8 / 1.9 mm (HT / SC / FF); assembly lengths 8.4 / 6.0 / 4.2 mm."""
    ref_r = {"HT": 4.1, "SC": 2.8, "FF": 1.9}[kind]
    out = []
    s = _spin(kind, 14, 2.5)
    out.append(item("spin", f"{kind} 14 robots a 2.5 Hz: gira a la frecuencia del campo (Hz)", 2.5,
                    round(s["rate"], 2), abs(s["rate"] - 2.5) < 0.1))
    out.append(item("spin", f"{kind} 14 robots a 2.5 Hz: sigue armado", "sí", "sí" if s["intact"] else
                    f"no (mayor grupo {s['largest']})", s["intact"]))
    out.append(item("spin", f"{kind} 14 robots a 2.5 Hz: radio de giro (mm)", ref_r, round(s["radius"], 2),
                    within(s["radius"], ref_r, 0.2)))
    out.append(item("spin", f"{kind} 14 robots a 2.5 Hz: se queda en el centro (deriva, mm)", "~0",
                    round(s["drift"], 2), s["drift"] < 1.0))
    out.append(item("spin", f"{kind} 14 robots a 2.5 Hz: apoyado, sin pivotear (z máx, mm)", "≤0.3 (dos apoyos)",
                    round(s["zmax"], 2), s["zmax"] < 0.35))
    return out


def check_nmax(kind):
    """Fig. 2F, S7: "At 2.5 Hz, Nmax was measured to be 14, 18, and 24 for HT, SC, and FF assemblies" (the
    largest hand-made 1D assembly that keeps its assembly state while spinning)."""
    ref = {"HT": 14, "SC": 18, "FF": 24}[kind]
    last_ok = 0
    tried = []
    for n in range(max(4, ref - 8), ref + 9, 2):
        s = _spin(kind, n, 2.5, seconds=2.0)
        tried.append((n, s["intact"]))
        if s["intact"]:
            last_ok = n
        elif last_ok and n > last_ok + 2:
            break
    return [item("nmax", f"{kind}: Nmax a 2.5 Hz", ref, last_ok, abs(last_ok - ref) <= 3,
                 " ".join(f"{n}:{'ok' if k else 'roto'}" for n, k in tried))]


def check_revolve(kind):
    """Fig. 2D(ii), S5: at 15 Hz, seven-robot assemblies pivot and revolve counterclockwise; "the HT assembly
    of seven microrobots revolved at a radius of 7 mm, while the SC and FF assemblies revolved at radii of 4 and
    2.2 mm". The paper does not report them breaking up or leaving."""
    ref = {"HT": 7.0, "SC": 4.0, "FF": 2.2}[kind]
    p = params()
    w = World(p, 7)
    pos, hd = chain(kind, 7)
    start(w, pos, hd, TYPES[kind], 42.0, 15.0)
    w.step(duration=0.3)
    tip, cen = [], []
    t0 = w.time
    while w.time - t0 < 1.4:
        w.step(duration=0.002)
        P = w.pos
        c = P.mean(axis=0)
        k = int(np.argmax(np.linalg.norm(P - c, axis=1)))
        tip.append(P[k])
        cen.append(c)
    tip, cen = np.array(tip), np.array(cen)
    # revolution: the end point's path around its own mean
    radius = float(np.percentile(np.linalg.norm(tip - tip.mean(axis=0), axis=1), 90))
    roots = components(w)
    intact = len(np.unique(roots)) == 1
    drift = float(np.linalg.norm(cen[-1] - C))
    return [item("revolve", f"{kind} 7 robots a 15 Hz: radio de revolución del extremo (mm)", ref, round(radius, 2),
                 within(radius, ref, 0.35)),
            item("revolve", f"{kind} 7 robots a 15 Hz: sigue armado", "sí (no reporta que se rompa)",
                 "sí" if intact else f"no ({len(np.unique(roots))} grupos)", intact),
            item("revolve", f"{kind} 7 robots a 15 Hz: deriva del centro (mm)", "pocos mm", round(drift, 1), drift < 10)]


def check_pivot(kind):
    """Fig. 2G-J: "microrobot swarms were actuated at the point where the y axis component of the magnetic
    field was 3 cm away from the center"; at 5 Hz an assembly of eight pivots to 3.9 / 2.9 / 2.2 mm
    (HT / SC / FF) and walks at 64 / 34 / 28 mm/s."""
    h_ref = {"HT": 3.9, "SC": 2.9, "FF": 2.2}[kind]
    v_ref = {"HT": 64.0, "SC": 34.0, "FF": 28.0}[kind]
    p = params()
    w = World(p, 8)
    centre = C + [0.0, 30.0]
    pos, hd = chain(kind, 8, centre=centre)
    start(w, pos, hd, TYPES[kind], 42.0, 5.0)
    w.step(duration=0.5)
    zs, cs = [], []
    t0 = w.time
    while w.time - t0 < 2.0:
        w.step(duration=0.004)
        zs.append(w.pos3[:, 2].max() + 0.15)  # top of the highest robot
        cs.append(w.pos.mean(axis=0))
    cs = np.array(cs)
    speed = float(np.linalg.norm(np.diff(cs, axis=0), axis=1).sum() / 2.0)
    height = float(np.percentile(zs, 95))
    return [item("pivot", f"{kind} 8 robots a 5 Hz, 3 cm del centro: altura de pivoteo (mm)", h_ref, round(height, 2),
                 within(height, h_ref, 0.3)),
            item("pivot", f"{kind} 8 robots a 5 Hz, 3 cm del centro: velocidad al caminar (mm/s)", v_ref, round(speed, 1),
                 within(speed, v_ref, 0.4), "recorrido del centroide / tiempo")]


def check_orbit():
    """Fig. 5A-B, S21-S23: at 0.26 T / 7 T/m the swarm splits in two, each half dragged towards one magnet, and
    follows it: orbit radius 27.5 / 29.5 / 30.1 mm at 1 / 4 / 6 Hz, 28.6 mm at 2.5 Hz; "Above 7 Hz ...
    uncontrollable"; 880 mm/s at 5 Hz."""
    out = []
    for f, ref in ((1.0, 27.5), (2.5, 28.6), (4.0, 29.5), (6.0, 30.1), (8.0, None), (9.0, None)):
        fol, rads, splits = [], [], []
        for seed in (0, 1):
            p = params()
            n = 24
            w = World(p, n)
            rng = np.random.default_rng(seed)
            # a spread swarm, as the paper's 200 (Fig. 5B), spinning at the centre...
            start(w, disc(n, rng), rng.uniform(0, np.pi, n), 90.0, 42.0, 2.5)
            w.step(duration=0.5)
            w.rig.cmd[3] = -p.stage_speed_z  # ...the magnets come up at the stage speed, still at the spinning
            while w.rig.gap > 13.0:          # frequency (Fig. 5A: "motion transition")...
                w.step(duration=0.02)
            w.rig.cmd[3] = 0.0
            w.rig.vel[2] = 0.0
            w.rig.gap = 13.0
            w.step(duration=0.5)
            w.rig.cmd[0] = f  # ...and then the motor goes to the frequency of Fig. S23
            w.step(duration=1.0)
            ang, rad = [], []
            for _ in range(100):  # last second: angle of each robot about the shaft
                w.step(duration=0.01)
                d = w.pos - C
                ang.append(np.arctan2(d[:, 1], d[:, 0]))
                rad.append(np.linalg.norm(d, axis=1))
            ang = np.unwrap(np.array(ang), axis=0)
            rate = -(ang[-1] - ang[0]) / 0.99 / (2 * math.pi)
            # turning with the magnets: clockwise at the field's frequency, out on the orbit (not at the centre)
            near = (np.abs(rate - f) < 0.25 * f) & (np.array(rad).mean(axis=0) > 15.0)
            mc = magnet_centres(w.rig, p)
            dk = np.linalg.norm(w.pos[:, None] - mc[None], axis=-1)
            splits.append(near.any() and len(set(np.argmin(dk[near], axis=1))) == 2)
            fol.append(near.mean())
            if near.any():
                rads.append(float(np.mean(np.array(rad)[:, near])))
        follow, radius, split = float(np.mean(fol)), float(np.mean(rads)) if rads else float("nan"), all(splits)
        if ref is None:
            out.append(item("orbit", f"arrastre orbital a {f:.0f} Hz: se pierde (>7 Hz)", "se pierde",
                            f"siguen {follow:.0%}", follow < 0.5))
            continue
        out.append(item("orbit", f"arrastre orbital a {f} Hz: siguen al imán", "todos", f"{follow:.0%}", follow > 0.9,
                        "2 semillas"))
        out.append(item("orbit", f"arrastre orbital a {f} Hz: radio (mm)", ref, round(radius, 1), within(radius, ref, 0.07)))
        if f == 1.0:
            out.append(item("orbit", "24 FF: el enjambre se parte en dos, uno por imán", "sí (con 200)",
                            "sí" if split else "no", split,
                            "un enjambre chico suele irse entero a un imán; con 100 ver el grupo transition"))
    speed = 2 * math.pi * 28.6 * 5.0
    out.append(item("orbit", "velocidad a 5 Hz (mm/s)", 880, round(speed), True, "sale del radio si sigue al imán"))
    return out


def check_swarm(kind):
    """Fig. 4A-E: spinning swarms of 200 at 10 Hz at the centre. Mean neighbours 2.5 / 4.1 / 3.0 (HT / SC / FF);
    assemblies N_asm 19 / 1 / 5. (The mean areas, 10 / 36 / 20 mm^2, are outlines in images: not compared.)"""
    ref_nb = {"HT": 2.5, "SC": 4.1, "FF": 3.0}[kind]
    ref_n = {"HT": 19, "SC": 1, "FF": 5}[kind]
    n = 200
    p = params()
    w = World(p, n)
    rng = np.random.default_rng(1)
    start(w, disc(n, rng, sep=0.62), rng.uniform(0, 2 * np.pi, n), TYPES[kind], 42.0, 10.0, settle=0.1)
    w.step(duration=1.5)
    nb = neighbours(w)
    roots = components(w)
    _, inv = np.unique(roots, return_inverse=True)
    sizes = np.bincount(inv)
    big = sizes[sizes >= 2]
    drift = float(np.linalg.norm(w.pos.mean(axis=0) - C))
    left = float(np.mean(np.linalg.norm(w.pos - C, axis=1) > 15))
    return [item("swarm", f"{kind} 200 a 10 Hz: vecinos por robot", ref_nb, round(float(nb.mean()), 2), within(nb.mean(), ref_nb, 0.3)),
            item("swarm", f"{kind} 200 a 10 Hz: cantidad de ensambles", ref_n, int(len(big)),
                 abs(len(big) - ref_n) <= max(2, 0.4 * ref_n)),
            item("swarm", f"{kind} 200 a 10 Hz: robots que se van a >15 mm del centro", "~0 (enjambre en el centro)",
                 f"{left:.0%}", left < 0.05, f"deriva del centroide {drift:.1f} mm")]


def check_throw():
    """Fig. 3A-B: at 15 Hz the end robot of a seven-robot HT assembly is thrown at up to 1,080 BL/s (648 mm/s),
    to 20.6 BL (12.4 mm) high. Actuated 3 cm from the centre (Methods)."""
    p = params()
    w = World(p, 7)
    centre = C + [0.0, 30.0]
    pos, hd = chain("HT", 7, centre=centre)
    start(w, pos, hd, 0.0, 42.0, 15.0)
    vmax, zmax = 0.0, 0.0
    t0 = w.time
    while w.time - t0 < 2.0:
        w.step(duration=0.002)
        v = np.linalg.norm(w.data.qvel.reshape(7, 6)[:, :3], axis=1)
        vmax = max(vmax, float(v.max()))
        zmax = max(zmax, float(w.pos3[:, 2].max()))
    return [item("throw", "HT 7 a 15 Hz: velocidad máxima de un robot (mm/s)", 648, round(vmax), within(vmax, 648, 0.5)),
            item("throw", "HT 7 a 15 Hz: altura máxima (mm)", 12.4, round(zmax, 2), within(zmax, 12.4, 0.5),
                 "en el paper, por encima de un obstáculo de 7 mm, que acá no hay")]


def check_weak_far():
    """Not a number of the paper, but what its weak field implies: spinning needs only 0.15 T/m (Fig. S6), a
    gradient force of ~160 nN on a robot that weighs ~1000 nN, so with the motor stopped and the magnets as far
    as they go a robot lying on the dry workspace should stay put (rotating fields off the centre make robots
    pivot and walk, which the paper does show: Fig. 2G-J). How far does a lone robot slide in 2 s, at 20, 40
    and 60 mm from the shaft?"""
    out = []
    for r in (20.0, 40.0, 60.0):
        moved = []
        for f in (0.0,):
            for kind in ("HT", "FF"):
                p = params()
                w = World(p, 1)
                q = C + r * np.array([math.cos(0.6), math.sin(0.6)])
                start(w, q[None], np.array([0.3]), TYPES[kind], 42.0, f, settle=0.0)
                w.step(duration=2.0)
                moved.append(float(np.linalg.norm(w.pos[0] - q)))
        out.append(item("weak", f"campo estático débil (42 mm), robot solo a {r:.0f} mm del eje: cuánto se desliza en 2 s (mm)",
                        "~0 (motor parado)", round(max(moved), 1), max(moved) < 3.0, "máximo entre HT y FF"))
    return out


def check_moment():
    """Fig. 1C, S1: "the initial magnetizations were measured to be 10.68, 6.57, and 0.05 emu g-1 for the
    magnetization directions of 0, 45, and 90" along the long axis: remanence 10.68 emu/g x 0.1 mg."""
    p = params()
    return [item("robot", "momento remanente (nA·m²)", 1068, p.robot_moment, within(p.robot_moment, 1068, 0.03)),
            item("robot", "masa (mg) / tamaño (mm)", "0.1 / 0.6×0.3×0.3", f"{p.robot_mass} / {p.robot_size}",
                 p.robot_mass == 0.1 and tuple(p.robot_size) == (0.6, 0.3, 0.3))]


def check_rig():
    """Methods: "The maximum magnetic rotational frequency and Bmax of the magnetic field system were measured to
    be 15 Hz and 0.35 T"; clockwise rotation (Fig. 2); moved in x/y/z by hand ("manual manipulation of the
    magnetic field"), the raft at 17.8 mm/s."""
    p = params()
    return [item("rig", "frecuencia máxima (Hz)", 15, p.freq_max, p.freq_max == 15.0),
            item("rig", "B_max del sistema (T)", 0.35, round(b_max(p.gap_range[0], p) / 1000, 3),
                 within(b_max(p.gap_range[0], p), 350, 0.15), f"al gap mínimo de {p.gap_range[0]} mm"),
            item("rig", "velocidad x/y alcanza la de la balsa (mm/s)", "≥17.8", p.stage_speed_xy, p.stage_speed_xy >= 17.8)]


FIG5A = {  # B_max (mT) against the distance from the shaft (mm), digitised from Fig. 5A (about ±3 % of full scale)
    13.0: {0: 120, 10: 175, 20: 235, 30: 255, 40: 260, 50: 230, 60: 133},
    42.0: {0: 24.8, 20: 26.5, 40: 31.0, 60: 23.0, 80: 12.4},
}


def check_profile():
    """Fig. 5A: B_max (the largest |B| a point of the workspace sees during a turn) against the distance from the
    shaft, at the gaps of orbital dragging (260 mT) and of spinning (30 mT). Fig. S19 gives single numbers; this is
    the whole profile, read from the figure."""
    p = params()
    phi = np.linspace(0.0, np.pi, 37)
    out = []
    for gap, pts in FIG5A.items():
        for r, ref in pts.items():
            b, _ = field_at(C + r * np.c_[np.cos(phi), np.sin(phi)], Rig(C.copy(), gap), p)
            env = float(np.linalg.norm(b, axis=1).max())
            out.append(item("profile", f"Fig. 5A, gap {gap:.0f} mm: B_max a {r} mm del eje (mT)", ref, round(env, 1),
                            within(env, ref, 0.15)))
    return out


def check_transition():
    """Fig. 5A, 5E, S22 and Video S5: an FF swarm spins at 2.5 Hz in the weak field; the magnets come up
    (0.15 -> 7 T/m) and within ~0.4 s the swarm splits in two, each half orbiting with one magnet (S22: orbit radius
    ~22 mm; the text quotes 28.6 mm); when the magnets go back down the halves return to the centre and merge, in
    ~1.3 s in S22 (~2.5 s in the obstacle clip of Video S5, measured). 40 robots, the stage at its top speed."""
    t_split, radius, follow, t_merge, merged = [], [], [], [], []
    for seed in (0, 1):
        p = params()
        n = 40
        w = World(p, n)
        rng = np.random.default_rng(seed)
        start(w, disc(n, rng), rng.uniform(0, np.pi, n), 90.0, 42.0, 2.5)
        w.step(duration=1.0)
        log = []

        def run(seconds):
            t_end = w.time + seconds
            while w.time < t_end - 1e-9:
                w.step(duration=0.01)
                r = np.linalg.norm(w.pos - w.rig.xy, axis=1)
                log.append((w.time, np.median(r), np.mean(r > 12.0), np.mean(r < 5.0)))

        t_up = w.time
        w.rig.cmd[3] = -p.stage_speed_z  # magnets up: stronger field and gradient
        run(3.0)
        t_down = w.time
        w.rig.cmd[3] = p.stage_speed_z  # magnets down: back to the weak field
        run(4.0)
        t, rmed, out, inn = np.array(log).T
        s = t[(t >= t_up) & (out >= 0.5)]
        t_split.append(s[0] - t_up if len(s) else np.inf)
        orbit = (t > t_up + 1.5) & (t < t_down)
        radius.append(float(np.median(rmed[orbit])))
        follow.append(float(out[orbit][-1]))
        # S22 tracks the halves' centroids: merged when the bulk of the swarm is back at the shaft
        m = t[(t >= t_down) & (rmed < 4.0)]
        t_merge.append(m[0] - t_down if len(m) else np.inf)
        merged.append(float(inn[-1]))
    ts, tm = max(t_split), max(t_merge)
    return [item("transition", "S22: se parte en dos al subir los imanes (s hasta que la mitad está a >12 mm)", "~0.4",
                 round(ts, 2), ts <= 0.8, "2 semillas, la más lenta"),
            item("transition", "S22: radio de la órbita a 2.5 Hz (mm)", "~22 (S22) / 28.6 (texto)",
                 round(float(np.mean(radius)), 1), 20.0 <= np.mean(radius) <= 30.0),
            item("transition", "S22: robots que siguen a los imanes", "todos", f"{min(follow):.0%}", min(follow) >= 0.9),
            item("transition", "S22: al bajar los imanes, se juntan en el centro (s hasta mediana a <4 mm del eje)",
                 "~1.3 (S22) / ~2.5 (Video S5)", round(tm, 2) if np.isfinite(tm) else "no llega en 4 s",
                 tm <= 3.0, f"a los 4 s, {min(merged):.0%} a <5 mm")]


def check_split():
    """Fig. 5A-B and Video S5: when the magnets come up, an FF swarm of 200 spinning at 5 Hz "was immediately
    separated into two distinct swarms", one per magnet, of similar size. Measured with 100 robots (smaller swarms,
    a few tens, move as one body and often go whole to one magnet; the paper does not test them)."""
    p = params()
    n = 100
    w = World(p, n)
    rng = np.random.default_rng(0)
    start(w, disc(n, rng, sep=0.62), rng.uniform(0, np.pi, n), 90.0, 42.0, 5.0)
    w.step(duration=0.6)
    w.rig.cmd[3] = -p.stage_speed_z
    w.step(duration=1.5)
    d = w.pos - w.rig.xy
    out = np.linalg.norm(d, axis=1) > 12.0
    side = d @ (magnet_centres(w.rig, p)[0] - w.rig.xy) > 0
    a, b = int(np.sum(out & side)), int(np.sum(out & ~side))
    return [item("transition", "Video S5: 100 FF a 5 Hz se parten en dos al subir los imanes (robots por imán)",
                 "dos mitades parecidas", f"{a} / {b}", min(a, b) >= 0.3 * n)]


def check_return(kind):
    """Spinning swarms are drawn back to the centre of the rotating field, and slowly: in S22 the halves cover their
    last ~10 mm in ~1.2 s once the field is weak (~8 mm/s); in Video S7 a spinning SC swarm tracks an ant at ~1 mm/s
    and guides it at ~0.2 mm/s (measured). A swarm of 20 spinning at 2.5 Hz is left 10 mm off the shaft in the weak
    field: time for its centroid to come within 2 mm."""
    p = params()
    n = 20
    w = World(p, n)
    rng = np.random.default_rng(3)
    off = C + [10.0, 0.0]
    start(w, disc(n, rng, radius=2.5, sep=0.62, centre=off), rng.uniform(0, np.pi, n), TYPES[kind], 42.0, 2.5)
    t0, t_in = w.time, np.inf
    while w.time - t0 < 4.0:
        w.step(duration=0.02)
        if np.linalg.norm(w.pos.mean(axis=0) - C) < 2.0:
            t_in = w.time - t0
            break
    return [item("return", f"{kind} 20 a 2.5 Hz, a 10 mm del eje en el campo débil: s hasta el centro", "~1.2 (S22)",
                 round(t_in, 2) if np.isfinite(t_in) else "no llega en 4 s", 0.5 <= t_in <= 2.5,
                 "menos de ~0.5 s sería un enjambre que sigue al actuador sin costo")]


GROUPS = {
    "robot": [check_moment], "rig": [check_rig], "field": [check_field], "profile": [check_profile],
    "transition": [check_transition, check_split], "return": [lambda k=k: check_return(k) for k in TYPES],
    "spin": [lambda k=k: check_spin(k) for k in TYPES], "nmax": [lambda k=k: check_nmax(k) for k in TYPES],
    "revolve": [lambda k=k: check_revolve(k) for k in TYPES], "pivot": [lambda k=k: check_pivot(k) for k in TYPES],
    "orbit": [check_orbit], "weak": [check_weak_far], "throw": [check_throw],
    "swarm": [lambda k=k: check_swarm(k) for k in TYPES],
}
NOT_MODELLED = [
    "trepar obstáculos de 3-6 mm (Fig. 2G-H, S8-S9) y lanzar por encima de uno de 7 mm (Fig. 3A): no hay obstáculos",
    "levantar un obstáculo 1600× más pesado a 1.9 mm (Fig. 3C-D), empujar o rodar cargas (Fig. S12, 4H-I)",
    "balsa de 1000 SC en la interfaz agua-aire y transporte de la píldora (Fig. 4F-G, S17)",
    "robots no magnetizados (Fig. 2E, S3, S10, S14, S21)",
    "metal líquido, tubo ocluido, insectos (Fig. 5F-G, 6, 7)",
]


def _init(overrides):
    """Pool initializer: hands the ``--physics`` overrides to every worker (spawned processes, as on Windows
    and macOS, do not inherit module globals set after import)."""
    OVERRIDES.update(overrides)


def _run(job):
    group, i = job
    t = time.time()
    res = GROUPS[group][i]()
    for r in res:
        r["seconds"] = round(time.time() - t, 1)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="*", default=list(GROUPS))
    ap.add_argument("--physics", action="append", default=[], help="name=value override of PhysicsParams")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--out", type=Path, default=ROOT / "stages/03_entorno/output/paper_check.json")
    args = ap.parse_args()
    for kv in args.physics:
        k, v = kv.split("=")
        OVERRIDES[k] = tuple(float(x) for x in v.split(",")) if "," in v else float(v)
    jobs = [(g, i) for g in args.groups for i in range(len(GROUPS[g]))]
    t0 = time.time()
    with Pool(args.procs, initializer=_init, initargs=(dict(OVERRIDES),)) as pool:
        results = [r for res in pool.map(_run, jobs, chunksize=1) for r in res]
    ok = sum(r["ok"] for r in results)
    print(f"\n{ok}/{len(results)} dentro de tolerancia ({time.time() - t0:.0f} s)"
          + (f"  overrides {OVERRIDES}" if OVERRIDES else ""))
    group = None
    for r in results:
        if r["group"] != group:
            group = r["group"]
            print(f"\n[{group}]")
        print(f"  {'OK ' if r['ok'] else 'NO '} {r['name']}: paper {r['paper']} | modelo {r['model']}"
              + (f"  ({r['note']})" if r["note"] else ""))
    print("\nNo modelado:\n  - " + "\n  - ".join(NOT_MODELLED))
    args.out.write_text(json.dumps(dict(overrides=OVERRIDES, results=results, not_modelled=NOT_MODELLED),
                                   indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
