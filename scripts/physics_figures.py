"""Figures of the physics for the report (stage 02 output, used by the environment section of stage 07).

Every curve of the model is computed here from ``magswarm`` with the default ``PhysicsParams``; every number of the
paper comes from ``stages/03_entorno/output/paper_check.json`` (written by ``scripts/paper_check.py``) or, for the
contact forces, from the prism reference of ``tests/test_physics.py``. Run from the repository root:

    python scripts/physics_figures.py            # writes stages/02_modelo_fisico/output/fig_*.png
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from magswarm.physics import PhysicsParams, Rig, b_max, field_at, magnet_centres, magnetic_wrench, pole_offsets

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "stages/02_modelo_fisico/output"
CHECK = ROOT / "stages/03_entorno/output/paper_check.json"

# Palette (categorical slots 1-2 of the team's charts: model blue, paper orange) and chrome
MODEL, PAPER = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 10, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "legend.fontsize": 8,
    "figure.dpi": 200, "savefig.bbox": "tight", "lines.linewidth": 2.0, "lines.markersize": 6,
})

P = PhysicsParams()
C = np.full(2, P.table_size / 2)
FIG5A = {13.0: {0: 120, 10: 175, 20: 235, 30: 255, 40: 260, 50: 230, 60: 133},
         42.0: {0: 24.8, 20: 26.5, 40: 31.0, 60: 23.0, 80: 12.4}}  # as in scripts/paper_check.py
FIG_S19 = {13: 260, 16: 200, 20: 150, 27: 100, 38: 50, 42: 30}


def load_check():
    return json.loads(CHECK.read_text(encoding="utf-8"))["results"]


def b_max_profile(gap, radii):
    """Largest |B| a point at each distance from the shaft sees during a turn (Fig. 5A's quantity)."""
    phi = np.linspace(0.0, np.pi, 73)
    out = []
    for r in radii:
        b, _ = field_at(C + r * np.c_[np.cos(phi), np.sin(phi)], Rig(C.copy(), gap), P)
        out.append(np.linalg.norm(b, axis=1).max())
    return np.array(out)


def fig_field_map():
    """|B| on the workspace with the bar along x, at the strongest-use gap (13 mm) and the weakest (42 mm)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), constrained_layout=True)
    half = 60.0
    xs = np.linspace(C[0] - half, C[0] + half, 181)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.c_[gx.ravel(), gy.ravel()]
    for ax, gap in zip(axes, (13.0, 42.0)):
        rig = Rig(C.copy(), gap, angle=0.0)
        b, _ = field_at(pts, rig, P)
        mag = np.linalg.norm(b, axis=1).reshape(gx.shape)
        im = ax.imshow(mag, origin="lower", extent=(-half, half, -half, half), cmap=BLUES, vmin=0)
        bx, by = b[:, 0].reshape(gx.shape), b[:, 1].reshape(gx.shape)
        ax.streamplot(xs - C[0], xs - C[1], bx, by, color="#9c9c9c", linewidth=0.5, density=0.9, arrowsize=0.6)
        for k, (cx, cy) in enumerate(magnet_centres(rig, P) - C):
            a, w = P.magnet_size[0] / 2, P.magnet_size[1] / 2
            ax.add_patch(plt.Rectangle((cx - a, cy - w), 2 * a, 2 * w, fill=False, ec=INK, lw=1.0, ls="--"))
            ax.text(cx, cy + w + 3, "N arriba" if k == 0 else "S arriba", ha="center", va="bottom", fontsize=7,
                    color=INK)
        ax.plot(0, 0, marker="+", color=INK, ms=8, mew=1.2)
        ax.set_title(f"Gap de {gap:.0f} mm (B_max ≈ {b_max(gap, P):.0f} mT)")
        ax.set_xlabel("x desde el eje (mm)")
        ax.set_ylabel("y desde el eje (mm)")
        ax.grid(False)
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        cb = fig.colorbar(im, ax=ax, shrink=0.85)
        cb.set_label("|B| en la mesa (mT)", color=INK2)
        cb.outline.set_edgecolor(AXIS)
    fig.suptitle("Campo del actuador sobre la mesa, con la barra a lo largo de x", x=0.01, ha="left",
                 fontweight="bold", color=INK, fontsize=10)
    fig.savefig(OUT / "fig_campo_mapa.png")
    plt.close(fig)


def fig_field_validation():
    """B_max against the distance from the shaft (Fig. 5A) and against the gap (Fig. S19)."""
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), constrained_layout=True)
    for ax, gap in zip(axes[:2], (13.0, 42.0)):
        pts = FIG5A[gap]
        r = np.linspace(0, max(pts) + 10, 91)
        ax.plot(r, b_max_profile(gap, r), color=MODEL, label="modelo")
        ax.plot(list(pts), list(pts.values()), "o", color=PAPER, mec="white", mew=1.5, label="paper (Fig. 5A)")
        ax.set_title(f"Perfil de B_max, gap de {gap:.0f} mm")
        ax.set_xlabel("distancia al eje (mm)")
        ax.set_ylabel("B_max (mT)")
        ax.set_ylim(0, None)
    gaps = np.linspace(P.gap_range[0], P.gap_range[1], 80)
    ax = axes[2]
    ax.plot(gaps, [b_max(g, P) for g in gaps], color=MODEL, label="modelo")
    ax.plot(list(FIG_S19), list(FIG_S19.values()), "o", color=PAPER, mec="white", mew=1.5, label="paper (Fig. S19)")
    ax.axvline(P.gap_range[0], color=AXIS, lw=1, ls=":")
    ax.text(P.gap_range[0] + 0.6, 330, f"gap mínimo {P.gap_range[0]} mm\n= 0.35 T del sistema", fontsize=7,
            color=INK2, va="top")
    ax.set_title("B_max contra el gap")
    ax.set_xlabel("gap entre la mesa y los imanes (mm)")
    ax.set_ylabel("B_max (mT)")
    ax.set_ylim(0, None)
    axes[0].legend(loc="lower center")
    axes[2].legend(loc="upper right")
    fig.savefig(OUT / "fig_campo_validacion.png")
    plt.close(fig)


def fig_orbit(results):
    """Orbital dragging (Fig. S23): radius of the orbit by frequency, and the loss above 7 Hz."""
    radius = {}
    lost = []
    for it in results:
        if it["group"] != "orbit":
            continue
        m = re.match(r"arrastre orbital a ([\d.]+) Hz: radio", it["name"])
        if m:
            radius[float(m.group(1))] = (float(it["paper"]), float(it["model"]))
        m = re.match(r"arrastre orbital a ([\d.]+) Hz: se pierde", it["name"])
        if m:
            lost.append(float(m.group(1)))
    f = sorted(radius)
    fig, ax = plt.subplots(figsize=(4.6, 3.0), constrained_layout=True)
    ax.plot(f, [radius[k][1] for k in f], "-o", color=MODEL, mec="white", mew=1.5, label="modelo")
    ax.plot(f, [radius[k][0] for k in f], "-o", color=PAPER, mec="white", mew=1.5, label="paper (Fig. S23)")
    for k in lost:
        ax.axvspan(k - 0.35, k + 0.35, color=GRID, lw=0)
    if lost:
        ax.text(np.mean(lost), 45, "se pierde\n(modelo y paper)", ha="center", va="top", fontsize=7, color=INK2)
    ax.set_xlim(0, max(lost + f) + 1)
    ax.set_ylim(0, 50)
    ax.set_xlabel("frecuencia del campo (Hz)")
    ax.set_ylabel("radio de la órbita (mm)")
    ax.set_title("Arrastre orbital a 13 mm de gap")
    ax.legend(loc="lower left")
    fig.savefig(OUT / "fig_orbita.png")
    plt.close(fig)


def contact_forces(grid):
    """Force (nN) on the second robot of the four contacts of tests/test_physics.py, with a given pole grid."""
    from dataclasses import replace

    p = replace(P, pole_grid=grid)
    rig = Rig(np.array([500.0, 500.0]), 42.0)  # magnets far away: only the robots act on each other
    out = []
    for offset, alpha, axis in (((0.6, 0.0), 0.0, 0), ((0.0, 0.3), 90.0, 1), ((0.3, 0.3), 45.0, 1),
                                ((0.0, 0.3), 0.0, 1)):
        pair = np.array([[60.0, 60.0, 0.15], [60.0 + offset[0], 60.0 + offset[1], 0.15]])
        f, _, _, _ = magnetic_wrench(pair, np.stack([np.eye(3)] * 2), np.deg2rad([alpha] * 2), rig.xy[0], rig.xy[1],
                                     rig.angle, rig.gap - p.gap_offset, p.rig_radius, p.magnet_half,
                                     p.magnet_polarization, p.robot_moment,
                                     p.robot_susceptibility, *pole_offsets(p), 3.0)
        out.append(f[1, axis])
    return np.array(out)


def fig_contact():
    """Robot-robot bonds against a uniformly magnetised prism (reference of tests/test_physics.py)."""
    cases = ["HT punta con punta", "FF cara a cara", "SC escalonado", "HT de costado\n(repulsión)"]
    prism = np.array([-27900.0, -46600.0, -15550.0, 17800.0])
    now, before = contact_forces((2, 1)), contact_forces((3, 1))
    err_now, err_before = 100 * (now / prism - 1), 100 * (before / prism - 1)
    y = np.arange(len(cases))
    fig, ax = plt.subplots(figsize=(5.4, 2.9), constrained_layout=True)
    ax.axvspan(-20, 20, color="#f3f3f3", lw=0)
    ax.axvline(0, color=AXIS, lw=1)
    h = 0.36
    ax.barh(y - h / 2 - 0.01, err_now, height=h, color=MODEL, label="2 cubos por robot (ahora)")
    ax.barh(y + h / 2 + 0.01, err_before, height=h, color=PAPER, label="3 celdas por robot (antes)")
    for yy, e in zip(y, err_now):
        ax.text(e + (2 if e >= 0 else -2), yy - h / 2, f"{e:+.0f} %", va="center", ha="left" if e >= 0 else "right",
                fontsize=7, color=INK)
    for yy, e in zip(y, err_before):
        ax.text(e + (2 if e >= 0 else -2), yy + h / 2, f"{e:+.0f} %", va="center", ha="left" if e >= 0 else "right",
                fontsize=7, color=INK)
    ax.set_yticks(y, cases)
    ax.invert_yaxis()
    ax.set_xlim(-70, 115)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("error contra el prisma uniformemente imantado (%)\nbanda gris: ±20 %, la tolerancia de los tests")
    ax.set_title("Fuerza entre dos robots en contacto")
    ax.legend(loc="lower right")
    fig.savefig(OUT / "fig_contacto.png")
    plt.close(fig)


GROUPS = [("robot", "Robots"), ("rig", "Actuador"), ("field", "Campo (Fig. S19)"), ("profile", "Perfil (Fig. 5A)"),
          ("transition", "Transición (S22, Video S5)"), ("return", "Vuelta al centro"), ("spin", "Giro en el centro"),
          ("nmax", "Nmax (Fig. S7)"), ("pivot", "Pivoteo (Fig. 2H-J)"), ("orbit", "Arrastre orbital"),
          ("swarm", "Enjambres de 200"), ("weak", "Campo estático débil"), ("revolve", "Revolución a 15 Hz"),
          ("throw", "Lanzamiento a 15 Hz")]


def fig_compliance(results):
    """How many numbers of the paper the simulator reproduces, by group (scripts/paper_check.py)."""
    rows = []
    for key, label in GROUPS:
        items = [it for it in results if it["group"] == key]
        if items:
            rows.append((label, sum(it["ok"] for it in items), len(items)))
    ok_total, n_total = sum(r[1] for r in rows), sum(r[2] for r in rows)
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(5.4, 3.8), constrained_layout=True)
    ok = np.array([r[1] for r in rows])
    bad = np.array([r[2] - r[1] for r in rows])
    ax.barh(y, ok, color=MODEL, height=0.62, label="dentro de tolerancia")
    ax.barh(y, bad, left=ok + 0.06 * (bad > 0), color=PAPER, height=0.62, label="fuera")
    for yy, (label, k, n) in zip(y, rows):
        ax.text(n + 0.3, yy, f"{k}/{n}", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("ítems medidos")
    ax.set_xlim(0, max(r[2] for r in rows) + 2)
    ax.set_title(f"Números del paper que reproduce el simulador: {ok_total} de {n_total}")
    ax.legend(loc="lower right")
    fig.savefig(OUT / "fig_cumplimiento.png")
    plt.close(fig)


def fig_environment():
    """One frame of the Gather environment as the agent's world looks: field map, magnets, robots and goal."""
    from magswarm.env import make_env

    table_px, margin, zoom = 2400, 24, 8.0  # px; zoom window side in mm (a robot is 0.6 mm long)
    env = make_env("gather", n_particles=10, render_mode="rgb_array",
                   render_options={"show_hud": False, "style": "dark", "table_px": table_px, "margin": margin})
    env.reset(seed=10000, options={"rig_gap": 13.0, "rig_freq": 2.5})
    for _ in range(10):
        env.step(np.array([-2 / 3, 0.0, 0.0, 0.0], dtype=np.float32))  # 2.5 Hz, stage still
    frame = env.render()
    pos = env.unwrapped.world.pos
    env.close()
    # zoom on the largest group of robots
    near = (np.linalg.norm(pos[:, None] - pos[None], axis=-1) < 3.0).sum(axis=1)
    centre = pos[np.argmax(near)]
    ppu = table_px / P.table_size
    px = margin + centre[0] * ppu, margin + (P.table_size - centre[1]) * ppu
    h = zoom / 2 * ppu
    x0, x1, y0, y1 = (int(round(v)) for v in (px[0] - h, px[0] + h, px[1] - h, px[1] + h))
    fig, (ax, az) = plt.subplots(1, 2, figsize=(7.2, 3.7), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [1, 1]})
    ax.imshow(frame)
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.0))
    ax.set_axis_off()
    ax.set_title("Mesa de 120 mm: campo, imanes y objetivo")
    az.imshow(frame[y0:y1, x0:x1])
    az.set_axis_off()
    az.set_title(f"Ampliación de {zoom:.0f} × {zoom:.0f} mm: los robots")
    fig.suptitle("Juntar con 10 robots HT, imanes a 13 mm girando a 2.5 Hz (0.5 s después de prender el motor)",
                 x=0.01, ha="left", fontweight="bold", color=INK, fontsize=9)
    fig.savefig(OUT / "fig_entorno.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = load_check()
    fig_field_map()
    fig_field_validation()
    fig_orbit(results)
    fig_contact()
    fig_compliance(results)
    fig_environment()
    print("\n".join(sorted(str(p.relative_to(ROOT)) for p in OUT.glob("fig_*.png"))))


if __name__ == "__main__":
    main()
