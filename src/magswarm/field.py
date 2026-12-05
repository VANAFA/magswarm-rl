"""Field of the actuator of Yang et al., *Device* 2024: two cuboid permanent magnets on a bar.

The paper simulates this field with Magpylib (Fig. S20, refs 3-4 of its SI); this module evaluates the same
analytic model (a uniformly polarised cuboid) in numba so the simulator can call it every few microseconds,
and the tests check it against Magpylib itself.

Two blocks polarised vertically with opposite signs (one north up, one south up), as drawn in Fig. S20. The paper
gives no dimensions (Fig. S20 draws blocks of ~30 x 20 mm with centres ~40 mm from the shaft): the block size, the
shaft-to-centre distance and the polarisation are fitted to the measured fields and to the orbit of Fig. S23
(``physics.PhysicsParams``; ``stages/03_entorno/output/reporte_entorno.md`` discusses the fit and what it misses).

Units: mm and mT. Table surface at z = 0; the magnets' top faces sit at z = -gap.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

Array = np.ndarray


@njit(cache=True, fastmath=False)
def _cuboid_z(x, y, z, a, b, c, pol):
    """Field (mT) at (x, y, z) of a cuboid centred at the origin, half sizes (a, b, c), polarised along +z
    with ``pol`` mT. Closed form of Yang (1990) / Engel-Herbert & Hesjedal (2005), the one Magpylib uses."""
    bx = 0.0
    by = 0.0
    bz = 0.0
    for i in range(2):
        xi = x - (a if i == 0 else -a)
        for j in range(2):
            yj = y - (b if j == 0 else -b)
            for k in range(2):
                zk = z - (c if k == 0 else -c)
                r = math.sqrt(xi * xi + yj * yj + zk * zk)
                s = 1.0 if (i + j + k) % 2 == 0 else -1.0
                bx += s * math.log(yj + r)
                by += s * math.log(xi + r)
                bz += s * math.atan2(xi * yj, zk * r)
    f = pol / (4.0 * math.pi)
    return -f * bx, -f * by, f * bz


@njit(cache=True)
def rig_field(points, cx, cy, theta, gap, radius, half, pol):
    """Field ``B`` (M, 3) in mT at table points (M, 3) in mm, and its Jacobian ``J[m, c, i] = dB_c / dx_i``
    (mT/mm = T/m), from the two magnets of a rig with shaft at (cx, cy), bar angle ``theta``, gap ``gap``.

    ``half`` = (a, b, c) half sizes of each block in its own frame (a along the bar). Magnet 0 sits at
    +radius along the bar with north up, magnet 1 at -radius with south up.
    """
    m = points.shape[0]
    b_out = np.zeros((m, 3))
    j_out = np.zeros((m, 3, 3))
    ct = math.cos(theta)
    st = math.sin(theta)
    a, b, c = half[0], half[1], half[2]
    zc = -gap - c
    h = 1e-3
    for p in range(m):
        for mag in range(2):
            sgn = 1.0 if mag == 0 else -1.0
            mx = cx + sgn * radius * ct
            my = cy + sgn * radius * st
            dx = points[p, 0] - mx
            dy = points[p, 1] - my
            lx = ct * dx + st * dy  # into the block's frame (x along the bar)
            ly = -st * dx + ct * dy
            lz = points[p, 2] - zc
            bx, by, bz = _cuboid_z(lx, ly, lz, a, b, c, sgn * pol)
            b_out[p, 0] += ct * bx - st * by
            b_out[p, 1] += st * bx + ct * by
            b_out[p, 2] += bz
            # Jacobian in the block frame by central differences, then rotated: J = R J_l R^T
            jl = np.zeros((3, 3))
            for i in range(3):
                ex = h if i == 0 else 0.0
                ey = h if i == 1 else 0.0
                ez = h if i == 2 else 0.0
                px, py, pz = _cuboid_z(lx + ex, ly + ey, lz + ez, a, b, c, sgn * pol)
                qx, qy, qz = _cuboid_z(lx - ex, ly - ey, lz - ez, a, b, c, sgn * pol)
                jl[0, i] = (px - qx) / (2 * h)
                jl[1, i] = (py - qy) / (2 * h)
                jl[2, i] = (pz - qz) / (2 * h)
            rot = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]])
            j_out[p] += rot @ jl @ rot.T
    return b_out, j_out


def rig_field_np(points: Array, cx: float, cy: float, theta: float, gap: float, radius: float,
                 half: Array, pol: float):
    """Convenience wrapper: accepts (M, 2) table points (z = 0) or (M, 3)."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[-1] == 2:
        pts = np.concatenate([pts, np.zeros((len(pts), 1))], axis=-1)
    return rig_field(np.ascontiguousarray(pts), float(cx), float(cy), float(theta), float(gap), float(radius),
                     np.asarray(half, dtype=np.float64), float(pol))
