"""Magnetic physics of the table: two magnets fixed under it, magnetic microrobots on top.

Setup after Yang et al., *Device* 2024 (magnetic swarm intelligence of NdFeB microrobots): the field is
made by permanent magnets spun by motors. Here each magnet sits at a fixed point ``(s_k, z = -1)`` under
the table and the agent only controls it, never moves it: the spin axis and rate ``Omega_k`` (a
diametrically magnetised magnet on a gimballed motor shaft, so its moment stays perpendicular to the
shaft) and the strength ``u_k`` in ``[0, 1]`` (the paper sets ``B_max`` with the magnet-sample distance).

Particle models (``PhysicsParams.particle_kind``):

* ``"permanent"`` (default, the paper's robots): rigid body with a fixed moment ``m_perm s^3`` at angle
  ``magnetization_angle`` from its long axis (0 / 45 / 90 deg in the paper). Torque ``m x B`` turns it
  against Stokes rotational drag; turning about a horizontal axis makes it roll on the table
  (``v = eta a (omega x z)``, the paper's walking/pivoting); turning about the vertical makes it spin in
  place. Force ``grad(m.B)`` drags it towards strong field (the paper's orbital dragging). Above a
  rate the field outruns it (step-out), and that rate falls with ``|B|``, so frequency selects regions.
* ``"soft"`` (the proposal's original core): soft iron, ``m = s^3 B`` (saturating), force
  ``s^3 grad|B|^2``, no torque and no rolling.

Dimensionless: length = magnet depth ``h``; field unit = ``mu0 m_max / (4 pi h^3)`` (a vertical magnet with
``u = 1`` gives ``|B| = 2`` right above it); drag ``gamma = s`` and ``gamma_rot = (4/3) a^2 s^3``.
No Gymnasium dependency: reused by tests, baselines and the renderer.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Tuple

import numpy as np

Array = np.ndarray
Z = np.array([0.0, 0.0, 1.0])


# --------------------------------------------------------------------------------------------------
# Parameters and state
# --------------------------------------------------------------------------------------------------


@dataclass
class PhysicsParams:
    """Dimensionless parameters (lengths in units of the magnet depth ``h``)."""

    table_size: float = 6.0
    n_sources: int = 2
    source_positions: Optional[Tuple[Tuple[float, float], ...]] = None
    """Fixed magnet positions under the table; default: 2 h apart, centred."""
    particle_radius: float = 0.05
    particle_kind: str = "permanent"
    m_perm: float = 1.5
    """Moment of a size-1 permanent robot (a soft particle has ``|m| = 1`` at ``|B| = 1``)."""
    magnetization_angle: float = 0.0
    """Angle (deg) between the robot's moment and its long axis: 0 head-to-tail, 45 slipped, 90 face-to-face."""
    roll_efficiency: float = 0.8
    """``eta`` in ``v = eta a (omega x z)``: 1 is rolling without slip."""
    b_sat: float = 2.5
    """Soft particles: induced moment saturates above this ``|B|``."""
    dd_contact_ratio: float = 2.0
    """Dipole-dipole force between two touching size-1 particles with ``|m| = 1``, in force units."""
    contact_stiffness: float = 400.0
    static_friction: float = 0.0
    omega_max: float = 100.0
    """Magnet spin rate for a full action, rad per time unit (the paper's 15 Hz ceiling)."""
    source_du_max: float = 0.25
    """Maximum change of a magnet's strength ``u`` per control step."""
    control_dt: float = 0.05
    substeps: int = 25
    max_turn: float = 0.5
    """Cap on a robot's rotation per sub-step (rad), like the displacement cap."""
    randomize: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    """Domain-randomization ranges ``{param_name: (low, high)}``, sampled on every ``reset``."""

    @property
    def dt(self) -> float:
        return self.control_dt / self.substeps

    @property
    def source_xy(self) -> Array:
        if self.source_positions is not None:
            return np.asarray(self.source_positions, dtype=np.float64).reshape(self.n_sources, 2)
        c = self.table_size / 2
        xs = c + np.linspace(-1.0, 1.0, self.n_sources) if self.n_sources > 1 else np.array([c])
        return np.stack([xs, np.full(self.n_sources, c)], axis=-1)

    @property
    def dd_coupling(self) -> float:
        """``kappa`` such that two touching size-1 dipoles side by side with ``|m| = 1`` feel
        ``|F| = kappa * 3 / (2 a0)^4 = dd_contact_ratio``."""
        return self.dd_contact_ratio * (2.0 * self.particle_radius) ** 4 / 3.0

    def sample(self, rng: np.random.Generator) -> "PhysicsParams":
        if not self.randomize:
            return replace(self)
        return replace(self, **{k: float(rng.uniform(lo, hi)) for k, (lo, hi) in self.randomize.items()})


@dataclass
class SimState:
    """Mutable simulation state. Positions in table coordinates ``[0, L]^2``."""

    source_pos: Array  # (K, 2) fixed
    source_dir: Array  # (K, 3) unit moment direction of each magnet
    source_u: Array  # (K,) strength in [0, 1]
    particle_pos: Array  # (N, 2)
    particle_size: Array  # (N,) relative radius s = a / a0
    time: float = 0.0
    particle_rot: Optional[Array] = None  # (N, 3, 3) body-to-world rotation of each robot
    source_omega: Optional[Array] = None  # (K, 3) current spin of each magnet (set by the action)

    def __post_init__(self):
        if self.particle_rot is None:
            self.particle_rot = np.repeat(np.eye(3)[None], self.particle_pos.shape[0], axis=0)
        if self.source_omega is None:
            self.source_omega = np.zeros((self.source_pos.shape[0], 3))

    def copy(self) -> "SimState":
        return SimState(self.source_pos.copy(), self.source_dir.copy(), self.source_u.copy(),
                        self.particle_pos.copy(), self.particle_size.copy(), self.time,
                        self.particle_rot.copy(), self.source_omega.copy())

    @property
    def n_particles(self) -> int:
        return int(self.particle_pos.shape[0])

    @property
    def source_m(self) -> Array:
        return self.source_u[:, None] * self.source_dir


# --------------------------------------------------------------------------------------------------
# Field of point dipoles buried at depth 1
# --------------------------------------------------------------------------------------------------


def dipole_field_and_jacobian(points: Array, source_pos: Array, source_m: Array) -> Tuple[Array, Array]:
    """Field ``B`` (M, 3) at table points (M, 2) and its in-plane Jacobian ``J[m, c, i] = dB_c/dp_i``.

    ``B = (3 r (r.m) - m r^2) / r^5`` with ``r = (p - s, 1)`` from each magnet to the point.
    """
    points = np.asarray(points, dtype=np.float64)
    m = np.asarray(source_m, dtype=np.float64)[None]  # (1, K, 3)
    r = np.empty((points.shape[0], m.shape[1], 3))
    r[..., :2] = points[:, None, :] - np.asarray(source_pos, dtype=np.float64)[None]
    r[..., 2] = 1.0
    r2 = np.sum(r * r, axis=-1)
    inv5 = r2 ** -2.5
    rm = np.sum(r * m, axis=-1)  # (M, K)
    b = (3.0 * (rm * inv5)[..., None] * r - (m * (inv5 * r2)[..., None])).sum(axis=1)
    # dB_c/dr_i = 3 (d_ci rm + r_c m_i) / r^5 - 15 r_c rm r_i / r^7 + 3 m_c r_i / r^5, i in {x, y}
    inv7 = inv5 / r2
    j = np.empty((points.shape[0], 3, 2))
    for i in range(2):
        d = 3.0 * (r * m[..., i:i + 1] + m * r[..., i:i + 1]) * inv5[..., None]
        d -= 15.0 * r * (rm * r[..., i] * inv7)[..., None]
        d[..., i] += 3.0 * rm * inv5
        j[:, :, i] = d.sum(axis=1)
    return b, j


def dipole_field(points: Array, source_pos: Array, source_m: Array) -> Array:
    """Field only (M, 3); about 3x cheaper than with the Jacobian, which matters for field-line tracing."""
    m = np.asarray(source_m, dtype=np.float64)[None]
    r = np.empty((len(points), m.shape[1], 3))
    r[..., :2] = np.asarray(points, dtype=np.float64)[:, None, :] - np.asarray(source_pos, dtype=np.float64)[None]
    r[..., 2] = 1.0
    r2 = np.sum(r * r, axis=-1)
    inv5 = r2 ** -2.5
    return (3.0 * (np.sum(r * m, axis=-1) * inv5)[..., None] * r - m * (inv5 * r2)[..., None]).sum(axis=1)


def grad_b_squared(points: Array, source_pos: Array, source_m: Array) -> Tuple[Array, Array]:
    """Return ``(B, grad|B|^2)`` with shapes (M, 3) and (M, 2)."""
    b, j = dipole_field_and_jacobian(points, source_pos, source_m)
    return b, 2.0 * np.einsum("mc,mci->mi", b, j)


def saturation_factor(b_norm: Array, b_sat: float) -> Array:
    if not np.isfinite(b_sat):
        return np.ones_like(b_norm)
    return np.minimum(1.0, b_sat / np.maximum(b_norm, 1e-12))


def induced_moments(b: Array, sizes: Array, b_sat: float) -> Array:
    """Soft particles: ``m = s^3 B min(1, b_sat / |B|)``."""
    return (sizes**3 * saturation_factor(np.linalg.norm(b, axis=-1), b_sat))[:, None] * b


def body_moment(params: PhysicsParams) -> Array:
    """Moment direction in the robot's body frame; the long axis is body x."""
    a = np.deg2rad(params.magnetization_angle)
    return np.array([np.cos(a), np.sin(a), 0.0])


def permanent_moments(state: SimState, params: PhysicsParams) -> Array:
    return (params.m_perm * state.particle_size**3)[:, None] * (state.particle_rot @ body_moment(params))


def particle_moments(state: SimState, params: PhysicsParams, b: Array) -> Array:
    if params.particle_kind == "permanent":
        return permanent_moments(state, params)
    return induced_moments(b, state.particle_size, params.b_sat)


def source_forces(state: SimState, params: PhysicsParams) -> Tuple[Array, Array]:
    """In-plane force (N, 2) of the magnets on each particle, and ``B`` (N, 3) at the particles.

    Soft: ``s^3 grad|B|^2`` (``s^3 b_sat grad|B|`` saturated). Permanent: ``grad(m.B) = sum_c m_c grad B_c``.
    """
    b, j = dipole_field_and_jacobian(state.particle_pos, state.source_pos, state.source_m)
    if params.particle_kind == "permanent":
        return np.einsum("mc,mci->mi", permanent_moments(state, params), j), b
    grad = 2.0 * np.einsum("mc,mci->mi", b, j)
    sat = saturation_factor(np.linalg.norm(b, axis=-1), params.b_sat)
    return (state.particle_size**3 * sat)[:, None] * grad, b


# --------------------------------------------------------------------------------------------------
# Particle-particle interactions
# --------------------------------------------------------------------------------------------------


def dipole_dipole_forces(pos: Array, moments: Array, radii: Array, kappa: float) -> Array:
    """Pairwise dipole forces (N, 2) between particles on the table (``r`` planar, moments 3D).

    Force on ``j`` from ``i``, ``r = x_j - x_i``:
    ``3 kappa / r^5 [(m_i.r) m_j + (m_j.r) m_i + (m_i.m_j) r - 5 (m_i.r)(m_j.r) r / r^2]``,
    with ``r`` clamped at contact so transient overlaps do not blow up.
    """
    n = pos.shape[0]
    if n < 2 or kappa == 0.0:
        return np.zeros((n, 2))
    rvec = pos[None, :, :] - pos[:, None, :]
    dist = np.linalg.norm(rvec, axis=-1)
    np.fill_diagonal(dist, np.inf)
    dist_c = np.maximum(dist, radii[:, None] + radii[None, :])
    mi_r = np.einsum("ik,ijk->ij", moments[:, :2], rvec)
    mj_r = np.einsum("jk,ijk->ij", moments[:, :2], rvec)
    mi_mj = moments @ moments.T
    term = (mi_r[..., None] * moments[None, :, :2] + mj_r[..., None] * moments[:, None, :2]
            + mi_mj[..., None] * rvec - 5.0 * (mi_r * mj_r / dist_c**2)[..., None] * rvec)
    f = 3.0 * kappa * term / (dist_c**5)[..., None]
    f[np.arange(n), np.arange(n)] = 0.0
    return f.sum(axis=0)


def dipole_dipole_field(pos: Array, moments: Array, radii: Array, kappa: float) -> Array:
    """Field (N, 3) at each particle from all the others: ``kappa (3 r^(r^.m) - m) / r^3``."""
    n = pos.shape[0]
    if n < 2 or kappa == 0.0:
        return np.zeros((n, 3))
    rvec = np.zeros((n, n, 3))
    rvec[..., :2] = pos[None, :, :] - pos[:, None, :]  # field of i evaluated at j
    dist = np.linalg.norm(rvec, axis=-1)
    np.fill_diagonal(dist, np.inf)
    dist_c = np.maximum(dist, radii[:, None] + radii[None, :])
    rhat = rvec / dist[..., None]
    mi_r = np.einsum("ik,ijk->ij", moments, rhat)
    b = kappa * (3.0 * mi_r[..., None] * rhat - moments[:, None, :]) / (dist_c**3)[..., None]
    b[np.arange(n), np.arange(n)] = 0.0
    return b.sum(axis=0)


def contact_forces(pos: Array, radii: Array, k_c: float) -> Array:
    """Soft repulsion between overlapping particles: ``F = k_c max(0, a_i + a_j - d) n``."""
    n = pos.shape[0]
    if n < 2:
        return np.zeros((n, 2))
    rvec = pos[:, None, :] - pos[None, :, :]
    dist = np.linalg.norm(rvec, axis=-1)
    np.fill_diagonal(dist, np.inf)
    overlap = np.maximum(0.0, radii[:, None] + radii[None, :] - dist)
    return ((k_c * overlap)[..., None] * rvec / dist[..., None]).sum(axis=1)


def wall_forces(pos: Array, radii: Array, table_size: float, k_c: float) -> Array:
    return k_c * (np.maximum(0.0, radii[:, None] - pos) - np.maximum(0.0, pos + radii[:, None] - table_size))


def total_forces(state: SimState, params: PhysicsParams) -> Tuple[Array, Array, Array]:
    """All in-plane forces on the particles. Returns ``(F, B_sources, moments)``."""
    f, b = source_forces(state, params)
    radii = params.particle_radius * state.particle_size
    m = particle_moments(state, params, b)
    f = f + dipole_dipole_forces(state.particle_pos, m, radii, params.dd_coupling)
    f = f + contact_forces(state.particle_pos, radii, params.contact_stiffness)
    f = f + wall_forces(state.particle_pos, radii, params.table_size, params.contact_stiffness)
    return f, b, m


def particle_omega(state: SimState, params: PhysicsParams, b_src: Array, m: Array) -> Array:
    """Overdamped angular velocity (N, 3) of permanent robots: ``(m x B) / gamma_rot``."""
    radii = params.particle_radius * state.particle_size
    b = b_src + dipole_dipole_field(state.particle_pos, m, radii, params.dd_coupling)
    gamma_rot = (4.0 / 3.0) * params.particle_radius**2 * state.particle_size**3
    return np.cross(m, b) / gamma_rot[:, None]


# --------------------------------------------------------------------------------------------------
# Rotations and integration
# --------------------------------------------------------------------------------------------------


def rotation_matrices(omega_dt: Array) -> Array:
    """Rodrigues: rotation matrices (N, 3, 3) for rotation vectors (N, 3)."""
    theta = np.linalg.norm(omega_dt, axis=-1)
    k = omega_dt / np.maximum(theta, 1e-12)[:, None]
    kx = np.zeros((len(k), 3, 3))
    kx[:, 0, 1], kx[:, 0, 2], kx[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    kx[:, 1, 0], kx[:, 2, 0], kx[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    s, c = np.sin(theta)[:, None, None], np.cos(theta)[:, None, None]
    return np.eye(3)[None] + s * kx + (1.0 - c) * (kx @ kx)


def spin_sources(state: SimState, dt: float) -> None:
    """Turn each magnet about its shaft ``Omega_k`` and keep its moment perpendicular to the shaft."""
    w = state.source_omega
    rate = np.linalg.norm(w, axis=-1)
    on = rate > 1e-9
    if not on.any():
        return
    d = np.einsum("kij,kj->ki", rotation_matrices(w[on] * dt), state.source_dir[on])
    axis = w[on] / rate[on, None]
    d -= np.sum(d * axis, axis=-1, keepdims=True) * axis
    # a moment lying on the new shaft has no perpendicular part: pick any perpendicular direction
    tiny = np.linalg.norm(d, axis=-1) < 1e-6
    if tiny.any():
        ref = np.where(np.abs(axis[tiny, 2:3]) < 0.9, Z, np.array([1.0, 0.0, 0.0]))
        d[tiny] = np.cross(axis[tiny], ref)
    state.source_dir[on] = d / np.linalg.norm(d, axis=-1, keepdims=True)


def integrate(state: SimState, params: PhysicsParams, n_substeps: Optional[int] = None) -> SimState:
    """Advance magnets and particles for one control step, explicit Euler, overdamped.

    Translation ``x' = F / s`` (+ rolling for permanent robots); the displacement per sub-step is capped
    at one radius and the rotation at ``max_turn``, so nothing tunnels through a contact.
    """
    n_sub = params.substeps if n_substeps is None else n_substeps
    dt = params.control_dt / n_sub
    radii = params.particle_radius * state.particle_size
    for _ in range(n_sub):
        spin_sources(state, dt)
        f, b, m = total_forces(state, params)
        if params.static_friction > 0.0:
            f = np.where(np.linalg.norm(f, axis=-1, keepdims=True) < params.static_friction, 0.0, f)
        v = f / state.particle_size[:, None]
        if params.particle_kind == "permanent":
            w = particle_omega(state, params, b, m)
            turn = np.linalg.norm(w, axis=-1, keepdims=True) * dt
            w = np.where(turn > params.max_turn, w * params.max_turn / np.maximum(turn, 1e-12), w)
            state.particle_rot = rotation_matrices(w * dt) @ state.particle_rot
            v = v + params.roll_efficiency * radii[:, None] * np.cross(w, Z)[:, :2]
        step = v * dt
        norm = np.linalg.norm(step, axis=-1, keepdims=True)
        step = np.where(norm > radii[:, None], step * radii[:, None] / np.maximum(norm, 1e-12), step)
        state.particle_pos = state.particle_pos + step
        state.time += dt
    state.particle_pos = np.clip(state.particle_pos, radii[:, None], params.table_size - radii[:, None])
    return state


def apply_source_action(state: SimState, action: Array, params: PhysicsParams) -> SimState:
    """Action in ``[-1, 1]^(4K)``: per magnet the shaft spin ``(wx, wy, wz)`` (norm clipped to 1, times
    ``omega_max``) and the strength, mapped to ``[0, 1]`` and slewed by ``source_du_max``."""
    k = state.source_pos.shape[0]
    a = np.clip(np.asarray(action, dtype=np.float64).reshape(k, 4), -1.0, 1.0)
    w = a[:, :3]
    w = w / np.maximum(1.0, np.linalg.norm(w, axis=-1, keepdims=True))
    state.source_omega = w * params.omega_max
    du = np.clip(0.5 * (a[:, 3] + 1.0) - state.source_u, -params.source_du_max, params.source_du_max)
    state.source_u = np.clip(state.source_u + du, 0.0, 1.0)
    return state


def field_on_grid(state: SimState, params: PhysicsParams, resolution: int) -> Tuple[Array, Array]:
    """Field on a ``resolution^2`` grid over the table: ``(xy, B)`` with shapes (R, R, 2), (R, R, 3); row = y."""
    c = (np.arange(resolution) + 0.5) * params.table_size / resolution
    gx, gy = np.meshgrid(c, c)
    b = dipole_field(np.stack([gx.ravel(), gy.ravel()], axis=-1), state.source_pos, state.source_m)
    return np.stack([gx, gy], axis=-1), b.reshape(resolution, resolution, 3)


# --------------------------------------------------------------------------------------------------
# Closed forms used by the tests and the baselines
# --------------------------------------------------------------------------------------------------


def single_source_b_squared(rho: Array, u: float = 1.0) -> Array:
    """Vertical magnet: ``|B|^2 = u^2 (4 + rho^2) / (rho^2 + 1)^4``."""
    rho = np.asarray(rho, dtype=np.float64)
    return u * u * (4.0 + rho * rho) / (rho * rho + 1.0) ** 4


def single_source_radial_force(rho: Array, u: float = 1.0) -> Array:
    """Vertical magnet, soft size-1 particle: ``-6 u^2 rho (5 + rho^2) / (rho^2 + 1)^5`` (peak at 0.342)."""
    rho = np.asarray(rho, dtype=np.float64)
    return -6.0 * u * u * rho * (5.0 + rho * rho) / (rho * rho + 1.0) ** 5


RHO_MAX_FORCE = 0.3420  # root of 7 t^4 + 42 t^2 - 5 = 0


def field_tensor(point: Array, source_pos: Array) -> Array:
    """``T = (3 r^ r^T - I) / r^3`` such that ``B = T m`` at a table point from one magnet."""
    r = np.array([point[0] - source_pos[0], point[1] - source_pos[1], 1.0])
    n = np.linalg.norm(r)
    rh = r / n
    return (3.0 * np.outer(rh, rh) - np.eye(3)) / n**3
