"""Tests of ``magswarm.field`` and ``magswarm.physics`` against Magpylib, analytic identities and the numbers of
Yang et al., Device 2024 (figures of its Supplemental Information)."""

import magpylib as magpy
import numpy as np
import pytest

from magswarm.field import rig_field_np
from magswarm.physics import (PhysicsParams, Rig, World, apply_rig_action, b_max, field_at, magnet_centres,
                              magnetic_wrench, pole_offsets, step_rig)

P = PhysicsParams()
C = np.array([60.0, 60.0])


# ---- field ------------------------------------------------------------------------------------------


def test_field_matches_magpylib():
    """The paper simulates the field with Magpylib (Fig. S20): same model, to machine precision."""
    half, R, pol, gap, ang = P.magnet_half, P.rig_radius, P.magnet_polarization, 20.0, 0.7
    blocks = [magpy.magnet.Cuboid(polarization=(0, 0, s * pol / 1000), dimension=tuple(2 * half),
                                  position=(s * R, 0, -gap - half[2])) for s in (1, -1)]
    for b in blocks:
        b.rotate_from_angax(np.degrees(ang), "z", anchor=0)
    pts = np.c_[np.random.default_rng(0).uniform(-60, 60, (30, 2)), np.full(30, 0.15)]
    ref = magpy.getB(blocks, pts, sumup=True) * 1000
    mine, _ = rig_field_np(pts, 0, 0, ang, gap, R, half, pol)
    assert np.allclose(mine, ref, rtol=1e-9, atol=1e-9)


def test_field_jacobian_is_the_derivative():
    pts = np.c_[np.random.default_rng(1).uniform(20, 100, (10, 2)), np.full(10, 0.2)]
    rig = Rig(C.copy(), 13.0, angle=0.4)
    _, jac = field_at(pts, rig, P)
    eps = 1e-4
    for i in range(3):
        d = np.eye(3)[i] * eps
        fd = (field_at(pts + d, rig, P)[0] - field_at(pts - d, rig, P)[0]) / (2 * eps)
        assert np.allclose(jac[:, :, i], fd, rtol=1e-5, atol=1e-5)


def test_field_against_the_paper():
    """Fig. S19: B_max 260 / 150 / 30 mT at 13 / 20 / 42 mm; Methods: 0.35 T at the closest gap. Fig. 5A (digitised):
    the whole B_max profile at the gaps of orbital dragging (13 mm) and spinning (42 mm). Fig. S4 (far): horizontal
    ~22 mT at the shaft, ~30 mT vertical 35 mm out. (The S19 gradients are left out: at 13 mm the paper's 7 T/m does
    not follow from its own Fig. 5A, which gives ~3.5 T/m from the shaft to the peak.)"""
    assert 250 < b_max(13.0, P) < 300 and 130 < b_max(20.0, P) < 165 and 26 < b_max(42.0, P) < 34
    assert 330 < b_max(P.gap_range[0], P) < 370
    phi = np.linspace(0.0, np.pi, 37)
    fig5a = {13.0: {0: 120, 10: 175, 20: 235, 30: 255, 40: 260, 50: 230, 60: 133},
             42.0: {0: 24.8, 20: 26.5, 40: 31.0, 60: 23.0, 80: 12.4}}
    for gap, points in fig5a.items():
        for r, ref in points.items():
            b, _ = field_at(C + r * np.c_[np.cos(phi), np.sin(phi)], Rig(C.copy(), gap), P)
            assert abs(np.linalg.norm(b, axis=1).max() / ref - 1) < 0.15, (gap, r)
    rig = Rig(C.copy(), 42.0)
    b, _ = field_at(np.array([C, C + [35.0, 0]]), rig, P)
    assert 18 < np.hypot(*b[0, :2]) < 30 and abs(b[0, 2]) < 1e-6 and 25 < abs(b[1, 2]) < 35


# ---- actuator ---------------------------------------------------------------------------------------


def test_motor_ramps_and_turns_clockwise_only():
    rig = Rig(C.copy(), 20.0)
    apply_rig_action(rig, [1.0, 0, 0, 0], P)
    freqs = []
    for _ in range(25):
        step_rig(rig, P, P.control_dt)
        freqs.append(rig.freq)
    assert np.all(np.diff([0.0] + freqs) <= P.motor_accel * P.control_dt + 1e-9)
    assert freqs[19] == P.freq_max and freqs[18] < P.freq_max  # 1 s to reach 15 Hz
    apply_rig_action(rig, [-1.0, 0, 0, 0], P)  # -1 = stopped, never backwards
    for _ in range(30):
        step_rig(rig, P, P.control_dt)
        assert rig.freq >= 0.0
    assert rig.freq == 0.0
    rig = Rig(C.copy(), 20.0, freq=2.0)
    rig.cmd[0] = 2.0
    step_rig(rig, P, 0.01)
    assert np.isclose(rig.angle, 2 * np.pi - 2 * np.pi * 2.0 * 0.01)  # clockwise = decreasing angle


def test_stage_obeys_speed_acceleration_and_travel():
    rig = Rig(np.array([110.0, 60.0]), 20.0)
    apply_rig_action(rig, [-1, 1.0, -1.0, 1.0], P)
    xy, gap = [rig.xy.copy()], [rig.gap]
    chunk = P.sim_dt * P.field_every  # the world steps the actuator at this rate
    for _ in range(200):
        for _ in range(round(P.control_dt / chunk)):
            step_rig(rig, P, chunk)
        xy.append(rig.xy.copy())
        gap.append(rig.gap)
    v = np.diff(xy, axis=0) / P.control_dt
    assert np.all(np.abs(v) <= P.stage_speed_xy + 1e-9)
    assert np.all(np.abs(np.diff(gap)) <= P.stage_speed_z * P.control_dt + 1e-9)
    assert np.all(np.abs(np.diff(v, axis=0)) <= P.stage_accel_xy * P.control_dt + 1e-9)
    assert abs(rig.xy[0] - P.table_size) < 0.05 and abs(rig.vel[0]) < 1e-9  # braked in time at the end of travel
    assert abs(rig.gap - P.gap_range[0]) < 0.05 and abs(rig.vel[2]) < 1e-9  # as close as it goes
    assert np.isclose(np.linalg.norm(np.diff(magnet_centres(rig, P), axis=0)), 2 * P.rig_radius)


# ---- magnetic forces --------------------------------------------------------------------------------


def _wrench(pos, rot, alpha, rig, cutoff=0.0):
    return magnetic_wrench(np.ascontiguousarray(pos), np.ascontiguousarray(rot), np.asarray(alpha, float),
                           rig.xy[0], rig.xy[1], rig.angle, rig.gap - P.gap_offset, P.rig_radius, P.magnet_half,
                           P.magnet_polarization, P.robot_moment, P.robot_susceptibility, *pole_offsets(P), cutoff)


def test_force_from_the_magnets_is_the_gradient_of_the_energy():
    """F = grad(m_rem . B + chi |B|^2 / 2) for a robot of fixed orientation."""
    rng = np.random.default_rng(2)
    rig = Rig(C.copy(), 16.0, angle=0.3)
    pos = np.c_[C + rng.uniform(-40, 40, (5, 2)), np.full(5, 0.15)]
    rot = np.stack([np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(5)])
    rot *= np.sign(np.linalg.det(rot))[:, None, None]
    alpha = rng.choice(np.deg2rad([0, 45, 90]), 5)
    f, _, _, _ = _wrench(pos, rot, alpha, rig)
    m_rem = P.robot_moment * np.einsum("nij,nj->ni", rot, np.c_[np.cos(alpha), np.sin(alpha), 0 * alpha])

    def energy(x):
        b, _ = field_at(x, rig, P)
        return np.sum(m_rem * b, axis=1) + 0.5 * P.robot_susceptibility * np.sum(b * b, axis=1)

    for i in range(3):
        d = np.eye(3)[i] * 1e-4
        assert np.allclose(f[:, i], (energy(pos + d) - energy(pos - d)) / 2e-4, rtol=1e-4, atol=1e-2)


def test_robot_robot_forces_cancel_and_head_to_tail_attracts():
    rig = Rig(np.array([500.0, 500.0]), 42.0)  # magnets far away: only the robots act on each other
    rng = np.random.default_rng(3)
    pos = np.c_[60 + rng.uniform(-1, 1, (6, 2)), np.full(6, 0.15)]
    f, _, _, _ = _wrench(pos, np.stack([np.eye(3)] * 6), np.zeros(6), rig, cutoff=3.0)
    assert np.allclose(f.sum(axis=0), 0.0, atol=1e-5 * np.abs(f).max())  # residue: the far magnets
    pair = np.array([[60.0, 60.0, 0.15], [60.7, 60.0, 0.15]])  # end to end, both moments along +x
    f, _, _, _ = _wrench(pair, np.stack([np.eye(3)] * 2), np.zeros(2), rig, cutoff=3.0)
    assert f[0, 0] > 0 > f[1, 0]


@pytest.mark.parametrize("case, offset, alpha_deg, axis, reference", [
    ("HT end to end", (0.6, 0.0), 0.0, 0, -27900.0),
    ("FF face to face", (0.0, 0.3), 90.0, 1, -46600.0),
    ("SC slipped by one width", (0.3, 0.3), 45.0, 1, -15550.0),
    ("HT side by side (repel)", (0.0, 0.3), 0.0, 1, 17800.0),
])
def test_robot_robot_bonds_match_a_uniformly_magnetised_prism(case, offset, alpha_deg, axis, reference):
    """The bonds that make the paper's assemblies (HT end to end, FF face to face, SC slipped; Fig. 1E, S2), and the
    side-by-side repulsion that keeps HT chains apart (Fig. 4B), against a uniformly magnetised 0.6 x 0.3 x 0.3 mm
    prism (point dipoles on a 20 x 10 x 10 grid, converged to ~1 %): force in nN on the second robot, touching the
    first. Within 20 %; the former 3 x 1 grid doubled the HT bond and halved the HT repulsion."""
    rig = Rig(np.array([500.0, 500.0]), 42.0)  # magnets far away: only the robots act on each other
    pair = np.array([[60.0, 60.0, 0.15], [60.0 + offset[0], 60.0 + offset[1], 0.15]])
    f, _, _, _ = _wrench(pair, np.stack([np.eye(3)] * 2), np.deg2rad([alpha_deg] * 2), rig, cutoff=3.0)
    assert abs(f[1, axis] / reference - 1.0) < 0.2, f"{case}: {f[1, axis]:.0f} nN vs {reference:.0f} nN"


# ---- behaviour against the paper (MuJoCo world) -----------------------------------------------------


def _orbit(freq, n=4, seconds=2.0, **physics):
    """Robots dropped on the orbit at the 13 mm gap: fraction turning round the shaft with the magnets during the
    last 0.5 s (within 25 % of the field's frequency, more than 15 mm out), and their mean radius."""
    p = PhysicsParams(motor_accel=50.0, **physics)
    w = World(p, n)
    rng = np.random.default_rng(1)
    rig = Rig(C.copy(), 13.0)
    rig.cmd[0] = freq
    w.reset(C + [25.0, 0.0] + rng.uniform(-2, 2, (n, 2)), rng.uniform(0, np.pi, n), 90.0, rig)
    w.step(duration=seconds - 0.5)
    ang, rad = [], []
    for _ in range(50):
        w.step(duration=0.01)
        d = w.pos - C
        ang.append(np.arctan2(d[:, 1], d[:, 0]))
        rad.append(np.linalg.norm(d, axis=1))
    rate = -(np.unwrap(np.array(ang), axis=0)[-1] - ang[0]) / 0.49 / (2 * np.pi)  # clockwise turns per second
    rad = np.array(rad).mean(axis=0)
    follow = (np.abs(rate - freq) < 0.25 * freq) & (rad > 15.0)
    return follow.mean(), rad[follow].mean() if follow.any() else np.nan, w


def test_orbital_dragging_follows_slow_and_is_lost_fast():
    """Fig. S22, S23: at 260 mT the swarm follows the magnets round an orbit of 22-28 mm (S22 shows ~22 mm, S23
    27.5 mm at 1 Hz; it lags behind the magnets, whose centres are further out); "Above 7 Hz ... uncontrollable"."""
    follow, radius, w = _orbit(1.0)
    assert follow == 1.0 and 22.0 < radius < 30.0
    assert np.all(w.pos3[:, 2] < 1.0)  # dragged along the workspace, not thrown
    follow, _, _ = _orbit(9.0)
    assert follow < 0.5


def test_orbit_converges_with_half_the_time_step():
    """Temporal convergence (stage 02, minimum test 6): with half the MuJoCo step, and the field updated as often
    or every step, the orbit keeps its followers and its radius within 5 % (measured 2026-12-03: 24.9 / 24.3 /
    24.4 mm at 1 Hz)."""
    follow, radius, _ = _orbit(1.0)
    for physics in ({"sim_dt": 5e-5, "field_every": 10}, {"sim_dt": 5e-5, "field_every": 1}):
        f, r, _ = _orbit(1.0, **physics)
        assert f == follow and abs(r / radius - 1.0) < 0.05, (physics, r, radius)


@pytest.mark.parametrize("alpha", [0.0, 90.0])
def test_assembly_spins_in_place_with_the_field(alpha):
    """Fig. 2 / S13: in the weak field at the shaft an assembly turns clockwise at the field's frequency."""
    p = PhysicsParams(motor_accel=50.0)
    w = World(p, 5)
    row = np.arange(5) - 2
    pos = C + (np.c_[0.62 * row, 0 * row] if alpha == 0 else np.c_[0 * row, 0.32 * row])
    w.reset(pos, np.zeros(5), alpha, Rig(C.copy(), 42.0))
    w.step(duration=0.3)
    w.rig.cmd[0] = 2.5
    w.step(duration=1.0)
    angles = []
    for _ in range(80):
        w.step(duration=0.005)
        d = w.moment_dirs().mean(axis=0)
        angles.append(np.arctan2(d[1], d[0]))
    rate = -np.diff(np.unwrap(angles)).mean() / 0.005 / (2 * np.pi)
    assert abs(rate - 2.5) < 0.1
    assert np.linalg.norm(w.pos.mean(axis=0) - C) < 1.5 and np.linalg.norm(w.pos - w.pos.mean(0), axis=1).max() < 2.0


def test_compiled_step_is_bit_identical_to_the_python_reference():
    """``World.step`` runs the actuator and the wrench compiled (``advance_chunk``) for speed. It must give bit for
    bit what the readable Python loop gives (``step_rig`` + ``_update_forces`` + ``mj_step``), stage end stops and
    motor ramps included: the policies and curves of the team were made with the latter."""
    import mujoco

    p = PhysicsParams()
    g = np.random.default_rng(5)
    start = C + g.uniform(-4, 4, (5, 2)), g.uniform(0, np.pi, 5)
    fast, ref = World(p, 5), World(p, 5)
    for w in (fast, ref):
        w.reset(*start, 0.0, Rig(np.array([3.0, 117.0]), 12.0, angle=1.0))
    k, chunk = p.field_every, p.field_every * p.sim_dt
    for i in range(30):
        a = g.uniform(-1, 1, 4) if i % 3 else np.sign(g.uniform(-1, 1, 4))  # random and to the end stops
        for w in (fast, ref):
            apply_rig_action(w.rig, a, p)
        fast.step()
        for _ in range(int(round(p.control_dt / chunk))):
            step_rig(ref.rig, p, chunk)
            ref._update_forces()
            mujoco.mj_step(ref.model, ref.data, nstep=k)
        assert np.array_equal(fast.data.qpos, ref.data.qpos) and np.array_equal(fast.data.qvel, ref.data.qvel)
        assert np.array_equal(fast.rig.xy, ref.rig.xy) and np.array_equal(fast.rig.vel, ref.rig.vel)
        assert (fast.rig.gap, fast.rig.angle, fast.rig.freq) == (ref.rig.gap, ref.rig.angle, ref.rig.freq)


def test_robots_stay_on_the_workspace_under_random_actions():
    p = PhysicsParams()
    w = World(p, 8)
    rng = np.random.default_rng(4)
    w.reset(rng.uniform(10, 110, (8, 2)), rng.uniform(0, np.pi, 8), 0.0, Rig(C.copy(), 30.0))
    for _ in range(40):
        apply_rig_action(w.rig, rng.uniform(-1, 1, 4), p)
        w.step()
        assert np.all(np.isfinite(w.pos3)) and np.all(w.pos >= 0) and np.all(w.pos <= p.table_size)


def test_a_lone_robot_stays_put_in_the_weak_static_field():
    """Fig. S6: spinning needs only 0.15 T/m, a gradient force well under the friction on a robot lying on the
    dry workspace. With the magnets as far as they go and the motor stopped, a robot 20 mm from the shaft must
    not slide across the dish (the 12/11 calibration let it, and a trained policy exploited it)."""
    for alpha in (0.0, 90.0):
        w = World(PhysicsParams(), 1)
        start = C + [20.0 * np.cos(0.6), 20.0 * np.sin(0.6)]
        w.reset(start[None], np.array([0.3]), alpha, Rig(C.copy(), 42.0))
        w.step(duration=2.0)
        assert np.linalg.norm(w.pos[0] - start) < 2.0
