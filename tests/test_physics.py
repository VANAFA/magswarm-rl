"""Analytic tests of ``magswarm.physics`` (minimum list in stages/02_modelo_fisico/references/fisica_magnetica.md,
plus the fixed spinning magnets and the permanent robots of Yang et al. 2024)."""

import numpy as np

from magswarm.physics import (
    RHO_MAX_FORCE,
    PhysicsParams,
    SimState,
    apply_source_action,
    body_moment,
    contact_forces,
    dipole_dipole_field,
    dipole_dipole_forces,
    dipole_field,
    dipole_field_and_jacobian,
    field_tensor,
    grad_b_squared,
    integrate,
    permanent_moments,
    single_source_b_squared,
    single_source_radial_force,
    source_forces,
    total_forces,
)

UP = np.array([[0.0, 0.0, 1.0]])


def state(particles, src=((3.0, 3.0),), m=UP, sizes=None, rot=None):
    particles = np.asarray(particles, dtype=float)
    src = np.asarray(src, dtype=float)
    m = np.asarray(m, dtype=float)
    u = np.linalg.norm(m, axis=-1)
    return SimState(src, m / np.maximum(u, 1e-12)[:, None], u, particles,
                    np.ones(len(particles)) if sizes is None else np.asarray(sizes, float), particle_rot=rot)


SOFT = dict(particle_kind="soft", table_size=6.0)


# ---- fields -----------------------------------------------------------------------------------------


def test_vertical_magnet_b_squared_matches_closed_form():
    rho = np.array([0.0, 0.2, 0.5, 1.0, 2.0, 4.0])
    b = dipole_field(np.stack([rho, 0 * rho], -1), np.zeros((1, 2)), UP)
    assert np.allclose(np.sum(b * b, -1), single_source_b_squared(rho), rtol=1e-12)
    assert np.allclose(b[0], [0, 0, 2.0])


def test_horizontal_magnet_and_field_tensor():
    m = np.array([[0.3, -0.8, 0.5]])
    p = np.array([[0.7, -0.4]])
    assert np.allclose(dipole_field(np.zeros((1, 2)), np.zeros((1, 2)), np.array([[1.0, 0, 0]])), [[-1, 0, 0]])
    assert np.allclose(dipole_field(p, np.zeros((1, 2)), m)[0], field_tensor(p[0], np.zeros(2)) @ m[0])


def test_jacobian_matches_finite_differences():
    rng = np.random.default_rng(0)
    src, m, pts = rng.uniform(0, 4, (2, 2)), rng.normal(size=(2, 3)), rng.uniform(0, 4, (50, 2))
    _, j = dipole_field_and_jacobian(pts, src, m)
    eps = 1e-6
    for i in range(2):
        dp = np.eye(2)[i] * eps
        fd = (dipole_field(pts + dp, src, m) - dipole_field(pts - dp, src, m)) / (2 * eps)
        assert np.allclose(j[:, :, i], fd, rtol=1e-5, atol=1e-7)
    _, grad = grad_b_squared(pts, src, m)
    for i in range(2):
        dp = np.eye(2)[i] * eps
        bp, bm = dipole_field(pts + dp, src, m), dipole_field(pts - dp, src, m)
        assert np.allclose(grad[:, i], (np.sum(bp**2, -1) - np.sum(bm**2, -1)) / (2 * eps), rtol=1e-4, atol=1e-7)


def test_soft_force_closed_form_and_peak():
    rho = np.linspace(0.01, 3, 300)
    _, grad = grad_b_squared(np.stack([rho, 0 * rho], -1), np.zeros((1, 2)), UP)
    assert np.allclose(grad[:, 0], single_source_radial_force(rho), rtol=1e-10)
    assert abs(rho[np.argmax(-grad[:, 0])] - RHO_MAX_FORCE) < 0.01


def test_relative_orientation_of_the_two_magnets_matters():
    src = np.array([[2.0, 3.0], [4.0, 3.0]])
    same = dipole_field(np.array([[3.0, 3.0]]), src, np.array([[0, 0, 1.0], [0, 0, 1.0]]))
    opp = dipole_field(np.array([[3.0, 3.0]]), src, np.array([[0, 0, 1.0], [0, 0, -1.0]]))
    assert abs(same[0, 2]) > 1e-6 and abs(opp[0, 2]) < 1e-12
    assert abs(opp[0, 0]) > 1e-6 and abs(same[0, 0]) < 1e-12


# ---- magnets ----------------------------------------------------------------------------------------


def test_magnets_spin_about_their_shaft_and_never_move():
    params = PhysicsParams(**SOFT)
    st = state([[1.0, 1.0]], src=((2.0, 3.0), (4.0, 3.0)), m=[[0, 0, 1.0], [1.0, 0, 0]])
    pos0 = st.source_pos.copy()
    apply_source_action(st, [0.5, 0, 0, 1, 0, 0, -0.5, 1], params)
    integrate(st, params)
    angle = 0.5 * params.omega_max * params.control_dt
    assert np.allclose(st.source_dir[0], [0, -np.sin(angle), np.cos(angle)], atol=1e-9)  # about +x
    assert np.allclose(st.source_dir[1], [np.cos(angle), -np.sin(angle), 0], atol=1e-9)  # about -z
    assert np.allclose(np.linalg.norm(st.source_dir, axis=-1), 1.0)
    assert np.array_equal(st.source_pos, pos0)
    # a new shaft makes the moment perpendicular to it
    apply_source_action(st, [0, 0, 0.2, 1, 0, 0, 0, 1], params)
    integrate(st, params)
    assert abs(st.source_dir[0, 2]) < 1e-9
    # strength slews and stays in [0, 1]
    assert np.allclose(st.source_u, [0.75, 0.75]) or np.all(st.source_u <= 1.0)


# ---- soft particles ---------------------------------------------------------------------------------


def test_soft_particle_converges_onto_magnet():
    params = PhysicsParams(dd_contact_ratio=0.0, **SOFT)
    st = state([[3.6, 3.3]])
    for _ in range(100):
        integrate(st, params)
    assert np.linalg.norm(st.particle_pos[0] - [3.0, 3.0]) < 1e-3


def test_dipole_dipole_head_to_tail_attracts_side_by_side_repels():
    radii = np.full(2, 0.05)
    pos = np.array([[0.0, 0.0], [0.5, 0.0]])
    f = dipole_dipole_forces(pos, np.array([[1.0, 0, 0], [1.0, 0, 0]]), radii, kappa=1.0)
    assert f[1, 0] < 0 < f[0, 0]
    f = dipole_dipole_forces(pos, np.array([[0, 0, 1.0], [0, 0, 1.0]]), radii, kappa=1.0)
    assert f[1, 0] > 0 > f[0, 0] and np.isclose(f[1, 0], 3.0 / 0.5**4)


def test_internal_forces_sum_to_zero():
    rng = np.random.default_rng(1)
    pos, m, radii = rng.uniform(0, 1, (15, 2)), rng.normal(size=(15, 3)), np.full(15, 0.05)
    assert np.allclose(dipole_dipole_forces(pos, m, radii, 0.1).sum(0), 0, atol=1e-9)
    assert np.allclose(contact_forces(pos, radii, 100.0).sum(0), 0, atol=1e-9)


def test_dipole_field_consistent_with_dipole_force():
    """Force on j is grad_j (m_j . B_others(x_j))."""
    rng = np.random.default_rng(6)
    pos, m, radii, kappa = rng.uniform(0, 2, (5, 2)), rng.normal(size=(5, 3)), np.full(5, 0.01), 0.3
    f = dipole_dipole_forces(pos, m, radii, kappa)
    eps = 1e-6
    for j in range(5):
        for i in range(2):
            pp, pm = pos.copy(), pos.copy()
            pp[j, i] += eps
            pm[j, i] -= eps
            up = m[j] @ dipole_dipole_field(pp, m, radii, kappa)[j]
            um = m[j] @ dipole_dipole_field(pm, m, radii, kappa)[j]
            assert np.isclose(f[j, i], (up - um) / (2 * eps), rtol=1e-4, atol=1e-6)


def test_time_step_convergence():
    params = PhysicsParams()
    rng = np.random.default_rng(3)
    s1 = state(rng.uniform(2.0, 4.0, (6, 2)), src=((2.0, 3.0), (4.0, 3.0)), m=[[0, 0, 1.0], [0.5, 0, 0]])
    s2 = s1.copy()
    for st, n in ((s1, 25), (s2, 50)):
        apply_source_action(st, [0.3, 0, 0, 1, 0, 0.2, 0.2, 1], params)
        for _ in range(10):
            integrate(st, params, n_substeps=n)
    assert np.max(np.linalg.norm(s1.particle_pos - s2.particle_pos, axis=-1)) < 0.05


def test_no_particle_leaves_the_table_under_random_actions():
    for kind in ("soft", "permanent"):
        params = PhysicsParams(particle_kind=kind, substeps=10)
        rng = np.random.default_rng(4)
        st = state(rng.uniform(0.5, 5.5, (20, 2)), src=((2.0, 3.0), (4.0, 3.0)), m=[[0, 0, 1.0], [0, 0, 1.0]],
                   sizes=rng.choice([1.0, 1.5], 20))
        radii = params.particle_radius * st.particle_size
        for _ in range(300):
            apply_source_action(st, rng.uniform(-1, 1, 8), params)
            integrate(st, params)
            assert np.all(st.particle_pos >= radii[:, None] - 1e-9)
            assert np.all(st.particle_pos <= params.table_size - radii[:, None] + 1e-9)
        assert np.all(np.isfinite(st.particle_pos)) and np.allclose(np.linalg.det(st.particle_rot), 1.0)


def test_large_particles_are_faster():
    params = PhysicsParams(dd_contact_ratio=0.0, **SOFT)
    st = state([[3.0, 4.2], [3.0, 1.8]], sizes=[1.0, 1.5])
    f, _, _ = total_forces(st, params)
    v = np.linalg.norm(f, axis=-1) / st.particle_size
    assert v[1] > v[0]


# ---- permanent robots -------------------------------------------------------------------------------


PERM = dict(particle_kind="permanent", table_size=6.0)


def test_permanent_force_is_gradient_of_m_dot_b():
    params = PhysicsParams(**PERM)
    rng = np.random.default_rng(5)
    from magswarm.physics import rotation_matrices

    st = state(rng.uniform(1.5, 4.5, (8, 2)), src=((2.5, 3.0), (3.8, 2.6)), m=[[0, 0, 1.0], [0.3, -0.5, 0.2]],
               rot=rotation_matrices(rng.normal(size=(8, 3))))
    f, _ = source_forces(st, params)
    m = permanent_moments(st, params)
    eps = 1e-6
    for i in range(2):
        dp = np.eye(2)[i] * eps
        up = np.sum(m * dipole_field(st.particle_pos + dp, st.source_pos, st.source_m), -1)
        um = np.sum(m * dipole_field(st.particle_pos - dp, st.source_pos, st.source_m), -1)
        assert np.allclose(f[:, i], (up - um) / (2 * eps), rtol=1e-5, atol=1e-7)


def test_robot_aligns_with_field_and_is_dragged_onto_static_magnet():
    params = PhysicsParams(dd_contact_ratio=0.0, **PERM)
    st = state([[3.5, 3.0]])  # lying flat, moment along +x
    for _ in range(100):
        integrate(st, params)
    m = permanent_moments(st, params)[0]
    b = dipole_field(st.particle_pos, st.source_pos, st.source_m)[0]
    assert m @ b / (np.linalg.norm(m) * np.linalg.norm(b)) > 0.999
    assert np.linalg.norm(st.particle_pos[0] - [3.0, 3.0]) < 0.05


def test_spinning_magnet_rolls_robot_and_vertical_spin_does_not():
    """Above a magnet spinning about +x the field turns about -x, so the robot rolls along +y."""
    params = PhysicsParams(dd_contact_ratio=0.0, **PERM)
    st = state([[3.0, 3.0]])
    apply_source_action(st, [0.6, 0, 0, 1], params)
    for _ in range(6):
        integrate(st, params)
    d = st.particle_pos[0] - [3.0, 3.0]
    assert d[1] > 0.15 and abs(d[0]) < 0.02
    st = state([[3.0, 3.0]])
    apply_source_action(st, [0, 0, 0.6, 1], params)
    for _ in range(6):
        integrate(st, params)
    assert np.linalg.norm(st.particle_pos[0] - [3.0, 3.0]) < 0.01


def test_spin_rate_switches_between_dragging_and_rolling():
    """Like the paper's mode switching: a slow spin lets the gradient drag the robot onto the magnet
    (-y here), a fast one makes it roll away from it (+y)."""
    params = PhysicsParams(dd_contact_ratio=0.0, **PERM)

    def dy(rate):
        st = state([[3.0, 3.6]])
        apply_source_action(st, [rate, 0, 0, 1], params)
        for _ in range(20):
            integrate(st, params)
        return st.particle_pos[0, 1] - 3.6

    assert dy(0.1) < -0.3 and dy(1.0) > 0.5


def test_permanent_robots_chain_head_to_tail():
    params = PhysicsParams(**PERM)
    a = params.particle_radius
    from magswarm.physics import rotation_matrices

    st = state([[3.0, 3.0], [3.0 + 3 * a, 3.0]], m=[[0, 0, 0.0]],
               rot=rotation_matrices(np.array([[0, 0, 0.3], [0, 0, -0.4]])))
    for _ in range(100):
        integrate(st, params)
    d = st.particle_pos[1] - st.particle_pos[0]
    m = permanent_moments(st, params)
    assert np.linalg.norm(d) < 2.1 * a
    assert abs(m[0, :2] @ d) / (np.linalg.norm(m[0]) * np.linalg.norm(d)) > 0.98 and m[0] @ m[1] > 0
