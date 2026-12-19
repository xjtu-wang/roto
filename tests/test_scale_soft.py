"""The SQP merit and derivatives agree even inside the soft endpoint region."""
import numpy as np
import pytest

import conftest
from roto import kin, load_robot
from roto.quality.source import file_hash, read
from roto.retarget import Solver, SqpConfig, problem_from_source
from roto.scale.soft import SoftSolver, Weights, radial
from roto.scale.targets import construct


def test_radial_gradient_and_hessian():
    e = np.array([[0., .01, .002], [.15, .04, .01], [0., 0., 0.]])
    cost = lambda a: radial(a, np.array([1., 3., 2.]), .01, .08)  # noqa: E731
    _, lam, slope = cost(e)
    assert .5 < lam[0] < .6 and 2.9 < lam[1] < 3 and lam[2] == pytest.approx(.16)
    np.testing.assert_allclose(cost(np.zeros_like(e))[0], 0.)
    d = np.arange(9).reshape(e.shape) / 9.
    dx = d * 1e-7
    a, b = cost(e + dx), cost(e - dx)
    g = ((e + dx) * a[1][:, None] - (e - dx) * b[1][:, None]) / 2e-7
    np.testing.assert_allclose((a[0] - b[0]) / 2e-7, np.sum(lam[:, None] * e * d), atol=1e-8)
    np.testing.assert_allclose(g, d * lam[:, None] + (slope[:, None] * e * d).sum(1)[:, None] * e, atol=1e-8)
    with pytest.raises(ValueError):
        Weights(-1., 0.)


def test_frame_merit_and_directional_derivative(tmp_path):
    bvh = conftest.write_fixture_bvh(tmp_path / "clip.bvh")
    r = load_robot("unitree_g1")
    row = dict(dataset="boneseed", path=bvh.name, sha256=file_hash(bvh), id="test", scene="flat")
    m = read(row, tmp_path, r, rig=conftest.RIG, realtime_fps=30.)
    target = construct(m, r)["team"]
    plain = Solver(problem_from_source(target.motion.source, r), SqpConfig())
    s = SoftSolver(r, target, Weights(8000, 12000, stance_xy=1100., stance_z=8400.), human=m)
    q = r.bind_qpos.copy()
    q[2] = .79
    fr, baseline = s.frame(2, q, True), plain.frame(2, q, True)
    assert fr.point > baseline.point
    assert np.linalg.eigvalsh(fr.H).min() > -1e-8
    dx = np.random.default_rng(117).normal(size=(1, s.nv))

    def cost(h):
        p = kin.integrate(s.model, q[None], dx, h)[0]
        a = s.frame(2, p, False)
        return a.point + a.normal

    np.testing.assert_allclose((cost(1e-6) - cost(-1e-6)) / 2e-6, fr.g @ dx[0], rtol=1e-7, atol=1e-8)


def test_centered_solver_removes_only_translation(tmp_path):
    from roto.scale.soft import CenteredSolver
    path = conftest.write_fixture_bvh(tmp_path / "clip.bvh")
    r = load_robot("unitree_g1")
    record = dict(dataset="boneseed", path=path.name, sha256=file_hash(path), id="test", scene="flat")
    human = read(record, tmp_path, r, rig=conftest.RIG, realtime_fps=30.)
    team = construct(human, r)["team"]
    a = SoftSolver(r, team, Weights(12000., 24000.))
    b = CenteredSolver(r, team, Weights(12000., 24000.))
    q = r.bind_qpos.copy()
    q[2] = .8
    f, g = a.frame(0, q, True), b.frame(0, q, True)
    assert f.normal == g.normal and np.array_equal(f.J_s, g.J_s)
    np.testing.assert_array_equal(f.dist, g.dist)
    np.testing.assert_array_equal(f.gp.d, g.gp.d)
    reductions = np.zeros(1 + a.nv + a.nv**2)
    weights = np.zeros(len(a.body_names))
    weights[a.wmask] = a.w_slot
    for body in a.end_bodies:
        idx = a.slot_bid == body
        w = weights[idx]
        err, J = f.p_s[idx] - a.targets[0, idx], f.J_s[idx]
        for sign in [1., -1.]:
            e2, j2 = err.reshape(-1), J.reshape(-1, a.nv)
            c = sign * np.repeat(w, 3)
            reductions += np.r_[.5 * (c @ (e2*e2)), j2.T @ (c*e2), (j2.T @ (c[:, None]*j2)).ravel()]
            err = err - np.average(err, axis=0, weights=w)
            J = J - np.average(J, axis=0, weights=w)
    np.testing.assert_allclose(np.r_[f.point-g.point, f.g-g.g, (f.H-g.H).ravel()], reductions, atol=1e-9)
    assert np.linalg.eigvalsh(g.H).min() > -1e-7


def test_whole_anchor_invariant_but_relative_wrist_motion_visible(tmp_path):
    from roto.scale.soft import CenteredSolver
    from roto.scale.targets import KEYS, segment_id
    path = conftest.write_fixture_bvh(tmp_path / "clip.bvh")
    r = load_robot("unitree_g1")
    record = dict(dataset="boneseed", path=path.name, sha256=file_hash(path), id="test", scene="flat")
    human = read(record, tmp_path, r, rig=conftest.RIG, realtime_fps=120.)
    team = construct(human, r)["team"]
    sv = CenteredSolver(r, team, Weights(12000., 24000.), by_anchor=True)
    q = r.bind_qpos.copy()
    q[2] = .78
    q[22:25] = [.3, .45, -.4]
    original = sv.frame(4, q, True)
    ids = np.asarray([segment_id(b) for b in sv.body_names])
    sv.targets = sv.targets.astype(float, copy=True)
    for k, delta in zip(KEYS, np.random.default_rng(54).normal(size=(4, 3))):
        sv.targets[4, ids == k] += delta
    shifted = sv.frame(4, q, True)
    for a in ("point", "g", "H", "normal"):
        np.testing.assert_allclose(getattr(original, a), getattr(shifted, a), rtol=0., atol=1e-8)
    sv.targets[4, sv.slot_bid == sv.end_bodies[0], 0] += .1
    assert abs(sv.frame(4, q, True).point - original.point) > 1.e-4


def test_shoulder_normals_and_clearance_are_separable(tmp_path):
    path = conftest.write_fixture_bvh(tmp_path / "clip.bvh")
    r = load_robot("unitree_g1")
    row = dict(dataset="boneseed", path=path.name, sha256=file_hash(path), id="test", scene="flat")
    m = read(row, tmp_path, r, rig=conftest.RIG, realtime_fps=120.)
    target = construct(m, r)["team"]
    q = r.bind_qpos.copy()
    q[2] = .78
    q[22:25] = [.2, .5, -.4]
    a = SoftSolver(r, target, Weights(12000., 24000.))
    b = SoftSolver(r, target, Weights(12000., 24000.))
    c = SoftSolver(r, target, Weights(12000., 24000.))
    b.surface_balance(.002, .15)
    c.surface_balance(.010, 0.)
    np.testing.assert_allclose(np.minimum(a.margin, .002), b.margin)
    np.testing.assert_array_equal(a.coll.body_pairs, b.coll.body_pairs)
    assert a.cfg == b.cfg == c.cfg
    fa, fb, fc = [sv.frame(3, q, True) for sv in (a, b, c)]
    assert fa.normal > fb.normal > fc.normal and fa.point == fb.point == fc.point
    for name in ("normal", "g", "H"):
        expected = .15 * getattr(fa, name) + .85 * getattr(fc, name)
        np.testing.assert_allclose(getattr(fb, name), expected, atol=1e-9)
    np.testing.assert_allclose(a.margin, c.margin)
    with pytest.raises(ValueError):
        a.surface_balance(-.001, .5)
