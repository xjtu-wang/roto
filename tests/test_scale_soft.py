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
