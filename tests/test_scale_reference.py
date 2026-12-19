"""Small systems for the document-inspired hierarchy and trajectory smoother."""
from dataclasses import replace

import numpy as np
import pytest

import conftest
from roto import kin, load_robot
from roto.quality.source import file_hash, read
from roto.scale.reference import Hierarchy, Settings, banded_step
from roto.scale.targets import construct


def test_banded_matches_dense_with_free_base():
    rng = np.random.default_rng(4)
    n, d = 8, 10
    x, g = rng.normal(size=(n, d, d)), rng.normal(size=(n, d))
    H = x.transpose(0, 2, 1) @ x
    h = rng.normal(size=(n, d-6))
    k, mu = 556., .37
    actual = banded_step(H, g, h, k, mu)
    A = np.zeros((n*d, n*d))
    for t in range(n):
        A[t*d:(t+1)*d, t*d:(t+1)*d] = H[t]
    B = np.kron(np.diff(np.eye(n), 2, axis=0), np.eye(d)[6:])
    ref = np.linalg.solve(A + mu * np.eye(n*d) + k * B.T @ B, -g.ravel() - k * B.T @ np.diff(h, 2, axis=0).ravel())
    np.testing.assert_allclose(actual.ravel(), ref, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("scale", ["team", "r3", "native"])
def test_priorities_and_smoother(tmp_path, scale):
    bvh = conftest.write_fixture_bvh(tmp_path / "a.bvh")
    r = load_robot("unitree_g1")
    row = dict(dataset="boneseed", path=bvh.name, sha256=file_hash(bvh), id="test", scene="flat")
    m = read(row, tmp_path, r, rig=conftest.RIG, realtime_fps=120.)
    s = m.source
    cut = slice(0, 8)
    m = replace(m, joints=m.joints[cut], frames=m.frames[cut], source_frame=m.source_frame[cut],
                source=replace(s, targets=s.targets[cut], normal_targets=s.normal_targets[cut],
                               heel=s.heel[cut], toe=s.toe[cut]))
    solver = Hierarchy(r, construct(m, r)[scale], Settings(starts=2, first_iters=4, arm_iters=1, iterations=4))
    q, first = solver.start()
    assert first["qps"] > 3 * len(q)
    sv = solver.sv
    direction = np.random.default_rng(1).normal(size=(1, sv.nv))
    f = sv.frame(0, q[0], True)
    e, J = solver.tasks(0, f, True)

    def err(h):
        p = kin.integrate(sv.model, q[:1], direction, h)[0]
        return solver.tasks(0, sv.frame(0, p, False), True)[0]

    np.testing.assert_allclose(e, err(0.))
    np.testing.assert_allclose(J @ direction[0], (err(1e-6)-err(-1e-6))/2e-6, rtol=1e-6, atol=1e-7)
    y, log = solver.refine(q)
    assert solver.objective(y, False)[0] <= log[0]["before"]
    assert np.isfinite(y).all()
