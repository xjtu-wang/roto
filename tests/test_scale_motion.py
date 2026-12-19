"""Whole-motion objective Jacobians, including the added inter-frame velocity rows."""
import numpy as np
import pytest

import conftest
from roto import kin, load_robot
from roto.quality.source import file_hash, read
from roto.scale.motion import COSTS, MotionSolver
from roto.scale.soft import SoftSolver
from roto.scale.targets import construct


@pytest.mark.parametrize("mode", ["motion", "body", "body-no-body", "axis", "prior", "guard"])
def test_motion_derivative(tmp_path, mode):
    bvh = conftest.write_fixture_bvh(tmp_path / "clip.bvh")
    r = load_robot("unitree_g1")
    row = dict(dataset="boneseed", path=bvh.name, sha256=file_hash(bvh), id="test", scene="flat")
    m = read(row, tmp_path, r, rig=conftest.RIG, realtime_fps=30.)
    target = construct(m, r)["team"]
    settings = COSTS[mode]
    b = SoftSolver(r, target, settings.tracking, human=m)
    q = np.tile(r.bind_qpos, (len(m.time), 1))
    q[:, 2] = .8
    q[:, 22] = np.linspace(.25, .35, len(q))
    seed = q.copy()
    seed[:, 22] += .5
    a = MotionSolver(r, target, settings, human=m, seed=seed)
    if settings.branch:
        assert np.all((a.trust >= 0.) & (a.trust <= 1.))
        assert np.max(a.trust[:, 15]) > 0.
        np.testing.assert_array_equal(a.trust[:, 12:15], 0.)
    rng = np.random.default_rng(4)
    dq = rng.normal(size=(len(q), a.nv))
    left, _, terms = a.assemble(q, .1)
    right, _, base = b.assemble(q, .1)
    assert terms.f > base.f

    def directional(stages):
        value = sum(s.g @ step for s, step in zip(stages, dq))
        for i, stage in enumerate(stages[:-1]):
            if stage.con_C is not None:
                value -= stage.con_grad @ (stage.con_C @ dq[i] + stage.con_D @ dq[i + 1])
        return value

    def extra(h):
        pose = kin.integrate(a.model, q, dq, h)
        return a.evaluate(pose).f - b.evaluate(pose).f

    predicted = directional(left) - directional(right)
    np.testing.assert_allclose((extra(1e-6) - extra(-1e-6)) / 2e-6, predicted, rtol=1e-6, atol=1e-6)
