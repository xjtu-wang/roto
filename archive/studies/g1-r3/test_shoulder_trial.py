from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from roto import kin, load_robot
from roto.g1.shoulder_trial import WeakAxis, axes, measure


def fixture():
    robot = load_robot("unitree_g1")
    model = kin.load_model(robot.model_path)
    q = np.repeat(robot.bind_qpos[None, :], 70, axis=0)
    q[:, 22:25] = [-1.05, 1.85, -1.05]
    q[:, 29:32] = [-1.05, -1.85, 1.05]
    return model, q


def test_frozen_weak_direction_and_articulated_fk():
    model, q = fixture()
    delta = np.linspace(0., 2.1, len(q))
    for j in (22, 24, 29):
        q[:, j] += delta
    q[:, 31] -= delta
    result = measure(model, q, [(0, 2, 60)])
    assert all(1. >= x["fraction"] > .999 for x in result)
    dots, ids, v = axes(model, q)
    d = mujoco.MjData(model)
    for t in (0, 13, 50):
        kin.forward(model, d, q[t])
        for s in range(2):
            i, j = model.dof_jntid[v[s]]
            assert np.isclose(d.xaxis[i]@d.xaxis[j], dots[t, s])
    weak = WeakAxis(model, q, 120, [0], .4)
    assert weak.apply(q, None) > 100.
    q[:, 24] *= -1
    assert weak.apply(q, None) < 1.e-20
    assert np.array_equal(ids, [[22, 24], [29, 31]])


def test_interval_gradient_and_gn():
    model, q = fixture()
    rng = np.random.default_rng(144)
    q[:, 7:] += rng.normal(0., .1, (len(q), 29))
    test = WeakAxis(model, q, 120., [0, 1], .8)
    stages = [SimpleNamespace(con_C=None) for _ in range(len(q)-1)]
    v = rng.normal(size=(len(q), model.nv))
    v[:, :6] = 0.
    step = np.zeros_like(q)
    step[:, 7:] = v[:, 6:]
    initial = test.apply(q, stages)
    grad, curvature = 0., 0.
    for t, stage in enumerate(stages):
        d = stage.con_C @ v[t] + stage.con_D @ v[t+1]
        grad -= stage.con_grad@d
        curvature += stage.con_curv@(d*d)
    for eps in (-.1, .01):
        expected = initial+eps*grad+.5*eps**2*curvature
        assert test.apply(q+eps*step, None) == pytest.approx(expected, rel=1.e-12)
    with pytest.raises(ValueError):
        WeakAxis(model, q, 120, [], 1.)
    with pytest.raises(ValueError):
        WeakAxis(model, q, 120, [0], -1.)
