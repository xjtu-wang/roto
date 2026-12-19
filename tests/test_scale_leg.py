"""Independent G1 FK checks for mapped knee coordinates and signed leg-vector residuals."""
from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto import kin, load_robot
from roto.scale.counterfactual import known
from roto.scale.leg import Leg
from roto.scale.targets import construct


@pytest.fixture(scope="module")
def scene():
    robot = load_robot("unitree_g1")
    model = kin.load_model(robot.model_path)
    poses = np.tile(robot.bind_qpos, (9, 1))
    poses[:, 2] = .80
    poses[:, 7:19] = np.random.default_rng(185).uniform(-.14, .14, (9, 12))
    poses[:, 10] = np.linspace(.85, -.03, 9)
    poses[:, 16] = np.linspace(.01, .65, 9)
    poses[:, 3:7] = Rotation.from_rotvec(np.linspace([.15, .10, -1.], [-.13, .18, .7], 9)).as_quat(scalar_first=True)
    mapping = known(robot, poses)
    return robot, model, poses, mapping


def evaluate(model, loss, pose, t, *, jac=True):
    d = mujoco.MjData(model)
    kin.forward(model, d, pose)
    fr = SimpleNamespace(point=0.)
    if jac:
        fr.bj = kin.body_jacobians(model, d)
        fr.g, fr.H = np.zeros(model.nv), np.zeros((model.nv, model.nv))
    loss.apply(t, d, fr, jac)
    return fr


def reference(model, pose, mapping, t, knee, segment):
    """Direct MuJoCo body readout, independent left and right residuals, no matrix from the solver."""
    d = mujoco.MjData(model)
    d.qpos[:] = pose
    mujoco.mj_forward(model, d)
    out = []
    for i, side in enumerate(("left", "right")):
        a, b, c = [d.body(side+"_"+part+"_link").xpos.copy() for part in ("hip_pitch", "knee", "ankle_roll")]
        x, y, z = mapping.xyz[t, [1+i, 4+i, 7+i]]
        out.extend((np.sqrt(knee)*(b-y), np.sqrt(segment)*((b-a)-(y-x)), np.sqrt(segment)*((c-b)-(z-y))))
    return np.concatenate(out)


@pytest.mark.parametrize("knee,segment", [(1110., 0.), (0., 370.), (1110., 370.)])
def test_full_mujoco_tangent_gradient_and_gauss_newton(scene, knee, segment):
    _, model, q, mapping = scene
    loss = Leg(model, mapping, knee=knee, segment=segment)
    t, pose = 3, q[6]
    exact = evaluate(model, loss, pose, t)
    no_jac = evaluate(model, loss, pose, t, jac=False)
    assert no_jac.point == pytest.approx(exact.point)
    assert not hasattr(no_jac, "bj")

    def residual(p):
        return reference(model, p, mapping, t, knee, segment)

    e = residual(pose)
    eps = 1.e-6
    jac = []
    for v in np.eye(model.nv):
        a, b = pose.copy(), pose.copy()
        mujoco.mj_integratePos(model, a, v, eps)
        mujoco.mj_integratePos(model, b, v, -eps)
        jac.append((residual(a)-residual(b))/(2.*eps))
    jac = np.array(jac).T
    assert exact.point == pytest.approx(.5*(e @ e))
    np.testing.assert_allclose(exact.g, jac.T @ e, atol=2.e-7, rtol=1.e-7)
    np.testing.assert_allclose(exact.H, jac.T @ jac, atol=1.e-6, rtol=1.e-7)
    assert np.linalg.eigvalsh(exact.H).min() > -1.e-8


def test_independent_weights_preserve_additive_frame_terms_and_translation(scene):
    _, model, q, mapping = scene
    t = 2
    moved = q[t].copy()
    moved[:3] += [.02, .07, -.13]
    absolute = Leg(model, mapping, knee=150.)
    vectors = Leg(model, mapping, segment=400.)
    combined = Leg(model, mapping, knee=150., segment=400.)
    assert evaluate(model, vectors, moved, t).point < 1.e-24
    assert evaluate(model, absolute, moved, t).point == pytest.approx(150.*(.02**2+.07**2+.13**2))
    for pose in (q[0], moved):
        a, b, both = (evaluate(model, k, pose, t) for k in (absolute, vectors, combined))
        assert both.point == pytest.approx(a.point+b.point)
        np.testing.assert_allclose(both.g, a.g+b.g, atol=1.e-11)
        np.testing.assert_allclose(both.H, a.H+b.H, atol=1.e-11)
        np.testing.assert_allclose(b.H[:3], 0., atol=1.e-12)
    original = SimpleNamespace(point=7.)
    Leg(model, mapping).apply(t, None, original, True)
    assert vars(original) == dict(point=7.)


@pytest.mark.parametrize("side", (0, 1))
def test_one_mapped_knee_affects_both_adjacent_segments_only_on_that_side(scene, side):
    _, model, q, mapping = scene
    t = 5
    target = mapping.xyz.copy()
    target[t, 4+side] += [.010, -.015, .025]
    changed = replace(mapping, xyz=target)
    loss = Leg(model, changed, knee=400., segment=200.)
    assert evaluate(model, loss, q[t-1], t-1).point == pytest.approx(0.)
    result = evaluate(model, loss, q[t], t)
    assert result.point == pytest.approx(.5*(400.+2*200.)*(.010**2+.015**2+.025**2))
    other = 6+6*(1-side)
    np.testing.assert_allclose(result.g[other:other+6], 0., atol=1.e-10)
    assert np.linalg.norm(result.g[6+6*side:12+6*side]) > .1
    assert evaluate(model, Leg(model, mapping, knee=400., segment=200.), q[t], t).point == pytest.approx(0.)


def test_three_actual_mappings_and_nonunit_segment_lengths(scene):
    robot, model, q, mapping = scene
    human = replace(mapping.motion, meta=dict(mapping.motion.meta, binding="soma-skin"))
    goals = construct(human, robot)
    costs = []
    for goal in goals.values():
        loss = Leg(model, goal, knee=800., segment=1300.)
        e = reference(model, q[1], goal, 1, 800., 1300.)
        costs.append(evaluate(model, loss, q[1], 1).point)
        assert costs[-1] == pytest.approx(.5*(e @ e))
    assert max(costs)-min(costs) > .1
    # Stretch a shin along its original direction. A normalized-direction-only loss would miss this.
    target = mapping.xyz.copy()
    target[:, 7] += .1*(target[:, 7]-target[:, 4])
    changed = replace(mapping, xyz=target)
    assert evaluate(model, Leg(model, changed, segment=100.), q[0], 0).point > .01
    assert evaluate(model, Leg(model, changed, knee=100.), q[0], 0).point < 1.e-20


def test_reject_nonfinite_or_negative_precision_and_target(scene):
    _, model, _, mapping = scene
    for key in ("knee", "segment"):
        for w in (-1., np.inf, np.nan):
            with pytest.raises(ValueError):
                Leg(model, mapping, **{key: w})
    xyz = mapping.xyz.copy()
    xyz[0, 4] = np.nan
    with pytest.raises(ValueError):
        Leg(model, replace(mapping, xyz=xyz), knee=10.)
    for bad in (xyz[:0], xyz[:, :8], xyz[:, :, :2], xyz[0]):
        with pytest.raises(ValueError):
            Leg(model, replace(mapping, xyz=bad), segment=10.)
