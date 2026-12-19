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


def reference(model, pose, mapping, t, knee, segment, *, bind=None):
    """Direct MuJoCo body readout, independent left and right residuals, no matrix from the solver."""
    d = mujoco.MjData(model)
    d.qpos[:] = pose
    mujoco.mj_forward(model, d)
    out = []
    for i, side in enumerate(("left", "right")):
        a, b, c = [d.body(side+"_"+part+"_link").xpos.copy() for part in ("hip_pitch", "knee", "ankle_roll")]
        x, y, z = mapping.xyz[t, [1+i, 4+i, 7+i]]
        first, second = y-x, z-y
        if bind is not None:
            first *= bind[i, 0]/np.linalg.norm(first)
            second *= bind[i, 1]/np.linalg.norm(second)
        out.extend((np.sqrt(knee)*(b-y), np.sqrt(segment)*((b-a)-first), np.sqrt(segment)*((c-b)-second)))
    return np.concatenate(out)


def bind_lengths(robot, model):
    d = mujoco.MjData(model)
    d.qpos[:] = robot.bind_qpos
    mujoco.mj_forward(model, d)
    points = [[d.body(side+"_"+name+"_link").xpos for name in ("hip_pitch", "knee", "ankle_roll")]
              for side in ("left", "right")]
    return np.linalg.norm(np.diff(points, axis=1), axis=-1)


@pytest.mark.parametrize("knee,segment,robot_lengths,mismatch_m", [
    (1110., 0., False, 0.), (0., 370., False, 0.), (1110., 370., False, 0.),
    (1110., 370., False, .03), (0., 370., True, 0.), (1110., 370., True, .03)])
def test_full_mujoco_tangent_gradient_and_gauss_newton(scene, knee, segment, robot_lengths, mismatch_m):
    robot, model, q, mapping = scene
    if robot_lengths or mismatch_m:
        xyz = mapping.xyz.copy()
        xyz[:, 7:9] -= .17*(xyz[:, 7:9]-xyz[:, 4:6])
        mapping = replace(mapping, xyz=xyz)
    loss = Leg(model, mapping, knee=knee, segment=segment, robot_lengths=robot_lengths, mismatch_m=mismatch_m)
    bind = bind_lengths(robot, model)
    if mismatch_m:
        lengths = []
        for a, b, c in ((1, 4, 7), (2, 5, 8)):
            for frame in mapping.xyz:
                lengths.append(np.linalg.norm(frame[c]-frame[b])+np.linalg.norm(frame[b]-frame[a]))
        gap = np.median(lengths)-bind.sum(axis=1).mean()
        segment /= 1.+(gap/mismatch_m)**2
    t, pose = 3, q[6]
    exact = evaluate(model, loss, pose, t)
    no_jac = evaluate(model, loss, pose, t, jac=False)
    assert no_jac.point == pytest.approx(exact.point)
    assert not hasattr(no_jac, "bj")

    def residual(p):
        return reference(model, p, mapping, t, knee, segment, bind=bind if robot_lengths else None)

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


@pytest.mark.parametrize("delta", [-.043, .043])
def test_reconstruct_direction_and_weight_by_original_mismatch_independently(scene, delta):
    robot, model, _, mapping = scene
    bind = np.tile(robot.bind_qpos, (9, 1))
    exact = known(robot, bind)
    xyz = exact.xyz.copy()
    shin = xyz[:, 7:9]-xyz[:, 4:6]
    xyz[:, 7:9] += delta*shin/np.linalg.norm(shin, axis=-1, keepdims=True)
    xyz[0, 7] += np.array([.8, .3, .2])  # a single noisy marker must not dominate the median
    goal = replace(mapping, xyz=xyz, info={"scale": 123.})
    saved = xyz.copy()
    pose = bind[4]
    for rebuild in (False, True):
        terms = Leg(model, goal, segment=400., robot_lengths=rebuild, mismatch_m=.043)
        base = Leg(model, goal, segment=400., robot_lengths=rebuild)
        assert terms.segment_scale == pytest.approx(.5)
        assert base.segment_scale == 1.
        assert evaluate(model, terms, pose, 4).point == pytest.approx(0. if rebuild else .5*400.*delta**2)
        # A pose with different segment directions still has half cost, gradient and curvature.
        bent = pose.copy()
        bent[[10, 16]] = [.6, .3]
        a, b = (evaluate(model, item, bent, 4) for item in (terms, base))
        assert a.point == pytest.approx(b.point/2.) and a.point > 0.
        np.testing.assert_allclose(a.g, b.g/2., atol=1.e-10)
        np.testing.assert_allclose(a.H, b.H/2., atol=1.e-10)
        np.testing.assert_array_equal(terms.target, saved[:, [1, 2, 4, 5, 7, 8]])
    np.testing.assert_array_equal(goal.xyz, saved)


def test_optional_length_controls_preserve_absolute_knees_and_reject_invalid_inputs(scene):
    _, model, q, mapping = scene
    options = dict(robot_lengths=True, mismatch_m=.021)
    base = evaluate(model, Leg(model, mapping, knee=150.), q[0], 3)
    controlled = evaluate(model, Leg(model, mapping, knee=150., **options), q[0], 3)
    assert base.point == controlled.point
    np.testing.assert_array_equal(base.g, controlled.g)
    np.testing.assert_array_equal(base.H, controlled.H)
    for bad in (-1., np.inf, np.nan):
        with pytest.raises(ValueError):
            Leg(model, mapping, segment=4., mismatch_m=bad)
    with pytest.raises(ValueError):
        Leg(model, mapping, segment=4., robot_lengths="False")
    xyz = mapping.xyz.copy()
    xyz[2, 4] = xyz[2, 1]
    collapsed = replace(mapping, xyz=xyz)
    with pytest.raises(ValueError, match="zero-length"):
        Leg(model, collapsed, segment=1., **options)
    # Without a direction request, no normalization is needed.
    assert np.isfinite(evaluate(model, Leg(model, collapsed, segment=1., mismatch_m=.02), q[0], 2).point)


def test_optional_weight_matches_each_mappings_scale_and_leg_metadata(scene):
    robot, model, _, mapping = scene
    human = replace(mapping.motion, meta=dict(mapping.motion.meta, binding="soma-skin"))
    for plan in construct(human, robot).values():
        info = plan.info
        gap = info["scale"]*info["human_leg_m"]-info["g1_leg_m"]
        for flag in (False, True):
            loss = Leg(model, plan, segment=400., robot_lengths=flag, mismatch_m=.03)
            assert loss.segment_scale == pytest.approx(1./(1.+(gap/.03)**2))
