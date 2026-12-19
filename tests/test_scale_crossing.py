"""Signed forearm order against geometrically valid, mirrored G1 poses."""
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto import kin, load_robot
from roto.quality.evidence import Evidence, Policy
from roto.quality.replay import Geometry
from roto.scale.counterfactual import known
from roto.scale.crossing import Crossing, _sides
from roto.scale.local import body_poses
from roto.scale.overlap import project


@pytest.fixture(scope="module")
def rig():
    robot = load_robot("unitree_g1")
    geo = Geometry(robot)
    left = robot.bind_qpos.copy()
    left[2] = .796
    left[22:26] = [-1.374, -.103, -.687, .782]
    left[29:33] = [-1.064, .015, .709, -.312]
    right = left.copy()
    for a, b in ((22, 29), (29, 22)):
        right[a:a+7] = left[b:b+7]*[1., -1., -1., 1., -1., 1., -1.]
    for q in left, right:
        assert min(geo.forward(q)[:2]) > 0.
        assert all(v.max(initial=0.) == 0. for v in geo.limits(q[None], np.zeros((1, geo.model.nv))).values())
    return robot, geo.model, left, right


def evidence(robot, pose):
    return Evidence(known(robot, np.tile(pose, (41, 1)), 60).motion, robot, Policy())


def evaluate(loss, model, pose, *, t=20, jac=True):
    d = mujoco.MjData(model)
    kin.forward(model, d, pose)
    fr = SimpleNamespace(point=0.)
    if jac:
        fr.bj = kin.body_jacobians(model, d)
        fr.g = np.zeros(model.nv)
        fr.H = np.zeros((model.nv, model.nv))
    loss.apply(t, d, fr, jac)
    return fr


@pytest.mark.parametrize("sign", [1, -1])
def test_true_order_mirror_and_world_transform(rig, sign):
    robot, m, left, right = rig
    truth, wrong = (left, right) if sign == 1 else (right, left)
    src = evidence(robot, truth)
    assert src.order == [(1, 39, sign)]
    assert sign*src.depth[20] == pytest.approx(.09313, abs=1.e-5)
    loss = Crossing(m, src, 2000.)
    assert evaluate(loss, m, truth).point == 0.
    opposite = evaluate(loss, m, wrong)
    assert opposite.point > 1.
    assert evaluate(loss, m, wrong, t=0).point == evaluate(loss, m, wrong, t=40).point == 0.
    assert 0. < evaluate(loss, m, wrong, t=1).point < opposite.point
    turned = wrong.copy()
    turned[:3] = [12., -7., 1.]
    turned[3:7] = Rotation.from_rotvec([-.25, .42, 2.4]).as_quat(scalar_first=True)
    transformed = evaluate(loss, m, turned)
    assert transformed.point == pytest.approx(opposite.point, abs=1.e-10)
    np.testing.assert_allclose(transformed.g, opposite.g, atol=1.e-9)
    np.testing.assert_allclose(transformed.g[:6], 0., atol=1.e-10)
    assert np.linalg.norm(opposite.g) > .1


def test_analytic_directional_derivative_and_psd(rig):
    robot, m, left, right = rig
    loss = Crossing(m, evidence(robot, left), 2000.)
    rng = np.random.default_rng(812)
    for pose in right, robot.bind_qpos:
        x = pose.copy()
        x[19:22] = [.24, -.17, .15]  # separate anatomical chest axes from the torso link
        x[3:7] = Rotation.from_rotvec([.6, -.24, -.1]).as_quat(scalar_first=True)
        fr = evaluate(loss, m, x)
        assert fr.point > 0. and fr.point == evaluate(loss, m, x, jac=False).point
        np.testing.assert_allclose(fr.H, fr.H.T, atol=1.e-12)
        assert np.linalg.eigvalsh(fr.H)[0] > -1.e-10
        for _ in range(5):
            step = rng.normal(size=(1, m.nv))
            def energy(h):
                q = kin.integrate(m, x[None], step, h)[0]
                return evaluate(loss, m, q, jac=False).point
            fd = (energy(1.e-6)-energy(-1.e-6))/2.e-6
            np.testing.assert_allclose(fd, fr.g @ step[0], atol=1.e-6, rtol=1.e-7)
        assert energy(0.) > 0.
        step = -fr.g[None]/np.linalg.norm(fr.g)
        assert energy(.001) < fr.point


def test_projected_gap_and_separation_are_protected_independently(rig):
    robot, m, left, _ = rig
    loss = Crossing(m, evidence(robot, left), 1000.)
    # At fixed shoulder and hip origins, displace the entire left line within the chest plane or along its normal.
    positions = mujoco.MjData(m)
    kin.forward(m, positions, left)
    hip_l, hip_r, sh_l, sh_r, elbow, _, wrist, _ = positions.xpos[loss.ids]
    span = sh_l-sh_r
    axis = np.cross(span, sh_l+sh_r-hip_l-hip_r)
    for direction in [span, axis, -axis]:
        data = SimpleNamespace(xpos=positions.xpos.copy())
        data.xpos[loss.ids[[4, 6]]] += .2*direction/np.linalg.norm(direction)
        fr = SimpleNamespace(point=0.)
        loss.apply(20, data, fr, False)
        assert fr.point > 0.
    assert np.linalg.norm(elbow-wrist) > .1


def test_no_synthetic_crossing_outside_source_windows(rig):
    robot, m, left, right = rig
    no_event = evidence(robot, robot.bind_qpos)
    assert not no_event.order
    for loss in Crossing(m, no_event, 1000.), Crossing(m, evidence(robot, left), 0.):
        fr = evaluate(loss, m, right)
        assert not fr.point and not fr.g.any() and not fr.H.any()
    for invalid in (-1., np.inf, np.nan):
        with pytest.raises(ValueError, match="crossing weight"):
            Crossing(m, no_event, invalid)
        with pytest.raises(ValueError, match="crossing weight"):
            Crossing(m, no_event, 0., topology=invalid)


def close_miss(robot):
    """Real G1 FK. The second pose keeps signed depth and proximity but misses the projected crossing."""
    truth = robot.bind_qpos.copy()
    truth[2] = .796
    truth[22:26] = [-1.703, .070, -.706, .655]
    truth[29:33] = [-1.895, .065, .225, .370]
    missed = truth.copy()
    missed[22:] = [-1.6927, .1544, -.8253, .7618, .072, -.0123, .2653,
                   -1.8899, .0368, .2382, .3501, .0422, .0574, .0833]
    return truth, missed


def test_step_recovers_projected_intersection_with_signed_depth(rig):
    robot, m, *_ = rig
    truth, missed = close_miss(robot)
    src = evidence(robot, truth)
    base = Crossing(m, src, 2000.)
    assert evaluate(base, m, missed).point == 0.
    loss = Crossing(m, src, 0., topology=2000.)
    assert evaluate(loss, m, truth).point == 0.
    fr = evaluate(loss, m, missed)
    assert fr.point > 0.
    # One damped Gauss-Newton step on the arm columns only. Check with the independent continuous verifier.
    step = np.zeros(m.nv)
    step[21:] = np.linalg.solve(fr.H[21:, 21:]+4.*np.eye(14), -fr.g[21:])
    updated = kin.integrate(m, missed[None], step[None])[0]
    assert evaluate(loss, m, updated, jac=False).point < fr.point*.01
    poses = np.stack([truth, missed, updated])
    geo = Geometry(robot)
    assert all(min(geo.forward(x)[:2]) > 0. for x in poses)
    projected = project(body_poses(robot, poses)[0], human=False)
    assert np.all(projected[:, 1] > 35.)
    assert projected[0, 2] > 5. and projected[1, 2] < -5. and projected[2, 2] > 5.


def test_only_strong_source_intersections_receive_side_constraints(rig):
    robot, m, *_ = rig
    a, b = close_miss(robot)
    # True crossing, grazing pair and narrow miss. All three lie in a confident depth-order interval.
    poses = np.stack((a, .4*a+.6*b, b))
    margins = project(body_poses(robot, poses)[0], human=False)[:, 2]
    assert margins[0] > 5. and 0. < margins[1] < 5. and margins[2] < 0.
    for x, margin in zip(poses, margins):
        src = evidence(robot, x)
        assert src.order
        loss = Crossing(m, src, 0., topology=1000.)
        assert (20 in loss.topology) == bool(margin > 5.)
        assert (evaluate(loss, m, b).point > 0.) == bool(margin > 5.)
        assert evaluate(loss, m, b, t=0).point == 0.


def test_side_loss_is_additive_and_differentiates_the_moving_chest(rig):
    robot, m, left, right = rig
    src = evidence(robot, left)
    base = Crossing(m, src, 800.)
    topology = Crossing(m, src, 0., topology=1200.)
    both = Crossing(m, src, 800., topology=1200.)
    # Mirroring can reverse the depth while retaining a proper projected crossing.
    assert evaluate(base, m, right).point > 0.
    assert evaluate(topology, m, right).point == 0.
    rng = np.random.default_rng(203)
    for pose in right, robot.bind_qpos:
        x = pose.copy()
        x[19:22] = [.19, -.21, .16]
        x[23] += .45
        x[3:7] = Rotation.from_rotvec([.1, -.4, .6]).as_quat(scalar_first=True)
        old, new, full = [evaluate(obj, m, x) for obj in (base, topology, both)]
        assert new.point > 0. and old.point > 0.
        assert full.point == pytest.approx(old.point+new.point)
        np.testing.assert_allclose(full.g, old.g+new.g, atol=1.e-9)
        np.testing.assert_allclose(full.H, old.H+new.H, atol=1.e-9)
        np.testing.assert_allclose(new.g[:6], 0., atol=1.e-9)
        assert np.linalg.eigvalsh(new.H).min() > -1.e-9
        for _ in range(4):
            direction = rng.normal(size=(1, m.nv))
            def energy(h):
                moved = kin.integrate(m, x[None], direction, h)[0]
                return evaluate(topology, m, moved, jac=False).point
            fd = (energy(1.e-6)-energy(-1.e-6))/2.e-6
            np.testing.assert_allclose(fd, new.g @ direction[0], atol=1.e-6, rtol=1.e-7)


def test_end_on_forearm_retains_finite_differentiable_rows():
    axis = np.array([1., 0., 0.])
    points = np.array([[0., .1, .3], [0., -.1, .3], [.18, .1, .3], [.12, .1, .4]])
    rng = np.random.default_rng(8120)
    jac = rng.normal(size=(4, 3, 4))
    da = rng.normal(size=(3, 4))
    da[0] = 0.
    val, rows = _sides(axis, points, da, jac)
    assert np.isfinite(val).all() and np.isfinite(rows).all()
    for k in range(4):
        def distances(h):
            a = axis+h*da[:, k]
            return _sides(a/np.linalg.norm(a), points+h*jac[:, :, k])[0]
        fd = (distances(1.e-7)-distances(-1.e-7))/2.e-7
        np.testing.assert_allclose(fd, rows[:, k], atol=1.e-6, rtol=1.e-7)


def test_separated_pair_protects_one_witness_axis_only(rig):
    robot, m, *_ = rig
    crossed, missed = close_miss(robot)
    src = evidence(robot, missed)
    loss = Crossing(m, src, 0., separation=48000.)
    assert len(loss.topology) == 39
    assert np.count_nonzero(loss.topology[20][0]) == 2
    assert evaluate(loss, m, missed).point == 0.
    result = evaluate(loss, m, crossed)
    assert result.point > 0.
    d = np.random.default_rng(9717).normal(size=m.nv)
    f = [evaluate(loss, m, kin.integrate(m, crossed[None], d[None], a)[0], jac=False).point
         for a in (-1.e-6, 1.e-6)]
    np.testing.assert_allclose((f[1]-f[0])/2.e-6, d@result.g, rtol=1.e-6)
    assert not Crossing(m, evidence(robot, crossed), 0., separation=48000.).topology
