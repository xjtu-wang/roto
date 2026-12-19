"""True G1 replay after reflection. Numerical intervals refer to this specific model's asymmetries."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto import load_robot
from roto.quality.replay import Geometry
from roto.quality.trajectory import canonical
from roto.scale.guard import ENDS
from roto.scale.local import body_poses
from roto.scale.mirror import REFLECT, poses, reflect_points, replay


@pytest.fixture(scope="module")
def rig():
    return Geometry(load_robot("unitree_g1"))


def test_world_y_reflection_is_an_involution_and_respects_hinge_signs(rig):
    rng = np.random.default_rng(116)
    q = np.tile(rig.robot.bind_qpos, (40, 1))
    q[:, :3] = rng.normal(size=(len(q), 3))
    q[:, 3:7] = Rotation.random(len(q), random_state=67).as_quat(scalar_first=True)
    q[:, 7:] = rng.uniform(*rig.model.jnt_range[1:].T, (len(q), 29))
    a = poses(rig.model, q)
    np.testing.assert_allclose(poses(rig.model, a), canonical(q), atol=1.e-14)
    np.testing.assert_allclose(a[:, 13:19], q[:, 7:13]*[1, -1, -1, 1, 1, -1])
    np.testing.assert_allclose(a[:, 19:22], q[:, 19:22]*[-1, -1, 1])
    np.testing.assert_allclose(a[:, 29:], q[:, 22:29]*[1, -1, -1, 1, -1, 1, -1])
    p, R = body_poses(rig.robot, q)
    mirrored, rot = body_poses(rig.robot, a)
    S = np.diag(REFLECT)
    np.testing.assert_allclose(rot[:, ENDS], S @ R[:, (13, 12, 7, 6)] @ S, atol=1.e-12)
    delta = np.linalg.norm(mirrored[:, ENDS]-reflect_points(p[:, ENDS]), axis=2)
    # The sagittal bind offsets of the two shoulders differ by 0.01 mm. The ankles agree exactly.
    np.testing.assert_allclose(delta[:, :2], 1.e-5, atol=1.e-12)
    np.testing.assert_allclose(delta[:, 2:], 0., atol=1.e-12)


def test_replay_queries_actual_mirrored_mesh_and_all_limits(rig):
    q = np.tile(rig.robot.bind_qpos, (8, 1))
    q[:, 2] = np.linspace(.81, .78, len(q))
    q[:, 10] = np.linspace(.1, -.2, len(q))
    q[2, 11:13] = rig.model.jnt_range[5:7, 1]
    r = replay(rig, q, np.arange(len(q))/120.)
    assert r["limit"][-1] > .10 and r["tendon"][2] > 0.
    for i, pose in enumerate(poses(rig.model, q)):
        h, d = rig.forward(pose)[:2]
        np.testing.assert_allclose([r["ground"][i], r["collision"][i]], np.array([h, d])*(-1000.))
    with pytest.raises(ValueError):
        reflect_points(q)
    with pytest.raises(ValueError):
        poses(rig.model, q[:, :-1])


def test_reflect_reference_and_catch_a_failure_on_only_one_side(rig):
    from roto.scale import doccheck
    from roto.scale.mirror import both_directions, reflect_reference

    q = np.tile(rig.robot.bind_qpos, (4, 1))
    q[:, 2] = .84
    q[:, 3:7] = Rotation.from_rotvec([.008, .03, .45]).as_quat(scalar_first=True)
    q[:, 10] = .25
    q[:, 19] = .2
    time = np.arange(4)/120.
    original = doccheck.replay(rig, q, time)
    alt = replay(rig, q, time)
    goal = original["actual"], original["pelvis"], original["rotation"]
    ref = reflect_reference(*goal)
    np.testing.assert_allclose(alt["rotation"], ref[2], atol=1.e-14)
    np.testing.assert_allclose(alt["pelvis"], ref[1], atol=1.e-14)
    a, b = doccheck.measure(*goal, **original), doccheck.measure(*ref, **alt)
    assert both_directions(a, b)["accepted"]
    assert abs(b["checks"]["wrist"]["max"]-.01) < 1.e-9
    alt["collision"][1] = 6.
    b = doccheck.measure(*ref, **alt)
    assert not both_directions(a, b)["accepted"]
    assert both_directions(a, b)["failures"] == ["collision"]
    assert a["accepted"] and b["checks"]["collision"]["frame"] == 1
