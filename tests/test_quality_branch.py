"""Real G1 kinematics with deliberately corrupted shoulder paths. These are synthetic controls."""
from dataclasses import replace

import numpy as np
import pytest

import conftest
from roto import Solver, SqpConfig, kin, load_robot, problem_from_source
from roto.quality.compensation import ArmTasks, arm_metrics, cautions, interval, slow_arm
from roto.quality.constraints import Modules
from roto.quality.files import export
from roto.quality.library import check_history
from roto.quality.refine import Refiner
from roto.quality.repair import run_arm
from roto.quality.replay import Geometry
from roto.quality.selection import Bank, choose
from roto.quality.source import file_hash, read
from roto.quality.verify import Verifier


@pytest.fixture(scope="module")
def shoulder(tmp_path_factory):
    root = tmp_path_factory.mktemp("shoulder")
    r = load_robot("unitree_g1")
    geo = Geometry(r)
    f = conftest.write_fixture_bvh(root / "stand.bvh")
    record = dict(dataset="boneseed", scene="flat", id="stand", path=f.name, sha256=file_hash(f))
    human = read(record, root, r, rig=conftest.RIG)
    q = np.tile(r.bind_qpos, (len(human.time), 1))
    q[:, 2] = .796
    # Shoulder yaw and pitch are nearly antiparallel at this roll. Equal travel mostly cancels at the wrist.
    q[:, 22:25] = [-1.05, 1.85, -1.05]
    kin.forward(geo.model, geo.data, q[0])
    d = geo.data
    rot = d.xmat.reshape(-1, 3, 3)[geo.bids]
    points = d.xpos[geo.bids] + np.einsum("ijk,ik->ij", rot, geo.local)
    normals = np.einsum("ijk,ik->ij", rot, r.slots["local_normals"])
    human.source.targets[:] = points
    human.source.normal_targets[:] = normals
    for array in (human.frames, human.joints, human.source.toe, human.source.heel):
        array[:] = array[0]
    return geo, human, q


def excursion(q, start):
    altered = q.copy()
    altered[start:start + 8, [22, 24]] += np.array([.7, 1.4, 2.1, 2.1, 2.1, 2.1, 1.4, .7])[:, None]
    return altered


def bank(q, poses):
    return Bank(["native", "reverse"][:len(poses)], np.stack(poses, axis=1),
                q, np.zeros(len(q), dtype=int), {}, {})


def test_quiet_wrist_flip_below_velocity_limit_needs_switching(shoulder, tmp_path):
    geo, human, q = shoulder
    v = Verifier(geo.robot, human, geometry=geo)
    paths = [excursion(q, 4), excursion(q, 21)]
    sv = Solver(problem_from_source(human.source, geo.robot), SqpConfig())
    candidates = bank(q, paths)
    choices, _ = choose(sv, candidates)
    assert choices["v1a"].cost > choices["v1b"].cost
    for method in ("v1a", "v1b"):
        path = tmp_path / (method + ".npz")
        pick = choices[method].pick
        export(path, candidates.q[np.arange(sv.T), pick], human, geo.robot, {})
        report = v.check(path)
        flips = [e for e in report["events"] if e["kind"] == "branch"]
        assert report["metrics"]["velocity_max"] == 0. and report["metrics"]["limit_max"] == 0.
        if method == "v1a":
            assert flips and flips[0]["part"] == "left_arm"
            assert flips[0]["evidence"]["robot_end_speed"] < .2
            assert flips[0]["value"] == pytest.approx(2.1)
        else:
            assert not flips and np.count_nonzero(np.diff(pick)) > 0
            np.testing.assert_allclose(v.r.q, q, atol=1.e-6)


def test_disconnected_pose_is_bridged_or_stays_explicitly_unresolved(shoulder):
    geo, motion, q = shoulder
    sv = Solver(problem_from_source(motion.source, geo.robot), SqpConfig())
    broken = q.copy()
    broken[14, 22] += 2.
    candidates = bank(q, [broken])
    choices, info = choose(sv, candidates)
    assert info["first_break"] == 14 and info["bridge_attempts"]
    assert choices["v1a"].pick is None
    assert choices["v1b"].pick is not None and candidates.names[-1] == "bridge"
    path = candidates.q[np.arange(sv.T), choices["v1b"].pick]
    assert not np.any(sv.velocity_violation(np.diff(path[:, sv.hinge_qpos], axis=0)) > 1e-6)
    broken[0, 22] = 3.
    short = replace(motion.source, **{key: getattr(motion.source, key)[:1] for key in
                                      ("targets", "normal_targets", "toe", "heel")})
    solver = Solver(problem_from_source(short, geo.robot), SqpConfig())
    choices, info = choose(solver, bank(q[:1], [broken[:1]]))
    assert info["first_break"] == 0
    assert all(c.pick is None for c in choices.values())


def test_local_path_repair_replays_complete_clip(shoulder, tmp_path):
    pytest.importorskip("clarabel")
    geo, motion, q = shoulder
    v = Verifier(geo.robot, motion, geometry=geo)
    path = tmp_path / "injected.npz"
    export(path, excursion(q, 13), motion, geo.robot, {})
    baseline = v.check(path)
    assert any(e["kind"] == "branch" for e in baseline["events"])
    folder = tmp_path / "out"
    result = run_arm(v, baseline, path, folder, "targeted", 30., {})
    check_history(path, folder, result)
    assert result["attempts"][0]["family"] == "branch"
    assert result["attempts"][0]["accepted"]
    assert "reseed_1" in result["attempts"][0]["local_dp"]["labels"]
    final = v.check(folder / "best.npz")
    assert final["status"] == "pass" and not final["events"]


def test_reject_out_and_back_and_displaced_excursion(shoulder, tmp_path):
    geo, motion, q = shoulder
    motion = replace(motion, joints=motion.joints.copy())
    v = Verifier(geo.robot, motion, geometry=geo)
    path = tmp_path / "test.npz"
    export(path, excursion(q, 13), motion, geo.robot, {})
    original = v.check(path)
    event = next(e for e in original["events"] if e["kind"] == "branch")
    i, j = interval(event, motion.time)
    assert j - i > 1 and slow_arm(v, event) is True
    motion.joints[i + 1, 20, 0] += .2
    assert not slow_arm(v, event)
    old = arm_metrics(v, event, 4, 33)
    assert old["window_rad"] == pytest.approx(2.1)
    assert cautions(old, dict(old, excursion_rad=.1)) == ["insufficient_change:window_rad"]
    assert not cautions(old, dict(old, excursion_rad=.1, window_rad=.2))


def test_velocity_control_matches_local_quadratic_gradient(shoulder, tmp_path):
    geo, motion, q = shoulder
    v = Verifier(geo.robot, motion, geometry=geo)
    path = tmp_path / "injected.npz"
    export(path, excursion(q, 13), motion, geo.robot, {})
    original = v.check(path)
    r = Refiner(v, original, 10, 25, Modules(geometry=True))
    tasks = ArmTasks(r, original, "left_arm", 12.)
    _, rows = tasks.eval(r.reference, True)
    m, target, weight = rows.build()
    d = np.zeros((r.sv.T, r.sv.nv))
    d[7, 21] = 1.
    for sign in (-1, 1):
        y = kin.integrate(r.sv.model, r.reference, d, sign * 1.e-6)
        loss, _ = tasks.eval(y, False)
        if sign < 0:
            low = loss
    assert (loss - low) / 2.e-6 == pytest.approx(-(m @ d.ravel()) @ (target * weight), abs=1.e-6)


def test_bend_uses_landmarks_in_each_column():
    from types import SimpleNamespace

    pytest.importorskip("PIL")
    from roto.quality.diagnose import signal_data

    straight = np.array([[0., 0., 0.], [0., 1., 0.], [0., 2., 0.]])
    x = np.zeros((2, 22, 3))
    x[:, [17, 19, 21]] = straight
    folded = straight.copy()
    folded[2] = [1., 1., 0.]

    def points(pose):
        def body_points():
            return [None] * 3 + [np.tile(p, (2, 2, 1)) for p in pose]
        return SimpleNamespace(evidence=None, body_points=body_points)

    data = signal_data(SimpleNamespace(joints=x), points(folded), points(straight), "right_bend", 0)
    np.testing.assert_allclose(data["values"], [[0., 0.], [90., 90.], [0., 0.]])
