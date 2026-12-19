"""The three G1 mappings share the clock and use source evidence only."""
from dataclasses import replace

import numpy as np
import pytest

import conftest
from roto import load_robot
from roto.datasets import timing
from roto.quality.source import Motion, file_hash, read
from roto.scale.targets import LENGTHS, REACH, bind_points, construct, retarget_arms


@pytest.fixture
def scaled(tmp_path):
    bvh = conftest.write_fixture_bvh(tmp_path / "clip.bvh")
    robot = load_robot("unitree_g1")
    row = dict(dataset="boneseed", path=bvh.name, sha256=file_hash(bvh), id="fixture", scene="flat")
    native = read(row, tmp_path, robot, rig=conftest.RIG, realtime_fps=120.)
    native.save(tmp_path / "motion.npz")
    return robot, Motion.load(tmp_path / "motion.npz")


def test_shared_clock_and_soma(scaled):
    robot, motion = scaled
    np.testing.assert_array_equal(motion.source_frame, np.arange(160))
    np.testing.assert_array_equal(motion.time, np.arange(160) / 120)
    np.testing.assert_allclose(timing.realtime_frames(3, 30, 120), np.arange(9) / 4)
    with pytest.raises(ValueError):
        timing.realtime_frames(3, 0, 120)
    goals = construct(motion, robot)
    assert goals["native"].motion is motion
    for a in goals.values():
        assert a.motion.joints is motion.joints
        assert a.motion.source.normal_targets is motion.source.normal_targets
        np.testing.assert_allclose(np.linalg.det(a.rot), 1., atol=1e-7)


def test_baseline_lengths_and_base(scaled):
    robot, motion = scaled
    b = construct(motion, robot)["team"]
    p = motion.joints / motion.meta["scale"]
    y = b.xyz
    np.testing.assert_allclose(y[:, 20:22] - y[:, :1], .77 * (p[:, 16:18] - p[:, :1])
                               + .66 * (p[:, 20:22] - p[:, 16:18]), atol=1e-12)
    np.testing.assert_allclose(y[:, 7:9, 2] - .77 * p[:, 7:9, 2], b.info["ankle_shift_m"], atol=1e-12)
    np.testing.assert_allclose(y[:, 0] - y[:, 1:3].mean(1), .1027 * b.rot[:, 0, :, 2], atol=1e-12)


def test_r3_shoulder_and_lengths(scaled):
    robot, motion = scaled
    r = construct(motion, robot)["r3"]
    x = bind_points(robot)
    waist, shoulder = x["torso_link"], x["left_shoulder_roll_link"]
    goal = r.xyz[:, 0] + r.rot[:, 0] @ waist + r.rot[:, 1] @ (shoulder - waist)
    np.testing.assert_allclose(goal, r.xyz[:, 16])
    np.testing.assert_allclose(np.linalg.norm(r.xyz[:, 16:18] - r.xyz[:, 18:20], axis=-1), LENGTHS[0])
    u = np.array([[1., 0., 0.]] * 3)
    v = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.]])
    e, w, raw = retarget_arms(0., np.zeros_like(u), u, u + v)
    np.testing.assert_allclose(np.linalg.norm(w, axis=-1), [REACH[1], REACH[0], np.hypot(*LENGTHS)])
    np.testing.assert_allclose(np.linalg.norm(w[2] - e[2]), LENGTHS[1])
    np.testing.assert_allclose(raw, [sum(LENGTHS), LENGTHS[0] - LENGTHS[1], np.hypot(*LENGTHS)])
    with pytest.raises(ValueError):
        retarget_arms(0., u, u, u + v)


def test_horizontal_world_translation_is_common(scaled):
    robot, motion = scaled
    shift = np.array([1.86, -3.5, 0.])
    shifted = replace(motion, joints=motion.joints + shift,
                      source=replace(motion.source, targets=motion.source.targets + shift))
    original = construct(motion, robot)
    for name, target in construct(shifted, robot).items():
        np.testing.assert_allclose(target.ends, original[name].ends + shift, atol=1e-10)
        np.testing.assert_allclose(target.motion.source.targets, original[name].motion.source.targets + shift,
                                   atol=1e-10)


def test_shoulder_only_and_bilateral_velocity_projection(scaled):
    from roto.retarget import Solver, SqpConfig, problem_from_source
    from roto.scale.seed import feasible
    from roto.scale.targets import without_base_offset

    robot, motion = scaled
    b = construct(motion, robot)["team"]
    new = without_base_offset(motion, robot, b)
    np.testing.assert_array_equal(b.xyz[:, :9], new.xyz[:, :9])
    np.testing.assert_allclose(new.xyz[:, 20:22] - new.xyz[:, 16:18], b.xyz[:, 20:22] - b.xyz[:, 16:18])
    p = motion.joints / motion.meta["scale"]
    np.testing.assert_allclose(new.xyz[:, 16] - new.xyz[:, 7], .77 * (p[:, 16] - p[:, 7]))
    sv = Solver(problem_from_source(b.motion.source, robot), SqpConfig())
    q = np.tile(robot.bind_qpos, (8, 1))
    q[:, 7:] = np.random.default_rng(24).uniform(sv.hinge_lo, sv.hinge_hi, size=(len(q), 29))
    h = feasible(sv, q)[:, 7:]
    assert sv.velocity_violation(np.diff(h, axis=0)).max() < 1e-8
    assert sv.tendon_violation(h).max(initial=0.) < 1e-8
    assert sv.limit_violation(h).max() < 1e-8
    np.testing.assert_allclose(h, feasible(sv, q[::-1])[::-1, 7:], atol=1e-9)
