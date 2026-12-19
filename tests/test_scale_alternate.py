"""Bidirectional G1 arm recovery from measured motion, without providing an intact alternate trajectory."""
import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto import kin, load_robot
from roto.scale.alternate import _Arms, alternate
from roto.scale.controls import elbow_orbit, synthetic
from roto.scale.counterfactual import known
from roto.scale.local import inspect
from roto.scale.motion import COSTS
from roto.scale.repair import propose


@pytest.fixture(scope="module")
def g1():
    return load_robot("unitree_g1")


def swing(g1, fps=60, *, both=False, start=False):
    t = np.arange(2*fps+1)/fps
    truth = np.tile(g1.bind_qpos, (len(t), 1))
    truth[:, 2] = .796
    truth[:, 0] = .2*t
    truth[:, 3:7] = Rotation.from_euler("z", (1.8*t)[:, None]).as_quat(scalar_first=True)
    truth[:, 22:25] = [-1.05, 1.85, -1.05]
    truth[:, 22] += .45*np.sin(t*8)
    bad = truth.copy()
    shift = np.interp(t, [.8, .9, 1.1, 1.2], [0., 2.1, 2.1, 0.])
    if start:
        shift = np.interp(t, [.1, .2], [2.1, 0.])
    bad[:, [22, 24]] += shift[:, None]
    if both:
        for q in truth, bad:
            q[:, 29:36] = q[:, 22:29]*[1., -1., -1., 1., -1., 1., -1.]
    return truth, bad


@pytest.mark.parametrize("fps,both,reverse", [(30, False, False), (60, True, True), (120, False, True)])
def test_swing_preserved_while_injected_turn_removed(g1, fps, both, reverse):
    truth, bad = swing(g1, fps, both=both)
    if reverse:
        truth, bad = truth[::-1].copy(), bad[::-1].copy()
    old = bad.copy()
    target = known(g1, truth, fps)
    # An unknown constant basis on the measured arm must cancel out of the angular prediction.
    f = target.motion.frames.copy()
    f[:, 16:18] = f[:, 16:18] @ Rotation.from_rotvec([.7, .1, -.2]).as_matrix()
    human = replace(target.motion, frames=f)
    events = inspect(human, g1, bad)
    result, logs = alternate(g1, target, human, bad, events)
    json.dumps(logs, allow_nan=False)
    assert len(logs) == 1 and logs[0]["changed"]
    w = logs[0]
    assert w["parts"] == (["left_arm", "right_arm"] if both else ["left_arm"])
    assert w["objective"] < w["initial"] and w["switches"] == 0
    assert 0 < w["first"] < w["last"] < len(truth)-1
    np.testing.assert_array_equal(result[:w["first"]], old[:w["first"]])
    np.testing.assert_array_equal(result[w["last"]+1:], old[w["last"]+1:])
    np.testing.assert_array_equal(result[:, :22], old[:, :22])
    np.testing.assert_array_equal(bad, old)
    np.testing.assert_allclose(result, truth, rtol=0., atol=1.e-8)
    if fps == 120:
        final, trials = propose(g1, target, human, bad, result, events, COSTS["axis"], max_iter=0)
        assert trials[0]["selected"] == "alternate"
        np.testing.assert_allclose(final, truth, atol=1.e-8)


@pytest.mark.parametrize("reverse,preferred", [(False, "reverse"), (True, "forward")])
def test_clip_end_uses_the_intact_side(g1, reverse, preferred):
    truth, bad = swing(g1, start=True)
    if reverse:
        truth, bad = truth[::-1].copy(), bad[::-1].copy()
    target = known(g1, truth, 60)
    result, logs = alternate(g1, target, target.motion, bad, inspect(target.motion, g1, bad))
    assert len(logs) == 1
    w = logs[0]
    assert w["last"] == len(bad)-1 if reverse else w["first"] == 0
    assert w["used"][w["names"].index(preferred)] > 0
    np.testing.assert_allclose(result, truth, rtol=0., atol=1.e-8)


def test_elbow_orbit_and_matched_fast_negative(g1):
    _, _, truth, bad, _, _ = next(z for z in synthetic(g1, 60, elbow_orbit(g1)) if z[0] == "elbow-orbit")
    target = known(g1, truth, 60)
    result, logs = alternate(g1, target, target.motion, bad, inspect(target.motion, g1, bad))
    assert logs[0]["changed"]
    np.testing.assert_allclose(result, truth, rtol=0., atol=1.e-8)
    matched = known(g1, bad, 60)
    events = inspect(matched.motion, g1, bad)
    assert events and all(e["reason"] == "active_source" for e in events)
    result, logs = alternate(g1, matched, matched.motion, bad, events)
    assert not logs and not np.shares_memory(result, bad)
    np.testing.assert_array_equal(result, bad)


def test_both_arm_jacobian_and_velocity_envelope(g1):
    truth, bad = swing(g1, both=True)
    target = known(g1, truth, 60)
    arms = _Arms(kin.load_model(g1.model_path), target, target.motion, ["left_arm", "right_arm"], slice(None))
    pose = bad[60].copy()
    dx = np.random.default_rng(23).normal(size=len(arms.cols))
    e, J = arms.task(60, pose, True)
    assert e @ e > 0.
    step = np.zeros_like(pose)
    step[arms.cols] = dx*1.e-6
    diff = arms.task(60, pose+step, False)[0] - arms.task(60, pose-step, False)[0]
    np.testing.assert_allclose(diff/2.e-6, J @ dx, rtol=1.e-5, atol=1.e-6)
    # Force an endpoint in another IK configuration. Respect its actual remaining hinge travel.
    bad[-1, [22, 24]] += 2.1
    for direction in (-1, 1):
        q = arms.sweep(bad, direction, True, True)
        np.testing.assert_array_equal(q[[0, -1]], bad[[0, -1]])
        joints = q[:, arms.cols]
        assert np.all((arms.lo-1.e-8 <= joints) & (joints <= arms.hi+1.e-8))
        assert np.all(np.abs(np.diff(joints, axis=0))*60 <= arms.vmax+1.e-7)


def test_invalid_poses_and_ignored_legs(g1):
    truth, bad = swing(g1)
    target = known(g1, truth, 60)
    with pytest.raises(ValueError, match="G1 poses"):
        alternate(g1, target, target.motion, bad[:-1], [])
    result, logs = alternate(g1, target, target.motion, bad, [dict(part="right_leg", reason="local", start=0, stop=8)])
    assert not logs
    np.testing.assert_array_equal(result, bad)
