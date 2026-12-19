"""Bidirectional G1 arm recovery from measured motion, without providing an intact alternate trajectory."""
import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto import kin, load_robot
from roto.scale.alternate import _Arms, _smooth, alternate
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


def test_original_is_a_reference_only_when_excluded(g1):
    # A matched non-rigid gesture is cheaper than either IK seed. Force a review for this control only.
    truth, _ = swing(g1)
    truth[:, 25] += .28*np.cos(np.arange(len(truth))*.1)
    m = known(g1, truth, 60)
    events = [dict(part="left_arm", reason="local", start=50, stop=70)]
    args = g1, m, m.motion, truth, events
    retained, logs = alternate(*args)
    assert logs[0]["names"][0] == "retained" and not logs[0]["changed"]
    np.testing.assert_array_equal(retained, truth)
    forced, logs = alternate(*args, include_original=False)
    row = logs[0]
    assert row["names"] == ["forward", "reverse"] and row["changed"]
    assert row["initial"] < row["objective"] <= min(row["whole"])+1.e-8
    assert sum(row["used"]) == row["last"]-row["first"]+3
    assert np.max(np.abs(forced-truth)) > .01
    # Excessive smoothing destroys this gesture. Rescoring must recover the unsmoothed IK path.
    safeguarded, logs = alternate(*args, include_original=False, smoothing_s=.25)
    assert logs[0]["smoothed_objective"] > row["objective"] and not logs[0]["smoothed"]
    np.testing.assert_array_equal(safeguarded, forced)


def test_forced_search_without_feasible_candidates(g1, monkeypatch):
    truth, bad = swing(g1)
    m = known(g1, truth, 60)
    args = g1, m, m.motion, bad, inspect(m.motion, g1, bad)
    for width in (-.001, np.nan, np.inf):
        with pytest.raises(ValueError, match="smoothing_s"):
            alternate(*args, smoothing_s=width)
    monkeypatch.setattr(_Arms, "sweep", lambda *args: None)
    out, logs = alternate(*args, include_original=False, smoothing_s=.02)
    assert logs[0]["fallback"] == "no_ik_track" and not logs[0]["names"]
    np.testing.assert_array_equal(out, bad)
    json.dumps(logs, allow_nan=False)


@pytest.mark.parametrize("bounds", [(0, 21), (42, 77), (92, 120)])
def test_smoothing_fixed_seams_and_time_units(g1, bounds):
    truth, _ = swing(g1)
    m = known(g1, truth, 60)
    a, b = bounds
    s = slice(max(0, a-1), min(len(truth), b+2))
    arm = _Arms(kin.load_model(g1.model_path), m, m.motion, ["left_arm"], s)
    chosen = truth[s].copy()
    chosen[a-s.start:b-s.start+1, 24] += .007
    out = _smooth(arm, truth, chosen, s, a, b, .020)
    # A dense, full-length reference includes fixed second neighbours at both edges when present.
    y = truth[:, arm.cols].copy()
    y[s] = chosen[:, arm.cols]
    d = np.diff(np.eye(len(y)), n=2, axis=0)*60**2
    k = slice(a, b+1)
    df = .020**4*d[:, k].T @ d
    y[k] -= np.linalg.solve(np.eye(b-a+1) + df[:, k], df @ y)
    np.testing.assert_allclose(out[:, arm.cols], y[s], rtol=0., atol=1.e-12)
    np.testing.assert_array_equal(out[:, :22], truth[s, :22])
    np.testing.assert_array_equal(out[:, 29:], truth[s, 29:])
    # Extremely bad inputs exercise the bound and rate projections, including the two seams.
    chosen[a-s.start:b-s.start+1, 22] = 12.*np.sign(np.sin(2.*np.arange(b-a+1)))
    out = _smooth(arm, truth, chosen, s, a, b, .002)
    x = out[:, arm.cols]
    assert np.all((x >= arm.lo-1.e-9) & (x <= arm.hi+1.e-9))
    assert np.all(np.abs(np.diff(x, axis=0))*60. <= arm.vmax+1.e-8)


def test_smoothed_ik_survives_the_original_acceleration_check(g1):
    truth, _ = swing(g1, fps=120)
    t = np.arange(len(truth))/120.
    truth[:, 23:29] += np.column_stack([.13*np.sin(3*t), .22*np.sin(2*t), -.15*np.sin(5*t), .20*np.sin(5*t),
                                      .20*np.sin(3*t), .17*np.sin(3*t)])
    bad = truth.copy()
    bad[:, [22, 24]] += np.interp(t, [.8, .9, 1.1, 1.2], [0., 2.1, 2.1, 0.])[:, None]
    target = known(g1, truth, 120)
    xyz = target.xyz.copy()
    xyz[:, 20] += .0007*np.random.default_rng(4).normal(size=(len(t), 3))
    target = replace(target, xyz=xyz)
    events = inspect(target.motion, g1, bad)
    args = g1, target, target.motion, bad
    raw, before = alternate(*args, events, include_original=False)
    out, logs = alternate(*args, events, include_original=False, smoothing_s=.020)
    assert logs[0]["smoothed"] and logs[0]["objective"] < before[0]["objective"]
    assert logs[0]["route_objective"] == before[0]["objective"]
    json.dumps(logs, allow_nan=False)
    old, trials = propose(*args, raw, events, COSTS["axis"], max_iter=0)
    assert "peak_acc" in trials[0]["attempts"][0]["reasons"]
    np.testing.assert_array_equal(old, bad)
    result, trials = propose(*args, out, events, COSTS["axis"], max_iter=0)
    assert trials[0]["selected"] == "alternate"
    assert np.max(np.abs(result-truth)) < .2
    np.testing.assert_array_equal(out[:, :22], bad[:, :22])
    np.testing.assert_array_equal(out[:, 29:], bad[:, 29:])
