"""G1 branch repairs use known FK truth, with an independent scan of both seams and the exported precision."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto import kin, load_robot
from roto.quality.replay import Geometry
from roto.scale.counterfactual import known
from roto.scale.local import inspect
from roto.scale.motion import COSTS
from roto.scale.repair import _geometry, _hard_failures, _regions, propose


@pytest.fixture(scope="module")
def g1():
    return load_robot("unitree_g1")


def example(robot, *, fps=60, speed=0., detour=False, persistent=False):
    t = np.arange(round(2.4*fps)+1)/fps
    ref = np.tile(robot.bind_qpos, (len(t), 1))
    ref[:, 0], ref[:, 2] = .3*t, .796
    ref[:, 3:7] = Rotation.from_euler("z", 2.4*t[:, None]).as_quat(scalar_first=True)
    ref[:, 22:25] = [-1.05, .35 if detour else 1.85, -1.05]
    ref[:, 22] += speed*np.clip(t-1.2, -.56, .56)
    altered = ref.copy()
    pulse = np.interp(t, [.95, 1.05, 1.25, 1.35], [0., 2.1, 2.1, 2.1 if persistent else 0.])
    altered[:, 22] += pulse
    if not detour:
        altered[:, 24] += pulse
    return ref, altered


@pytest.mark.parametrize("fps,speed,detour,channel", [(30, 0., False, "local"), (60, 0., True, "detour"),
                                                      (120, 3.5, False, "excess")])
def test_real_g1_repair_and_seams(g1, fps, speed, detour, channel):
    ref, q = example(g1, fps=fps, speed=speed, detour=detour)
    target = known(g1, ref, fps)
    q = q.astype(np.float32)
    alternate = ref.copy()
    alternate[::2, 3:7] *= -1.
    original, previous = q.copy(), alternate.copy()
    events = inspect(target.motion, g1, q)
    assert any(e["reason"] == channel for e in events)
    result, logs = propose(g1, target, target.motion, q, alternate, events, COSTS["guided"], max_iter=1)
    json.dumps(logs, allow_nan=False)
    assert len(logs) == 1 and logs[0]["accepted"]
    w = logs[0]
    assert 0 < w["first"] < w["last"] < len(q)-1
    assert w["iterations"] == 1
    assert result.dtype == q.dtype
    np.testing.assert_array_equal(q, original)
    np.testing.assert_array_equal(previous, alternate)
    np.testing.assert_array_equal(result[:w["first"]], q[:w["first"]])
    np.testing.assert_array_equal(result[w["last"]+1:], q[w["last"]+1:])
    np.testing.assert_allclose(result, ref, rtol=0., atol=2.e-6)
    assert not any(e["reason"] in ("local", "detour", "excess") for e in inspect(target.motion, g1, result))
    assert not _hard_failures(Geometry(g1), result, target.motion.time)


def test_persistent_switch_cannot_be_moved_or_spread(g1):
    ref, q = example(g1, persistent=True)
    target = known(g1, ref, 60)
    events = inspect(target.motion, g1, q)
    # Same jump moved by 0.13 s. Both the alternate and a slower crossing leave a wrong plateau.
    delayed = q.copy()
    delayed[8:, 22:] = q[:-8, 22:]
    y, logs = propose(g1, target, target.motion, q, delayed, events, COSTS["axis"], max_iter=0)
    assert len(logs) == 1 and not logs[0]["accepted"]
    assert logs[0]["selected"] == "retained"
    trials = logs[0]["attempts"]
    assert "new_or_shifted_excursion" in trials[0]["reasons"]
    assert all("persistent_excursion" in x["reasons"] for x in trials)
    np.testing.assert_array_equal(y, q)


@pytest.mark.parametrize("fps,iters", [(30, 0), (60, 0), (60, 1), (120, 0)])
def test_slow_wrong_plateau_is_not_a_repair(g1, fps, iters):
    ref, q = example(g1, fps=fps, persistent=True)
    target = known(g1, ref, fps)
    alternate = ref.copy()
    alternate[:, [22, 24]] += 2.1*np.clip(.5+(target.motion.time-1.)/.70, 0., 1.)[:, None]
    events = inspect(target.motion, g1, q)
    y, logs = propose(g1, target, target.motion, q, alternate, events, COSTS["axis"], max_iter=iters)
    assert not logs[0]["accepted"]
    assert "unresolved_quiet_arc" in logs[0]["attempts"][0]["reasons"]
    np.testing.assert_array_equal(y, q)


def test_unrelated_wrist_motion_before_repair_cannot_mask_wrong_plateau(g1):
    ref, q = example(g1, fps=60, persistent=True)
    t = np.arange(len(ref))/60.
    motion = .20 * np.sin(np.pi*np.clip((t-.20)/.32, 0., 1.))**2
    ref[:, 28] += motion
    q[:, 28] += motion
    target = known(g1, ref, 60)
    alternate = ref.copy()
    alternate[:, [22, 24]] += 2.1*np.clip(.5+(t-1.)/.70, 0., 1.)[:, None]
    y, logs = propose(g1, target, target.motion, q, alternate, inspect(target.motion, g1, q), COSTS["axis"], max_iter=0)
    assert not logs[0]["accepted"]
    assert "unresolved_quiet_arc" in logs[0]["attempts"][0]["reasons"]
    np.testing.assert_array_equal(y, q)


def test_fast_source_is_not_automatically_a_repair(g1):
    _, q = example(g1)
    target = known(g1, q, 60)
    events = inspect(target.motion, g1, q)
    assert events and all(e["reason"] == "active_source" for e in events)
    events.append(dict(events[0], reason="excess", extra_rad=1.3, second=.08, plane_valid=False))
    y, logs = propose(g1, target, target.motion, q, None, events, COSTS["axis"])
    assert not logs and not np.shares_memory(y, q)
    np.testing.assert_array_equal(y, q)


def test_endpoint_window_without_alternate(g1):
    ref, q = example(g1)
    # First event only 0.1 s from the start. No fictitious previous pose should be required.
    target = known(g1, ref[51:], 60)
    events = inspect(target.motion, g1, q[51:])
    new, logs = propose(g1, target, target.motion, q[51:], None, events, COSTS["axis"], max_iter=0)
    assert logs[0]["first"] == 0 and logs[0]["selected"] == "bridge"
    np.testing.assert_allclose(new, ref[51:], atol=1e-10)


def test_interval_merge_and_local_limits(g1):
    events = [dict(part="left_arm", reason="local", start=i, stop=i+5) for i in (11, 30, 150)]
    windows = _regions(events, 185, 60.)
    assert len(windows) == 2
    assert [len(x["events"]) for x in windows] == [2, 1]
    ref, _ = example(g1)
    geo = Geometry(g1)
    q = ref[:3].copy()
    q[0, 22] += 1.
    assert "velocity" in _hard_failures(geo, q, np.arange(3)/60.)
    q = ref[:3].copy()
    q[-1, 2] -= .01
    assert _geometry(geo, ref[:3], q)["failure"] == "ground"
    assert "failure" not in _geometry(geo, q, q)
    assert np.all(kin.velocity_limits(geo.model)[6:] > 0.)


def test_single_budget_can_be_forced_to_alternate_and_unrelated_dofs_stay_fixed(g1):
    ref, q = example(g1)
    target = known(g1, ref, 60)
    events = inspect(target.motion, g1, q)
    alt = ref.copy()
    alt[:, 2] += .1
    alt[:, 15] += .15
    alt[:, 30] += .3
    alt[:, 22] += .08 * np.sin(np.arange(len(ref))/10.)
    result, logs = propose(g1, target, target.motion, q, alt, events, COSTS["axis"], max_iter=1,
                           fixed_body=True, prefer_alternate=True)
    w = logs[0]
    assert w["refinement_seed"] == "alternate" and w["iterations"] == 1
    assert [row["method"] for row in w["attempts"]] == ["alternate", "bridge", "alternate-sqp"]
    assert w["accepted"] and not w["attempts"][0]["seed_failures"]
    np.testing.assert_array_equal(result[:, :22], q[:, :22])
    np.testing.assert_array_equal(result[:, 29:], q[:, 29:])
    np.testing.assert_allclose(result, ref, atol=1.e-10)
    for do_prefer, seed in ((False, alt), (True, None)):
        _, logs = propose(g1, target, target.motion, q, seed, events, COSTS["axis"], max_iter=1,
                          fixed_body=True, prefer_alternate=do_prefer)
        assert logs[0]["refinement_seed"] == "bridge"
        if do_prefer:
            assert logs[0]["fallback"] == "no_alternate"
