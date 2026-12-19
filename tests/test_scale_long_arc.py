"""Slow coherent branch leads and paired negatives in the moving chest or pelvis frame."""
import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto import load_robot
from roto.scale.controls import elbow_orbit
from roto.scale.counterfactual import known
from roto.scale.local import REVIEW, inspect
from roto.scale.long_arc import inspect_long


@pytest.fixture(scope="module")
def g1():
    return load_robot("unitree_g1")


def moving(g1, fps):
    t = np.arange(3*fps+1)/fps
    q = np.tile(g1.bind_qpos, (len(t), 1))
    q[:, 0], q[:, 2] = t, .796
    q[:, 3:7] = Rotation.from_euler("z", (3.5*t)[:, None]).as_quat(scalar_first=True)
    q[:, 22:25] = [-1.38, 1.85, -1.38]
    q[:, 29:36] = q[:, 22:29]*[1., -1., -1., 1., -1., 1., -1.]
    return t, q


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_slow_crossings_in_both_arms_and_leg(g1, fps):
    t, ref = moving(g1, fps)
    q = ref.copy()
    turn = np.clip((t-.3)/.9, 0., 1.)
    q[:, [22, 24, 29, 31]] += turn[:, None]*[2.8, 2.8, 2.8, -2.8]
    q[:, 7] -= 2.2*turn
    m = known(g1, ref, fps).motion
    assert not any(row["reason"] in REVIEW for row in inspect(m, g1, q))
    q[1::2, 3:7] *= -1.
    before = q.copy()
    rows = inspect_long(m, q)
    np.testing.assert_array_equal(q, before)
    json.dumps(rows, allow_nan=False)
    assert len(rows) == 3
    assert {e["part"] for e in rows} == {"left_arm", "right_arm", "left_leg"}
    for e in rows:
        expected = 2.2 if e["part"].endswith("_leg") else 2.8
        assert e["reason"] == "long_arc" and e["joint"] == 0
        assert e["name"].startswith(e["part"].split("_")[0])
        assert e["start"] == round(.3*fps) and e["stop"] == round(1.2*fps)
        assert abs(e["peak"]/fps-.75) <= 1./fps
        assert e["duration_s"] == pytest.approx(.9)
        assert e["effective_s"] == pytest.approx(.9)
        assert e["excursion"] == pytest.approx(expected)
        assert e["travel"] == pytest.approx(expected)
        assert e["max_speed"] == pytest.approx(expected/.9)
        assert e["source_rad"] < 1.e-9 and e["source_path_m"] < 1.e-9
        assert e["extra_rad"] == pytest.approx(expected)
    # Same apparent turn performed by the source. Rigid motion and quaternion sign changes must cancel.
    assert not inspect_long(known(g1, q, fps).motion, q.astype(np.float32))


def test_separate_out_and_return_and_ignore_fast_burst_with_a_long_hold(g1):
    t, ref = moving(g1, 60)
    m = known(g1, ref, 60).motion
    q = ref.copy()
    q[:, 22] += np.interp(t, [.3, 1.2, 1.5, 2.4], [0., 2.8, 2.8, 0.])
    outward, back = inspect_long(m, q)
    assert outward["stop"] <= back["start"]
    assert outward["peak"] < back["peak"]
    q[:, 22] = ref[:, 22] + np.interp(t, [.3, .42], [0., 2.1])
    assert not inspect_long(m, q)
    assert any(e["reason"] in REVIEW for e in inspect(m, g1, q))


def test_source_round_trip_and_unrelated_wrist_turn(g1):
    t, ref = moving(g1, 60)
    q = ref.copy()
    q[:, 22] += 2.8*np.clip((t-.3)/.9, 0., 1.)
    # The source returns to its starting point. Its total local angular path matches the one-way G1 excursion.
    ref[:, 22] += np.interp(t, [.3, .75, 1.2], [0., 1.4, 0.])
    m = known(g1, ref, 60).motion
    assert not inspect_long(m, q)
    # The arm is nearly parallel to the pitch axis. Without valid orientation data the same motion
    # projects to just 0.15 rad of direction change; that case can only be a lead, not a diagnosis.
    frozen = known(g1, moving(g1, 60)[1], 60).motion
    ambiguous, = inspect_long(replace(m, frames=frozen.frames), q)
    assert ambiguous["source_budget_rad"] < .2
    # Away from the singularity the position evidence alone explains the out-and-back rotation.
    opened = ref.copy()
    opened[:, 23] = .35
    moved = known(g1, opened, 60).motion
    out = q.copy()
    out[:, 23] = .35
    assert not inspect_long(replace(moved, frames=frozen.frames), out)
    # A turn confined to a distal wrist cannot explain the same displacement at the shoulder.
    frames = frozen.frames.copy()
    frames[:, 20] = frames[:, 20] @ Rotation.from_rotvec(t[:, None]*[0., 0., 4.]).as_matrix()
    event, = inspect_long(replace(frozen, frames=frames), q)
    assert event["source_rad"] > 3. and event["source_budget_rad"] < 1.e-9
    assert event["extra_rad"] == pytest.approx(2.8)


def test_elbow_orbit_with_matched_negative_and_clip_boundaries(g1):
    orbit = elbow_orbit(g1)
    t = np.arange(121)/120.
    q = np.stack([np.interp(t, np.linspace(0., 1., len(orbit)), x) for x in orbit.T], axis=1)
    ref = np.tile(q[0], (len(q), 1))
    event, = inspect_long(known(g1, ref).motion, q)
    assert event["name"] == "left_shoulder_yaw_joint"
    assert (event["start"], event["stop"]) == (0, len(t)-1)
    assert event["excursion"] > 2. and event["second"] > 1.5
    assert not inspect_long(known(g1, q).motion, q)


def test_inspection_input_and_short_recordings(g1):
    _, ref = moving(g1, 60)
    m = known(g1, ref[:25], 60).motion
    assert not inspect_long(m, ref[:25])
    with pytest.raises(ValueError, match="G1 trajectory"):
        inspect_long(m, ref)
    bad = ref[:25].copy()
    bad[5, 24] = np.nan
    with pytest.raises(ValueError, match="G1 trajectory"):
        inspect_long(m, bad)


@pytest.mark.parametrize("fps", [30, 60, 120])
@pytest.mark.parametrize("width", [.14, .2, .24])
def test_two_unexplained_subthreshold_steps_are_visible(g1, fps, width):
    t, ref = moving(g1, fps)
    ref[:, 22:25] = [-1.05, 1.85, -1.05]
    def step(t0):
        x = np.clip((t-t0)/width, 0., 1.)
        return x**3*(10.-15.*x+6.*x**2)
    q = ref.copy()
    q[:, [22, 24]] += 1.05*(step(.40)+step(1.05))[:, None]
    m = known(g1, ref, fps).motion
    assert not any(row["reason"] in REVIEW for row in inspect(m, g1, q))
    row, = inspect_long(m, q)
    assert row["span_s"] > .5 and row["excursion"] == pytest.approx(2.1)
    assert row["spread_only"] or row["effective_s"] >= .35
    assert not inspect_long(known(g1, q, fps).motion, q)


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_counterrotating_links_can_explain_a_large_relative_bend(g1, fps):
    t = np.arange(fps+1)/fps
    q = np.tile(g1.bind_qpos, (len(t), 1))
    q[:, 2] = .796
    # The measured leg segments each rotate by 1.15 rad. Their relative rotation is 2.30 rad.
    q[:, 7], q[:, 10] = -1.15*t, 2.30*t
    q[:, 22], q[:, 23], q[:, 25] = -.45-1.1*t, .1, -.6+2.2*t
    q[:, 29], q[:, 30], q[:, 32], q[:, 34] = -.8, -.15, 1.25-1.1*t, -1.1+2.2*t
    observed = known(g1, q, fps).motion
    assert not inspect_long(observed, q)
    # A static source cannot justify those same three excursions. Preserve all three review leads.
    frozen = known(g1, np.tile(q[0], (len(t), 1)), fps).motion
    rows = inspect_long(frozen, q)
    assert {e["name"] for e in rows} == {"left_knee_joint", "left_elbow_joint", "right_wrist_pitch_joint"}
    assert all(x["extra_rad"] > 2.1 for x in rows)
    # If the local orientation channels are unavailable, knee flexion is also visible in the bone directions.
    from_positions = replace(observed, frames=frozen.frames)
    assert all(e["part"] != "left_leg" for e in inspect_long(from_positions, q))
