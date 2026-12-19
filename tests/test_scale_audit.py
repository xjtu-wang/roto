"""The auxiliary measurements use the reloaded pose and every source relationship event."""
import numpy as np

from roto import load_robot
from roto.quality.evidence import Evidence, Policy
from roto.scale.audit import enrich, stage_evidence, swivel
from roto.scale.counterfactual import known
from roto.scale.guard import ENDS
from roto.scale.local import body_poses


def test_known_fk_and_short_relationship_loss():
    r = load_robot("unitree_g1")
    q = np.tile(r.bind_qpos, (100, 1))
    q[:, 2] = .79
    target = known(r, q)
    m = target.motion
    ev = Evidence(m, r, Policy())
    ev.touch = [(0, 22, "hands")]
    p, rot = body_poses(r, q)
    goals = dict(rotations=target.rot, team=target.xyz)
    report = dict(supports=[], peaks=[], speed_peaks=[])
    values, touch = enrich(r, m, ev, goals, report, dict(actual=p[:, ENDS]), q, p, rot, "team")
    for name in ("own_base", "own_relative", "chest_deg", "wrist_deg", "highfreq", "touch"):
        np.testing.assert_allclose(values[name], 0., rtol=0., atol=1.e-8)
    assert len(touch) == 1 and len(values["touch"]) == 23
    assert stage_evidence(r, m, q, goals)["candidates"] == 0
    bends, trace = swivel(m, p)
    assert not bends["strict"]["windows"] and not bends["windows"]
    assert trace["swivel_strict"].shape == (len(q), 4)
    assert np.nanmax(trace["swivel_deg"]) < 1.e-6
    own = target.ends.copy()
    own[:, :2, 2] += .070
    measured = dict(actual=p[:, ENDS], own=np.linalg.norm(own-p[:, ENDS], axis=2)*1000.)
    amended, _ = enrich(r, m, ev, goals, report, measured, q, p, rot, "team", own=own)
    np.testing.assert_allclose(amended["own_relative"][:, :2], 70.)
    np.testing.assert_allclose(amended["own_relative"][:, 2:], 0., atol=1e-7)


def test_paired_effect_does_not_weight_long_clips_or_hide_missing_contacts():
    import pytest

    from roto.scale.tables import PAIRED, paired
    a, b = {}, {}
    for i, d in enumerate([-2., -5., 3., -2., 0.]):
        entry = dict.fromkeys(PAIRED, None)
        entry.update(clip=str(i), dataset="test", policy=1, frames=[1, 4, 500, 1, 4][i], passed=0,
                     wrist95=10., ankle95=9., float95=None if i < 4 else 3.)
        a[i], b[i] = entry, dict(entry, wrist95=10.+d, passed=int(i != 2))
    report = paired(a, b, iterations=50)
    assert report["paired"]["wrist95"]["median"] == -2.
    assert report["paired"]["wrist95"]["better"] == 3
    assert report["paired"]["float95"]["n"] == 1
    assert report["sensitivity"]["0"]["n"] == 4 and report["sensitivity"]["5"]["n"] == 5
    del a[0]
    with pytest.raises(ValueError):
        paired(a, b)


def test_phase_measurements_do_not_reward_raising_a_correct_peak():
    import pytest

    from roto.quality.replay import sole_samples
    from roto.scale.audit import phase_rows

    r = load_robot("unitree_g1")
    q = np.tile(r.bind_qpos, (121, 1))
    q[:, 2] = .79
    q[:, 22] -= 1.5*np.sin(np.arange(len(q))*np.pi/120.)**2
    q[:, 25] -= .8*np.sin(np.arange(len(q))*np.pi/120.)**2
    target = known(r, q)
    ev = Evidence(target.motion, r, Policy())
    p, rot = body_poses(r, q)
    feet = p[:, 6:8, None] + np.einsum("tfij,fkj->tfki", rot[:, 6:8], sole_samples(r))
    goals = dict(team=target.xyz, rotations=rot)
    review = dict(peaks=[dict(kind="left_hand", start=0, frame=60, stop=120, delay_ms=0., ratio=1.)])
    row, = phase_rows(r, ev, goals, review, p, feet)
    assert row["unit"] == "mm" and row["curve_rmse"] < 1.e-8
    # Changing the mapped wrist excursion leaves the measured source and export untouched.
    goals["r3"] = target.xyz.copy()
    goals["r3"][:, 20, 2] = .5*(target.xyz[:, 16, 2] + target.xyz[:, 20, 2])
    half, = phase_rows(r, ev, goals, review, p, feet, "r3")
    assert half["target_amplitude"] == row["target_amplitude"]
    assert half["actual_over_mapped"] == pytest.approx(2.)
    assert half["mapped_over_source"] == pytest.approx(.5)
    goals["r3"][:, 20, 2] = target.xyz[:, 16, 2]
    flat, = phase_rows(r, ev, goals, review, p, feet, "r3")
    assert flat["actual_over_mapped"] is None
    offset = target.xyz[:, [20, 21, 7, 8]].copy()
    offset[:, :2, 2] += np.sin(np.arange(len(q))*.03)[:, None]
    shifted, = phase_rows(r, ev, goals, review, p, feet, "team", offset)
    assert shifted["actual_over_mapped"] == pytest.approx(1.)
    # The verifier's support cloud and the anatomical ankle frame can have different offsets.
    # A native signal compared to itself must still have exactly the same prominence.
    goals["native"] = ev.motion.joints
    ev.soles[:, 0, :, 2] += .20*np.sin(np.arange(len(q))*np.pi/120.)[:, None]**2
    ev.curves["left_lift"] = ev.soles[:, 0, :, 2].min(1)
    lifts = dict(peaks=[dict(review["peaks"][0], kind="left_lift")])
    native, = phase_rows(r, ev, goals, lifts, p, ev.soles, "native")
    assert native["mapped_over_source"] == pytest.approx(1.)
    assert native["actual_over_mapped"] == pytest.approx(1.)
    p[:, 12, 2] += .04
    row, = phase_rows(r, ev, goals, review, p, feet)
    assert abs(row["target_amplitude"]-row["actual_amplitude"]) < 1.e-8
    for side in ("high_error", "left_error", "right_error", "curve_rmse"):
        np.testing.assert_allclose(row[side], 40.)


def test_mapped_event_uses_the_same_search_radius_and_baseline():
    from roto.scale.audit import mapped_peak
    event = dict(kind="right_hand_speed", start=0, frame=2, stop=6)
    src = np.array([0., 2., 3., 2., 1., 1., 0.])
    goal = np.array([1., 2., 2., 4., 1., 9., 2.])
    assert mapped_peak(event, src, goal, 1) == (3., 3)
    assert mapped_peak(event, src, goal, 3) == (7., 5)
    event.update(kind="turn", frame=6)
    assert mapped_peak(event, -np.arange(7.), -goal, 2) == (1., 6)
    assert mapped_peak(event, -np.arange(7.), goal, 2) == (-1., 6)


def test_swivel_comparison_uses_identical_observable_frames():
    from roto.scale.tables import paired_swivel
    x = np.array([[3., 4., 5., 6.], [179., 151., 12., 0.]])
    y = np.zeros_like(x)
    before = np.ones_like(x, bool)
    after = np.zeros_like(before)
    after[0, :2] = True
    after[1, 1] = True
    comparison = paired_swivel({"a": (x, before)}, {"a": (y, after)})
    assert comparison["elbow"]["n"] == 3
    assert comparison["elbow"]["opposite"] == [1, 0]
    assert comparison["knee"] == dict(clips=0, n=0)


def test_common_and_own_knee_measurements_do_not_conflate_pelvis_motion():
    from roto.scale.audit import knee_residuals

    p, team, own = np.zeros((3, 14, 3)), np.zeros((3, 22, 3)), np.zeros((3, 22, 3))
    team[:, 4:6, 0] = (-.1, .1)
    own[:, 4:6] = team[:, 4:6] + [0., .004, 0.]
    p[:, 4:6] = own[:, 4:6]
    p[..., 2] += .003
    out = knee_residuals(p, own, team)
    for key, expected in (("own_knee", 3.), ("team_knee", 5.), ("relative_knee", 4.)):
        np.testing.assert_allclose(out[key], np.full((3, 2), expected))
