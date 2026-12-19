"""Independent rigid rotations, visibility boundaries and a G1 wrist-matched elbow reversal."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto import load_robot
from roto.quality.verify import CHAINS
from roto.scale.controls import elbow_orbit
from roto.scale.counterfactual import known
from roto.scale.swivel import measure, trace


def pose(n):
    x = np.zeros((n, 22, 3))
    for part, (_, ids) in CHAINS.items():
        if part != "waist":
            x[:, ids] = [[0., 0., 0.], [.1, .08, 0.], [.25, 0., 0.]]
    return x


def rotate(x, part, *, swing=0., twist=0.):
    ids = CHAINS[part][1]
    angles = np.stack(np.broadcast_arrays(twist, 0., swing), axis=-1)
    r = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    x[:, ids] = x[:, ids] @ r.swapaxes(-1, -2)


@pytest.mark.parametrize("part", ("left_arm", "right_arm", "left_leg", "right_leg"))
def test_shortest_rotation_and_signed_twist_in_moving_frame(part):
    x = pose(7)
    y = x.copy()
    expected = np.array([0., 20., -40., 70., -100., 135., -170.])
    rotate(y, part, swing=[130., -155., 0., 15., 64., 105., 178.8], twist=expected)
    # Independent origins and segment scales do not affect the relative bend direction.
    rand = np.random.default_rng(14)
    r = Rotation.random(len(x), rng=rand).as_matrix()
    x = x @ r + rand.normal(size=(len(x), 1, 3))
    y = .86*y @ r + rand.normal(size=(len(x), 1, 3))
    t = trace(x, y, part)
    assert t["valid"].all()
    np.testing.assert_allclose(t["signed_deg"], expected, atol=1.e-8)
    report = measure(x, y, 30)
    for side, row in report["limbs"].items():
        assert row["max_deg"] == pytest.approx(170. if side == part else 0., abs=1.e-8)
    assert report["limbs"][part]["opposite"] == 3
    assert report["strict"]["limbs"][part]["valid"] == 2


@pytest.mark.parametrize("fps", (30, 60, 120))
def test_sustained_duration_short_pulse_and_thresholds(fps):
    x = pose(fps+1)
    y = x.copy()
    a, duration = fps//3, fps//5
    twist = np.zeros(len(x))
    twist[1:1+fps//10] = 115.
    twist[a:a+duration] = 170.
    twist[a+duration:] = 90.
    rotate(y, "right_arm", swing=20., twist=twist)
    report = measure(x, y, fps)
    json.dumps(report, allow_nan=False)
    for result in (report, report["strict"]):
        row = result["limbs"]["right_arm"]
        assert row["opposite_s"] == pytest.approx(.30)
        assert row["longest_s"] == pytest.approx(.20)
        assert row["persistent_s"] == pytest.approx(.20)
        assert row["sensitivity"]["120"]["seconds"] == pytest.approx(.20)
        assert row["sensitivity"]["60"]["seconds"] > .3
        window, = result["windows"]
        assert row["windows"] == [window]
        assert (window["start"], window["stop"]) == (a, a+duration-1)
        assert a <= window["peak"] < a+duration
        assert window["peak_deg"] == pytest.approx(170.)
        assert window["axis_deg"] == pytest.approx(20.)
        assert window["duration_s"] == pytest.approx(.20)


def test_unusable_frames_do_not_bridge_windows_or_contaminate_other_limbs():
    x = pose(25)
    y = x.copy()
    rotate(y, "left_leg", twist=180.)
    x[10, 4, 1] = .017
    y[11, 7] = [.017, 0., 0.]
    y[12, 7] = [-.25, 0., 0.]
    x[13, 1] = np.nan
    y[14, 4] = np.inf
    x[:, 0] = np.nan
    x.setflags(write=False)
    y.setflags(write=False)
    report = measure(x, y, 100)
    json.dumps(report, allow_nan=False)
    leg = report["limbs"]["left_leg"]
    assert leg["near_collinear"] == leg["short_axis"] == leg["antiparallel"] == 1
    assert leg["valid"] == leg["opposite"] == 20 and leg["missing"] == 2
    assert leg["longest_s"] == pytest.approx(.095)
    assert leg["opposite_fraction"] == 1.
    assert not report["windows"]
    assert report["limbs"]["right_leg"]["valid"] == 25
    assert np.isnan(x[13, 1]).all() and np.isinf(y[14, 4]).all()


def test_strict_both_levers_both_lengths_and_angle_break_runs():
    x = pose(25)
    y = x.copy()
    angles = np.zeros(25)
    angles[14] = 30.
    rotate(y, "left_arm", swing=angles, twist=160.)
    x[10, 18, 1] = .04
    y[11, 18, 1:] *= .5
    x[12, 20, 0] = .12
    y[13, 20, 0] = .12
    report = measure(x, y, 100)
    broad, = report["windows"]
    assert broad["duration_s"] == pytest.approx(.24)
    assert not report["strict"]["windows"]
    strict = report["strict"]["limbs"]["left_arm"]
    assert strict["excluded"] == 5 and strict["valid"] == 20
    assert strict["opposite_s"] == pytest.approx(.19)


def test_single_frame_and_no_observable_bend():
    x = pose(1)
    y = x.copy()
    rotate(y, "right_leg", twist=170.)
    y[0, 18] = 0.
    report = measure(x, y, 120)
    json.dumps(report, allow_nan=False)
    leg = report["limbs"]["right_leg"]
    assert leg["opposite"] == 1 and leg["opposite_s"] == 0.
    arm = report["limbs"]["left_arm"]
    assert arm["valid"] == 0 and arm["p95_deg"] is arm["opposite_fraction"] is None


@pytest.mark.parametrize("x,y,fps", [(pose(0), pose(0), 120), (pose(2), pose(1), 120),
                                    (pose(2)[:, :21], pose(2), 120), (pose(3), pose(3), np.nan),
                                    (pose(3), pose(3), 0)])
def test_wrong_clock_or_shape(x, y, fps):
    with pytest.raises(ValueError):
        measure(x, y, fps)


def test_known_g1_distinct_elbows_satisfy_strict_subset_even_with_nearly_identical_wrists():
    r = load_robot("unitree_g1")
    q = elbow_orbit(r)
    x, y = (known(r, np.tile(p, (61, 1)), 60).xyz for p in (q[0], q[-1]))
    assert np.linalg.norm(x[0, 20]-y[0, 20]) < 1.e-5
    assert np.linalg.norm(x[0, 18]-y[0, 18]) > .14
    result = measure(x, y, 60)
    assert not measure(x, x, 60)["windows"]
    for report in (result, result["strict"]):
        w, = report["windows"]
        assert (w["part"], w["start"], w["stop"], w["duration_s"]) == ("left_arm", 0, 60, 1.)
        assert 117. < w["peak_deg"] < 119.
        assert w["axis_deg"] < 1.
