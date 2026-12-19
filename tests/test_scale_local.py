"""The G1 local detector removes global motion without hiding deliberate source movement."""
import numpy as np
import pytest

from roto import kin, load_robot
from roto.quality.replay import Geometry
from roto.scale.controls import elbow_orbit, signals, synthetic
from roto.scale.local import plane_angle


@pytest.fixture(scope="module")
def controls():
    robot = load_robot("unitree_g1")
    return robot, elbow_orbit(robot)


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_local_detection_and_true_motion(controls, fps):
    r, orbit = controls
    m = kin.load_model(r.model_path)
    for name, label, ref, altered, t, part in synthetic(r, fps, orbit):
        report = signals(r, ref, altered, t, part)
        assert report["augmented"] == label, name
        if name.startswith("swing-"):
            assert report["local"] == (name == "swing-2.7")
            assert report["excess_rad"] > 1.9 and report["tip_mm"] < 14.
        else:
            assert report["local"] == label, name
        if name.startswith("cancel"):
            assert report["world"] == (name == "cancel-static")
            assert report["local_rad"] == pytest.approx(2.1)
            assert report["tip_mm"] < 14.
        if name == "elbow-orbit":
            assert report["tip_mm"] < 1. and report["bend_deg"] > 110. and report["tip_deg"] < 5.
        assert np.all(np.abs(np.diff(altered[:, 7:], axis=0)) * fps <= kin.velocity_limits(m)[6:] + 1e-6)


def test_bend_observability_inside_the_interval():
    heading = np.array([[1., 0., 0.], [0., 1., 0.], [-1., 0., 0.]])
    assert np.isnan(plane_angle(heading, np.array([.08, .004, .09]), 2)[0])
    assert plane_angle(heading, np.array([.08, .04, .09]), 2)[0] == pytest.approx(np.pi)


def test_redundancy_sweep_has_no_collision_or_joint_limit_violation(controls):
    r, q = controls
    geom = Geometry(r)
    assert min(geom.forward(p)[1] for p in q) >= 0.
    assert all(np.max(a, initial=0.) <= 1e-7 for a in geom.limits(q, np.zeros((len(q), 35))).values())
