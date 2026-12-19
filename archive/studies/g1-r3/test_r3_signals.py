"""Numerical controls for the same-clock evidence."""
import numpy as np
from scipy.spatial.transform import Rotation

from roto.g1 import r3_signals as s
from roto.scale import tables


def test_turns_all_integer_windows_and_null():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(265, 36)).cumsum(axis=0)
    allowance = rng.uniform(size=(265, 29)).cumsum(axis=0)
    out = s.turns(q, allowance)
    assert len(out) == 29 and not s.turns(q[:30], allowance[:30])
    for j in [5, 16, 28]:
        x = np.diff(q[:, j+7])
        a, b = (np.r_[0, (x*sign).clip(min=0.).cumsum()] for sign in (-1, 1))
        def score(i, k):
            return 2*min(a[k]-a[i], b[k]-b[i]) - (allowance[k, j]-allowance[i, j])
        best = max(score(i, k) for i in range(265) for k in range(i+30, min(265, i+241)))
        row = out[j]
        np.testing.assert_allclose([row["extra"], score(row["start"], row["stop"])], best, atol=1e-10)


def path(n, speed, yaw):
    t = np.arange(n)[:, None]/120.
    r = np.broadcast_to(np.eye(3), (n, 14, 3, 3)).copy()
    r[:, 1] = Rotation.from_euler("z", yaw*t).as_matrix()
    r[:, 12:14] = (r[:, 1] @ Rotation.from_euler("x", speed*t).as_matrix())[:, None]
    return r


def test_fast_and_co_moving_chest():
    goal = path(264, 6., 2.)
    row, points, _ = s.hand(goal, path(264, 6., -5.))
    assert row["fastCount"] == 2*(263-6)
    assert row["handIncrement"] < 1.e-10 and row["handRate"] < 1.e-10 and row["fastMAE"] < 1.e-10
    assert abs(points[0]["extra"]) < 1.e-10 and points[0]["full"]
    reverse, _, _ = s.hand(goal, path(264, -6., 1.))
    np.testing.assert_allclose([reverse["fastMAE"], reverse["fastBias"], reverse["handIncrement"]],
                               [12., 0., np.rad2deg(1.2)], atol=1.e-8)


def test_missing_features_are_not_success():
    r = path(8, 0., 2.)
    row, points, _ = s.hand(r, r)
    assert row["handIncrement"] is None and row["fastAbsBias"] is None
    assert row["fastMAE"] is None and row["peakRatio"] is None and not points[0]["full"]
    assert tables.dist("slide", np.empty(0))["slide95"] is None


def test_raw_reversals_do_not_count_as_coherent_fast():
    src = path(151, 0., 0.)
    src[::2, 12] = Rotation.from_euler("x", 1.).as_matrix()
    row, _, _ = s.hand(src, src)
    assert row["fastCount"] == 0
