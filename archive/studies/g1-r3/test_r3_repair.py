from types import SimpleNamespace

import numpy as np
import pytest

from roto.g1 import r3_repair as repair
from roto.quality.evidence import Support


def test_additive_precision_energy_and_gradient():
    rng = np.random.default_rng(52)
    a, b = rng.normal(size=(2, 56, 2))
    p, w = rng.uniform(size=(2, 56, 2))
    p[0] = w[0] = 0.
    x, m = a.copy(), p.copy()
    repair.add_precision(x, m, b, w)
    for pose in rng.normal(size=(5, 56, 2)):
        np.testing.assert_allclose(p*(pose-a)+w*(pose-b), m*(pose-x), atol=1.e-12)
        np.testing.assert_allclose(p*pose*(pose-2*a)+w*pose*(pose-2*b), m*pose*(pose-2*x), atol=1.e-12)
    with pytest.raises(ValueError):
        repair.add_precision(x, m, b, -w)


def test_drift_correction_is_origin_independent_and_bounded():
    d = np.random.default_rng(27).normal(size=(30, 2))
    extra = repair.centered(d, .022, 2.64)
    assert np.linalg.norm(extra, axis=1).max() <= .022000001
    np.testing.assert_allclose(extra.mean(0), 0., atol=1.e-12)
    np.testing.assert_allclose(extra, repair.centered(d+[21., -18.], .022, 2.64), atol=1.e-12)


def test_only_marked_corner_and_velocity_are_guided():
    n = 120
    data = np.zeros((n, 22, 3))
    data[:, 20:22, 0] = .015*np.arange(n)[:, None]
    s = SimpleNamespace(T=n, fps=120., travel=np.full((n-1, 12), .004), travel_w=np.ones((n-1, 12)),
                        motion_cost=SimpleNamespace(slow=.018), anchor=np.zeros((n, 8, 3)),
                        strength=np.ones((n, 8, 3)), hand_precision=.35)
    sole = np.zeros((n, 2, 4, 3))
    sole[:, 1, 3, 0] = np.arange(n)*.0005
    ctx = SimpleNamespace(motion=SimpleNamespace(joints=data), evidence=SimpleNamespace(
        soles=sole, contacts=[Support(1, 3, 15, 100, "slide", .8)]))
    repair.guide(s, ctx, np.zeros_like(sole), dict(peaks=[(0, 80)], supports=[0], hand=False), repair.Assist())
    assert np.all(s.travel_w[80, :3] > 1.) and np.all(s.travel[80, :3] > .004)
    assert np.all(s.travel_w[:, 3:] == 1.) and np.all(s.travel[:, 3:] == .004)
    assert np.all(s.strength[:, :7] == 1.) and np.all(s.strength[:, :, 2] == 1.)
    assert s.anchor[16, 7, 0] < 0. < s.anchor[90, 7, 0]
    assert s.hand_precision == .35


def test_flagged_hand_rate_does_not_change_position_cost():
    s = SimpleNamespace(fps=120., hand_precision=.35)
    repair.guide(s, None, None, dict(peaks=[], supports=[], hand=True), repair.Assist())
    assert s.hand_precision == pytest.approx(1.75)
