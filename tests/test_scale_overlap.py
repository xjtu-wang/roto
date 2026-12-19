"""Independent analytic projected segment measurements."""
import numpy as np
from scipy.spatial.transform import Rotation

from roto.scale.overlap import choose_samples, closest, metrics, project


def test_proper_crossing_miss_touch_parallel_and_degenerate():
    a = np.array([[.1, -1., 0.]]*5)
    b = np.array([[.1, 1., 0.]]*5)
    c = np.array([[0., 0., -1.], [0., 1.1, -1.], [0., 0., 0.], [0., -2., .3], [0., 2., 0.]])
    d = np.array([[0., 0., 1.], [0., 1.1, 1.], [0., 0., 1.], [0., 2., .3], [0., 2., 0.]])
    gap, depth, margin = closest(a, b, c, d)
    np.testing.assert_allclose(gap, [0., .1, 0., .3, 1.], atol=1.e-10)
    np.testing.assert_allclose(depth, .1)
    np.testing.assert_allclose(margin, [1., -.1, 0., -.3, 0.], atol=1.e-10)
    ref = np.stack([gap, depth, margin], axis=1)
    out = metrics(ref, ref[[1, 0, 2, 3, 4]], 1)
    assert (out["retained"], out["added"], out["wrong"]) == (0, 1, 0)
    np.testing.assert_allclose(closest(b, a, d, c), [gap, depth, margin])


def test_project_uses_subject_chest_and_the_same_forearm_range():
    p = np.zeros((5, 22, 3))
    p[:, 16:18] = [[0., .15, .5], [0., -.15, .5]]
    p[:, 18:22] = [[.15, .09, .35], [.05, -.09, .35], [.15, -.09, .20], [.05, .09, .20]]
    orig = project(p, human=True)
    assert np.all(orig[:, 2] > 5.) and np.allclose(orig[:, 1], 100.)
    np.testing.assert_allclose(orig[:, 0], 0., atol=1.e-9)
    rng = np.random.default_rng(457)
    p = p @ Rotation.random(5, random_state=rng).as_matrix() + rng.normal(size=(5, 1, 3))
    np.testing.assert_allclose(project(p, human=True), orig, atol=1.e-9)


def test_picking_uses_each_parent_once_and_keeps_true_negatives():
    a = dict(clip="one", strong=10, positive=11, n=18, start=15)
    b = dict(a, clip="two", strong=0, positive=0)
    rows = [dict(a, strong=8), a, dict(b, clip="one"), b, dict(b, clip="weak", positive=4)]
    assert choose_samples(rows, 5) == [a, b]


def test_strong_both_and_outside_counts_are_distinct():
    from roto.scale.overlap import coverage
    x = np.array([[0., 7., k] for k in (12., 9., -12., 1., -1.)])
    y = np.array([[0., 5., k] for k in (9., 1., 10., -4., 0.)])
    z = metrics(x, y, 1)
    assert (z["strong"], z["strong_kept"], z["strong_both"], z["reversed"]) == (2, 2, 1, 1)
    w = coverage(x, y, np.array([True, False, False, False, False]))
    assert (w["outside_source"], w["outside_kept"], w["outside_added"]) == (2, 1, 1)
