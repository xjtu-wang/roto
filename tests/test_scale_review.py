"""Common G1 replay measurements are independent of the optimization arm."""
import numpy as np
import pytest

from roto.scale.review import pairs, speed_peaks


def test_common_clock_speed_delay_and_miss():
    t = np.arange(240) / 120
    x = np.zeros((len(t), 4, 3))
    x[:, 0, 1] = np.tanh((t - 1.) / .1)
    p = np.zeros_like(x)
    p[6:] = x[:-6]
    found, = speed_peaks(t, x, p)
    assert found["hit"] and found["abs_ms"] == pytest.approx(50.)
    missed, = speed_peaks(t, x, p * 0.)
    assert not missed["hit"] and missed["abs_ms"] > 150.


def test_methods_form_unique_jobs():
    assert pairs(["plain", "team/firm"], ["team", "r3"]) == [("team", "plain"), ("r3", "plain"), ("team", "firm")]
    with pytest.raises(ValueError):
        pairs(["team/firm", "firm"], ["team", "r3"])
