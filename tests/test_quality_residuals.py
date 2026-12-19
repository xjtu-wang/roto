"""A dropped alarm can still leave a large but briefly visible error."""
from types import SimpleNamespace

import numpy as np
import pytest

from roto.quality.evidence import Policy
from roto.quality.residuals import classify, measure


def test_contact_burst_counts_without_flag():
    event = dict(start=1, stop=5, peak=2, kind="touch", part="hands")
    human = np.full(7, .058)
    gaps = human + np.array([.7, .01, .102, .08, .02, .09, .7])
    v = SimpleNamespace(evidence=SimpleNamespace(pairs={"hands": (human,)}), cfg=Policy())
    result = measure(v, event, {"hands": (gaps,)})
    assert result["after_max"] == pytest.approx(102.)
    assert result["after_frame"] == 2 and result["frames_above"] == 3 and result["longest_run"] == 2
    assert classify(event, [], [], result) == "short_residual"
    assert classify(event, [event], [event], result) == "remaining"
    assert classify(event, [], [event], result) == "dense_only"
    assert classify(event, [], [], {}) == "unmeasured"


def test_support_uses_contact_start_and_discriminates_direction():
    human = np.zeros((6, 2, 4, 3))
    human[2:, 1, 2, 0] = -.04
    robot = -human
    robot[0, 1, 2, 0] = .5
    v = SimpleNamespace(r=SimpleNamespace(soles=robot), evidence=SimpleNamespace(soles=human), cfg=Policy())
    event = dict(start=3, stop=5, peak=4, kind="slide_direction", part="right_toe",
                 evidence=dict(start=1, foot=1, corner=2))
    assert measure(v, event, {})["after_max"] == pytest.approx(8.)
    assert classify(event, [], [], measure(v, dict(event, kind="slip"), {})) == "within_threshold"


def test_same_source_peak_only():
    v = SimpleNamespace(peaks=[dict(kind="turn", frame=8, robot_frame=9, ratio=.71),
                               dict(kind="turn", frame=20, robot_frame=20, ratio=.2)], cfg=Policy())
    event = dict(start=3, stop=13, peak=8, kind="peak", part="turn")
    result = measure(v, event, {})
    assert result["after_max"] == pytest.approx(.29) and result["after_frame"] == 9
    assert classify(event, [], [], result) == "within_threshold"
