"""Common G1 replay measurements are independent of the optimization arm."""
import numpy as np
import pytest

from roto.scale.review import branch_counts, pairs, speed_peaks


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
    with pytest.raises(ValueError):
        pairs(["native/firm", "firm"], ["team", "r3"])


def test_subphase_alarms_do_not_disappear_behind_another_chain():
    event = dict(part="right_leg", start=430, stop=471, kind="branch")
    report = dict(events=[event, dict(event, kind="slip", part="left_leg")],
                  branch_review=[dict(event, stop=439), dict(event, part="left_leg"),
                                 dict(event, part="waist"), dict(event, start=472, stop=481)])
    assert branch_counts(report) == dict(worldNative=1, worldSubphase=4, worldAdditional=3, world=4)
    report.update(events=[], branch_review=[])
    assert not any(branch_counts(report).values())

def test_endpoint_is_soft_and_geometry_is_checked_independently():
    from dataclasses import asdict

    from roto.quality.evidence import Policy
    from roto.scale.review import validate
    cfg = Policy()
    report = dict(events=[dict(kind="endpoint")], source_floor_known=True, branch_review=[],
                  metrics=dict(ground_max_mm=1., self_max_mm=.04, limit_max=0., tendon_max=0., velocity_max=0.),
                  issues={}, quality_pass=True, policy=cfg.fingerprint, settings=asdict(cfg))
    report["branch_counts"] = branch_counts(report)
    validate(report, cfg)
    report["metrics"]["ground_max_mm"] = 1.01
    with pytest.raises(ValueError, match="ground"):
        validate(report, cfg)
    report["events"].append(dict(kind="ground"))
    with pytest.raises(ValueError, match="inconsistent"):
        validate(report, cfg)
    report.update(issues={"ground": 1}, quality_pass=False)
    validate(report, cfg)
