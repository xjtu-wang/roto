import protocol as study
import pytest


def population(n=6, **values):
    result = []
    for i in range(n):
        row = dict.fromkeys([k for group in study.FAMILIES.values() for k in group], 2.)
        row.update(clip=f"clip{i}", scale="r3", source=i, goal_hash=i, frames=120, policy="regular",
                   released=1, ground=0., self=0., velocity=0., limit=0., tendon=0.)
        result.append(dict(row, **values))
    return result


def test_pair_integrity():
    for bad in (population(5), population(6, scale="team"), population(6, goal_hash=8),
                population(6)[::-1], population(1)*6):
        with pytest.raises(ValueError):
            study.choose(population(), bad)


def test_geometry_first_and_count_margin():
    a, b = population(), population(released=0)
    assert study.choose(a, b)["reason"] == "screen_count"
    a[0]["tendon"] = 2.01e-6
    assert study.choose(a, b)["selected"] == "Q40"
    a[0]["tendon"] = 2.e-6
    assert study.choose(a, b)["selected"] == "B40"
    a[0]["ground"] = None
    assert study.choose(a, b)["reason"] == "physical_checks"
    a, b = population(jerk=14.), population(jerk=12.)
    b[0]["released"] = b[1]["released"] = 0
    assert study.choose(a, b)["selected"] == "Q40"
    b[2]["released"] = 0
    assert study.choose(a, b)["selected"] == "B40"


def test_cohort_excess_is_soft_and_dimensions_share_one_vote():
    a, b = population(wrist95=12., jerk=10., float95=6.), population(wrist95=8., jerk=13., float95=8.)
    assert study.choose(a, b)["selected"] == "B40"
    assert study.choose(a, b)["votes"]["position"] == 1
    a[0]["ankle95"] = 13.
    assert study.choose(a, b)["reason"] == "mean_excess"
    assert study.choose(a, b)["selected"] == "Q40"
    result = study.choose(population(returnRad=-.8, phase95=None), population(returnRad=-.2))
    assert not result["components"]["returnRad"]["sign"] and not result["components"]["phase95"]["n"]
    assert result["reason"] == "default_on_tie"
