import numpy as np
import pytest

from roto.g1 import r3_select as sel
from roto.g1.r3_metrics import Reading
from roto.g1.r3_solver import trigger
from roto.scale.decision import SCALES

N = 360
H = np.zeros((N, 29))


def trial(method="base", **updates):
    row = dict.fromkeys((*SCALES, *sel.EXTRA, *sel.SIGNALS), 0.)
    row.update(clip="x", frames=N, duration=(N-1)/120., scale="r3", source="one", policy="fixed",
               goal_hash="goal", method="r3/"+method, exported="hash-"+method, speedMissing=0,
               issues={}, ground=0., self=0., velocity=0., limit=0., tendon=0., world=0, passed=1,
               local=0, detour=0, excess=0, longArcs=0, suspects=0, elbowWindows=0, flagged={},
               evidence={}, screened=1, wrist95=9.99, jerk=100.)
    row.update(updates)
    row.update(ownW95=row["wrist95"], ownA95=row["ankle95"], ownBase95=row["base95"], ownRelW95=row["relativeW95"],
               ownRelA95=row["relativeA95"])
    traces = dict(q=H.copy(), arc=np.zeros((N, 2, 4)), elbowVectors=np.zeros((N, 2, 3)),
                  swivel=np.zeros((N, 4)), observable=np.ones((N, 4), dtype=bool))
    return Reading(row, traces, {})


def test_angular_retry_and_position_is_soft():
    a = trial(handExtra=2.)
    b = trial("less", wrist95=10.01)
    assert trigger(a.row) == {"handExtra": 2.}
    assert sel.decide(a, [b], H)[0] is b
    b.row["team_wrist95"] = 2500.
    assert sel.decide(a, [b], H)[0] is b
    b.row["wrist95"] = 2500.
    with pytest.raises(ValueError):
        sel.decide(a, [b], H)


def test_candidate_cannot_invalidate_screen_or_geometry():
    a = trial(handExtra=3., jerk=450.)
    b = trial("bad", flagged={"slip": 1}, screened=0)
    c = trial("worse", self=3.)
    picked, log = sel.decide(a, [b, c], H)
    assert picked is a
    assert "lost_screen" in log["scores"][1]["reasons"]
    assert "self" in log["scores"][2]["reasons"]


def test_no_new_return_on_other_hand():
    a, b = trial(handExtra=2.1), trial("moved", handExtra=1.8)
    a.traces["arc"][120:, 0, 3] = 2.1
    b.traces["arc"][120:, 1, 3] = 1.8
    assert "new_hand_excursion" in sel.reasons(a, b, H)
    b.traces["arc"][:] = a.traces["arc"]
    b.row["returnRad"] = 2.
    a.row["returnRad"] = 2.2
    a.traces["q"][40:72, 25] = 1.1
    b.traces["q"][160:192, 25] = 1.
    assert "new_hinge_return" in sel.reasons(a, b, H)


def test_moving_residual_behind_lost_elbow_mask():
    a, b = trial(), trial("masked")
    for s in a.traces, b.traces:
        s["swivel"][60:110, 0] = 145.
        s["elbowVectors"][60:110, 0, 2] = 115.
    b.traces["observable"][60:110, 0] = False
    assert sel.elbow_migration(a, b) == ["unverified_elbow_left"]
    b.traces["swivel"][60:110, 0] = 45.
    b.traces["elbowVectors"][60:110, 0, 2] = 30.
    assert not sel.elbow_migration(a, b)
    b.traces["swivel"][30:46, 1] = 125.
    b.traces["elbowVectors"][30:46, 1, 2] = 143.
    assert sel.elbow_migration(a, b) == ["new_opposite_right"]


def test_no_op_and_no_change_if_not_triggered():
    a = trial()
    b = trial("lower", wrist95=0.)
    assert sel.decide(a, [b], H)[0] is a
    assert sel.decide(a, [], H)[0] is a
    b.row["goal_hash"] = "bad"
    with pytest.raises(ValueError):
        sel.decide(a, [b], H)


def test_whole_arm_credit_and_control_trial_isolation():
    from roto.g1.r3_gate import axis_checks, panels
    records = [dict(side=s, start=1, stop=j, cancellation=val)
               for s, j, val in (("right", 20, 1.), ("left", 350, .1), ("right", 350, 2.))]
    progress = [dict(r, cancellation=r["cancellation"]*.6) for r in records]
    assert axis_checks(records, progress) == []
    assert axis_checks(records, [progress[0], *records[1:]]) == ["weak_axis_full"]
    assert axis_checks(records, [records[0], *progress[1:]]) == ["weak_axis_local"]
    base = trial(handExtra=1.6)
    alternate = trial("axis", handExtra=.5)
    more = trial("continued", handExtra=.1)
    panel = panels(base, {"axis": alternate, "more": more}, H, compare=True,
                   axis=dict(pre=records, post=progress))
    assert panel["selected"] == dict(full="axis", axis="axis", more="more", seed="base", noaxis="base", cue="base")
    rejected = panels(base, {"axis": alternate}, H, axis=dict(pre=records, post=records))
    assert rejected["selected"]["full"] == "base"
    assert "weak_axis_local" in rejected["scores"]["axis"]["reasons"]
