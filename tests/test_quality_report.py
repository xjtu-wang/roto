"""The denominator includes missing, unresolved and failed recordings."""
import numpy as np
import pytest

from roto.quality.metrics import repairs, summarize
from roto.quality.report import native_source


def row(name, values):
    r = dict(clip=name, status="pass", events=[], frames=30, duration_s=1.,
             metrics=dict(quiet_rms_rad_s=1., self_max_mm=0., ground_max_mm=0.), peaks=[], supports=[])
    return dict(id=name, record=r, samples=dict(end_mm=np.array(values), quiet_count=len(values),
                float_mm=np.empty(0)), seconds=2., dense=dict(r))


def test_missing_fallback_and_unreviewed_stay_distinct():
    a, b = row("a", [1.]), row("b", [3., 3., 3.])
    b["record"]["metrics"]["quiet_rms_rad_s"] = 2.
    b["record"]["events"] = [dict(clip="b", kind="branch", review="pending", peak=6, value=2., severity="review")]
    b["record"]["status"] = "review"
    b["dense"]["status"] = "review"
    missing = dict(id="c", status="error")
    fallback = dict(id="d", record=dict(fallback=True, status="unresolved"))
    total = summarize([a, b, missing, fallback], .7, {"a"})
    assert (total["inputs"], total["evaluated"], total["passed"], total["dense_passed"]) == (4, 2, 1, 1)
    assert total["missing"] == total["fallback"] == 1
    assert total["end_p50_mm"] == 3. and total["quiet_rms_rad_s"] == pytest.approx(np.sqrt(13 / 4))
    assert total["added_cm"] is None and total["peak_retained"] is None
    assert total["branch_confirmed"] is None and total["branch_pending"] == 1
    assert total["fast_reviewed"] == 1 and total["fast_false_rate"] == 0.


def test_attempts_count_targets_and_collateral_separately():
    log = dict(status="failed", seconds=12., rejected=0, stop="time_limit", remaining=1, new_severe=[], regressions=[],
               attempts=[dict(accepted=True, candidates=[dict(accepted=False, reasons=["new_or_moved:ground:leg"]),
                                                         dict(accepted=True, reasons=[])])],
               events=[dict(kind="ground", state="cleared", attempted=True),
                       dict(kind="ground", state="cleared", attempted=False),
                       dict(kind="slip", state="unchanged", attempted=True)])
    s = repairs([dict(repair=log)])
    assert s["kinds"]["ground"]["attempted"] == s["kinds"]["ground"]["collateral"] == 1
    assert s["cleared"] == 1 and s["seconds_per_cleared"] == 12.
    assert s["rejected_exports"] == 1 and s["blocked_migrations"] == 1
    assert s["rolled_back"] == 0


def test_candidate_labels_keep_native_pass_identity():
    picks = dict(labels=["native", "locked"], native_pick=[1, 0], v1b_pick=[0, 1])
    assert native_source(picks, "v0", 0) == "native/reverse"
    assert native_source(picks, "v1b", 1) == "locked"
