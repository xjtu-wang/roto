"""The selection rule must not silently exchange one recording's defect for a different one."""
import pytest

from roto.scale.decision import SCALES, choose, displaced, evidence, loss, needs_retry, reasons


def trial(method="team/main", **changes):
    x = dict.fromkeys(SCALES, 0.)
    x.update(method=method, clip="one", frames=721, duration=6., policy="v1", source="same", scale="team",
             ground=.05, self=0., velocity=0., limit=0., tendon=0., local=0, world=0, detour=0, excess=0,
             suspects=0, longArcs=0, issues={}, speedMissing=0, passed=True, evidence={}, wrist95=9.999, jerk=500.)
    return dict(x, **changes)


def test_smooth_end_tradeoff_and_replay():
    original = trial()
    assert not needs_retry(original) and needs_retry(trial(suspects=1))
    soft = trial("team/soft", wrist95=10.001, jerk=400.)
    assert not reasons(original, soft)
    assert 0. < loss(soft)["wrist95"] - loss(original)["wrist95"] < .001
    assert choose(original, [soft])[0] == "team/soft"
    assert choose(original, [trial("team/same")])[0] == "team/main"
    for field in ("source", "clip", "policy", "duration", "frames", "scale"):
        with pytest.raises(ValueError):
            choose(original, [dict(soft, **{field: "other"})])


@pytest.mark.parametrize("defect,label", [
    (dict(issues={"touch": 1}), "new_touch"), (dict(ground=1.01), "ground"),
    (dict(self=.5), "self"), (dict(limit=.0001), "limit"), (dict(speedMissing=1), "missed_speed"),
    (dict(velocity=.0001), "velocity"), (dict(ground=None), "unknown_ground"),
    (dict(planted95=10.), "planted95"), (dict(local=1), "more_suspects")])
def test_absolute_and_relative_vetoes(defect, label):
    base = trial()
    selected, history = choose(base, [trial("team/alt", wrist95=0., jerk=0., **defect)])
    assert selected == base["method"] and label in history[-1]["reasons"]


def test_pair_events_across_whole_clip():
    def events(rows):
        raw = [dict(start=a, stop=b, peak=p, part=part, reason=reason, excursion=r)
               for a, b, p, part, reason, r in rows]
        return evidence(dict(speed_peaks=[], events=[], branch_review=[]),
                        dict(stages=dict(export=dict(events=raw, long=[]))))
    first = (245, 293, 251, "left_arm", "local", 2.4)
    a = events([first])
    for proposal in [(447, 495, 458, "left_arm", "local", 2.28),  # same chain, later
                     (245, 293, 251, "right_arm", "local", 1.5),
                     (245, 293, 251, "left_arm", "detour", 1.5),
                     (245, 293, 251, "left_arm", "local", 2.6)]:
        assert displaced(a, events([proposal]), 120.)
    assert displaced(events([first, (447, 495, 458, *first[3:])]), events([first, first]), 120.)
    assert not displaced(a, events([(245, 293, 254, *first[3:])]), 120.)
    assert not displaced(a, {}, 120.)
    # One new event fits both predecessors, the other only the first. Require an injective match.
    assert not displaced(events([first, (245, 293, 265, *first[3:])]),
                         events([(245, 293, 259, *first[3:]), first]), 120.)


def test_speed_and_world_windows_stay_separate():
    item = dict(start=4, stop=40, peak=24, part="left_arm")
    physical = dict(branch_review=[dict(item, travel_rad=2.)],
                    events=[dict(item, kind="touch"), dict(item, kind="branch", value=2.)],
                    speed_peaks=[dict(hit=False, end=1, frame=2)])
    empty = dict(stages=dict(export=dict(events=[], long=[])))
    old = evidence(physical, empty)
    moved = evidence(dict(physical, speed_peaks=[dict(hit=False, end=1, frame=3)]), empty)
    assert displaced(old, moved, 120.) == ["unmatched_speed_1"]
    assert len(displaced({}, old, 120.)) == 4


def test_better_wrist_alone_cannot_claim_a_branch_repair():
    original = trial(suspects=1, local=1, worstLocal=2.3)
    other = dict(original, method="team/alt", wrist95=1., worstLocal=2.21)
    assert "no_target_reduction" in reasons(original, other)
    assert choose(original, [other])[0] == original["method"]
    assert choose(original, [dict(other, worstLocal=1.8)])[0] == other["method"]


def test_preserve_crossing_at_same_event():
    x = dict(start=14, stop=34, sign=1, ordered_kept=10, added=0, wrong=0, strong_kept=8)
    before = trial(crossings=[x])
    for after in (dict(x, added=2), dict(x, wrong=1), dict(x, strong_kept=6), dict(x, ordered_kept=8)):
        assert "crossing_regression" in reasons(before, trial(crossings=[after]))
    with pytest.raises(ValueError):
        reasons(before, trial(crossings=[]))


def test_reducing_long_travel_without_losing_the_event():
    old = trial(longArcs=1, worstLong=3.1, evidence={("long_arc", "left_arm"): [(100, 225, 158, 3.1)]})
    new = trial("team/alt", longArcs=1, worstLong=1.8,
                evidence={("long_arc", "left_arm"): [(100, 225, 158, 1.8)]})
    assert choose(old, [new])[0] == "team/alt"
    assert "larger_long_excursion" in reasons(new, old)
    assert loss(old) == loss(dict(old, worstLocal=2.8))

def test_static_opposite_elbow_is_independent_of_a_jump():
    e = dict(part="left_arm", start=186, stop=241, peak=199, peak_deg=115.)
    events = evidence(dict(events=[], speed_peaks=[], branch_review=[]),
                      dict(stages=dict(export=dict(long=[], events=[])), swivel=dict(strict=dict(windows=[e]))))
    old = trial(elbowWindows=1, evidence=events)
    new = trial("team/restored", elbowWindows=0)
    assert needs_retry(old)
    assert choose(old, [new])[0] == "team/restored"
    assert "unmatched_elbow_left_arm" in reasons(new, old)
