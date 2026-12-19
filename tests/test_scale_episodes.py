"""One-to-one export evidence matching, including temporal displacement and lost swivel observability."""
import csv
import json
from copy import deepcopy
from itertools import permutations

import numpy as np
import pytest

from roto import load_robot
from roto.quality.files import dump, export, load
from roto.quality.source import file_hash
from roto.retarget.clip import write_npz
from roto.scale import episodes as ep
from roto.scale.counterfactual import known


def event(k, *, a=0, b=30, kind="excess", part="left_arm", value=2.):
    return dict(kind=kind, part=part, start=a, peak=k, stop=b, magnitude=value)


def test_maximum_cardinality_first_even_if_nearest_would_steal_the_only_neighbour():
    t = np.arange(31)/120.
    old, new = [event(8), event(15)], [event(9, value=3.), event(0)]
    before, after = deepcopy(old), deepcopy(new)
    result = ep.pair(old, new, t, source_frame=np.arange(len(t))*.25)
    assert [(r["baseline_peak"], r["candidate_peak"]) for r in result] == [(8, 0), (15, 9)]
    assert result[1]["magnitude_delta"] == 1.  # magnitude is not a match condition
    assert result[1]["peak_delta_ms"] == pytest.approx(-50.)
    assert result[1]["candidate_peak_source_frame"] == 2.25
    assert result == ep.pair(old[::-1], new[::-1], t, source_frame=np.arange(len(t))*.25)
    assert (before, after) == (old, new)
    json.dumps(result, allow_nan=False)


def test_brute_force_minimum_cost_across_partial_matches_and_duplicates():
    t = np.arange(31)/120.
    rng = np.random.default_rng(750)
    for _ in range(30):
        a, b = rng.integers(0, 31, size=(2, 4))
        result = ep.pair([event(k) for k in a], [event(k) for k in b], t)
        actual = [r for r in result if r["status"] == "retained"]
        valid = []
        for perm in permutations(b):
            delta = np.abs(a-perm)
            valid.append((int(np.sum(delta > 9)), int(np.sum(delta[delta <= 9]))))
        shifts = sum(abs(r["candidate_peak"]-r["baseline_peak"]) for r in actual)
        assert (4-len(actual), shifts) == min(valid)
        assert len(result) == 8-len(actual)


@pytest.mark.parametrize("fps,steps,retained", [(120., 9, True), (120., 10, False), (60., 5, False),
                                               (30., 2, True), (30., 3, False)])
def test_inclusive_overlap_and_exact_physical_time(fps, steps, retained):
    t = np.arange(31)/fps
    old = [event(1, b=4)]
    new = [event(1+steps, a=min(4, 1+steps))]
    result = ep.pair(old, new, t)
    assert (len(result) == 1) == retained
    if retained:
        assert result[0]["overlap_frames"] == 5-min(4, 1+steps)
    else:
        assert {r["status"] for r in result} == {"added", "disappeared"}
    # Nearby peaks do not compensate for disjoint windows.
    assert len(ep.pair([event(3, b=3)], [event(4, a=4)], t)) == 2


def test_chain_and_type_are_distinct_even_for_identical_peaks():
    old = [event(4), event(4, kind="world"), event(4, kind="detour")]
    new = [event(4, part="right_arm"), event(4, kind="subphase"), event(4, kind="local")]
    rows = ep.pair(old, new, np.arange(31)/120.)
    assert ep._counts(rows) == dict(retained=0, added=3, disappeared=3, baseline_n=3, candidate_n=3)
    assert ep.pair([], [], np.arange(31)/120.) == []
    assert ep.pair([old[0]], [], np.arange(31)/120.)[0]["status"] == "disappeared"


def test_unobservable_elbow_is_not_assumed_to_have_returned_to_the_source():
    t = np.arange(31)/120.
    mask = np.ones((2, len(t), 4), dtype=bool)
    mask[1, 3:14, 0] = False
    mask[0, 6:10, 3] = False
    rows = ep.pair([event(9, a=3, b=13, kind="elbow")],
                   [event(8, a=6, b=13, kind="knee", part="right_leg")], t, strict=mask)
    lost, added = rows
    assert lost["unit"] == "deg" and lost["common_strict_fraction"] == 0.
    assert lost["baseline_strict_fraction"] == 1. and lost["candidate_strict_fraction"] == 0.
    assert added["common_strict_fraction"] == .5 and added["candidate_strict_fraction"] == 1.
    assert added["status"] == "added" and lost["status"] == "disappeared"


def test_extract_all_channels_only_from_the_final_export():
    source = dict(start=1., stop=22, peak=3, part="left_arm")
    report = dict(events=[dict(**source, kind="branch", value=2., evidence=dict(joint="joint")),
                          dict(**source, kind="slip")], branch_review=[dict(**source, travel_rad=1.8)])
    stage = dict(events=[dict(**source, reason=k, excursion=2.) for k in (*ep.REVIEW, "active_source")],
                 long=[dict(**source, excursion=2.5)], candidates=3)
    swivel = dict(strict=dict(windows=[dict(**source, peak_deg=102.),
                                       dict(source, peak_deg=140., part="right_leg")]))
    audit = dict(stages=dict(initial=stage, refined=stage, export=stage), swivel=swivel)
    windows = ep.collect(report, audit)
    assert tuple(w["kind"] for w in windows) == ep.KINDS
    assert windows[0]["joint"] == "joint"
    assert ep._counts(ep.pair(windows, windows, np.arange(31)/120.))["retained"] == len(ep.KINDS)
    stage["candidates"] = 4
    with pytest.raises(ValueError, match="number"):
        ep.collect(report, audit)


def test_reject_ambiguous_clocks_and_windows():
    t = np.arange(31)/120.
    for item in (event(10, a=14), event(31), event(4.5), event(2, kind="worlds"),
                 event(1, part="right_leg", kind="elbow"), event(1, value=np.inf)):
        with pytest.raises(ValueError):
            ep.pair([item], [], t)
    with pytest.raises(ValueError, match="clock"):
        ep.pair([], [], np.zeros(4))
    with pytest.raises(ValueError, match="masks"):
        ep.pair([], [], t, strict=np.ones((2, 31, 4)))


def recording(run):
    r = load_robot("unitree_g1")
    q = np.tile(r.bind_qpos, (31, 1))
    plan = known(r, q)
    m = plan.motion
    m.meta.update(start=0, stop=31, realtime_fps=120.)
    rec = m.meta["record"]
    rec.update(id="x", dataset="fixture")
    root = run/"x"
    root.mkdir(parents=True)
    m.save(root/"human.npz")
    source = file_hash(root/"human.npz")
    write_npz(root/"targets.npz", time=m.time, source_frame=m.source_frame,
              native=plan.xyz, r3=plan.xyz, team=plan.xyz, rotations=plan.rot)
    dump(root/"input.json", dict(input_record=rec, human_sha256=source, targets_sha256=file_hash(root/"targets.npz")))
    folder = root/"team"
    for tag, peaks in (("base", [2, 20]), ("candidate", [2, 30])):
        file = folder/(tag+".npz")
        export(file, q, m, r, {})
        digest = file_hash(file)
        meta = dict(method=tag, scale="team", source_hash=source)
        dump(file.with_suffix(".json"), dict(**meta, output_sha256=digest, input_record=rec))
        data = folder/"review"/file.name
        write_npz(data, time=m.time, source_frame=m.source_frame)
        review = data.with_suffix(".json")
        dump(review, dict(**meta, clip="x", frames=len(q), policy="policy", model_sha256="g1",
                          trace_sha256=file_hash(data), export_sha256=digest, events=[], branch_review=[]))
        mask = folder/"checked"/file.name
        write_npz(mask, swivel_strict=np.ones((len(q), 4), dtype=bool))
        windows = [dict(event(k), reason="excess", excursion=2.) for k in peaks]
        stage = dict(candidates=2, events=windows, long=[])
        dump(mask.with_suffix(".json"), dict(record=rec, source=digest, review_hash=file_hash(review),
                                             trace_hash=file_hash(mask), stages=dict(export=stage),
                                             swivel=dict(strict=dict(windows=[]))))
    return folder


def test_cli_exposes_relocation_even_when_counts_are_unchanged(tmp_path):
    run, out = tmp_path/"run", tmp_path/"report"
    folder = recording(run)
    args = [str(run), str(out), "--label", "checked", "--methods", "team/base", "team/candidate"]
    ep.main(args)
    summary = load(out/"summary.json")
    counts = summary["totals"]["team/candidate"]["by_kind"]["excess"]
    assert counts == dict(baseline_n=2, candidate_n=2, retained=1, added=1, disappeared=1)
    for key, peak in zip(ep.STATUS, (2, 30, 20)):
        with (out/(key+".csv")).open(encoding="utf-8-sig") as f:
            entry, = csv.DictReader(f)
        assert entry["status"] == key and int(entry["candidate_peak"] or entry["baseline_peak"]) == peak
    with pytest.raises(SystemExit):
        ep.main(args)
    with (folder/"checked"/"base.npz").open("ab") as f:
        f.write(b"changed")
    other = tmp_path/"invalid"
    with pytest.raises(ValueError, match="damaged"):
        ep.main([str(run), str(other), "--label", "checked", "--baseline", "team/base", "--methods", "team/candidate"])
    assert not other.exists()
