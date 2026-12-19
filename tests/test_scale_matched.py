"""Common-target matching, paired recording bootstrap and conditionally observable quantities."""
import csv
import json
from copy import deepcopy

import numpy as np
import pytest

from roto.quality.files import load
from roto.quality.source import file_hash
from roto.scale import matched, tables

BASE = "team/hierarchy"
TRIAL = "r3/bounded-lm"


def study():
    before, after = {}, {}
    old = [(8., 9.), (11., 12.), (7., 8.), (6., 7.), (12., 9.), (20., 3.)]
    new = [(10., 10.), (13., 14.), (12.01, 15.), (10., 16.), (18., 8.), (18., 9.)]
    for i, (a, b) in enumerate(zip(old, new)):
        name = f"rec-{i}"
        frames = 120 + 100*i
        common = {k: None for k in tables.PAIRED}
        common.update(clip=name, frames=frames, duration=(frames-1)/120., policy="g1", dataset="fixture",
                      suspects=0, longArcs=0, elbowWindows=0, kneeWindows=0, peaks=0, miss=0,
                      speedEvents=0, speedMissing=0, floatN=0, touchN=0, touchWindows=0, touch95=0.)
        before[name] = dict(common, method=BASE, wrist95=a[0], ankle95=a[1], passed=int(i >= 2), jerk=100.)
        after[name] = dict(common, method=TRIAL, wrist95=b[0], ankle95=b[1], passed=int(i not in (3, 5)),
                           jerk=100.+[0., .5e-6, -4., -2., 3., 9.][i], ownW95=.01, ownA95=.01)
    after["rec-1"]["longArcs"] = 1
    after["rec-2"]["elbowWindows"] = 1
    before["rec-0"].update(touch95=9., touchN=3, touchWindows=1)
    after["rec-0"].update(touch95=7., touchN=3, touchWindows=1)
    before["rec-1"].update(touch95=3., touchN=6, touchWindows=1)
    after["rec-2"].update(touch95=5., touchN=4, touchWindows=1)
    return dict(split="dev", manifest_hash="fixture", samples=len(old),
                recordings={BASE: before, TRIAL: dict(reversed(list(after.items())))})


def test_all_and_sensitivity_match_existing_common_reference_filters():
    data = study()
    original = deepcopy(data)
    report, ledger = matched.compare(data, iterations=200)
    assert data == original
    result = report["methods"][TRIAL]
    first = result["all"]
    assert first["n"] == 6 and first["ids"] == sorted(data["recordings"][BASE])
    assert len(ledger) == 18
    assert first["totals"]["candidate_passed"] == 4
    assert first["totals"]["candidate_clear"] == 3 and first["totals"]["candidate_screened"] == 2
    subset = result["sensitivity"]
    assert [subset[s]["both"] for s in ("0", "2", "5")] == [2, 3, 4]
    assert subset["0"]["wrist"] == subset["0"]["ankle"] == 3
    assert subset["0"]["ids"] == ["rec-0", "rec-5"]
    both = result["symmetric"]
    assert both["ids"] == ["rec-0"] and both["eligible"] == 6
    assert both["baseline_in_band"] == 3 and both["candidate_in_band"] == 1
    assert both["baseline_in_band_screened"] == 2 and both["candidate_in_band_screened"] == 1
    assert both["totals"]["baseline_screened"] == 0 and both["totals"]["candidate_screened"] == 1
    assert {r["clip"] for r in ledger if r["symmetric"]} == {"rec-0"}
    assert subset["0"]["fraction"] == pytest.approx(1/3)
    assert subset["2"]["totals"]["candidate_passed"] == 2
    assert subset["2"]["totals"]["candidate_screened"] == 1
    assert subset["5"]["ids"] == ["rec-0", "rec-1", "rec-2", "rec-5"]
    # Even a tiny error on the candidate's own targets cannot admit unmatched common targets.
    assert all(not row["both"] for row in ledger if row["clip"] in ("rec-3", "rec-4"))
    legacy = tables.paired(data["recordings"][BASE], data["recordings"][TRIAL], iterations=200)
    for s, value in legacy["sensitivity"].items():
        assert value == dict(n=subset[s]["n"], passed=subset[s]["totals"]["candidate_passed"])
    for key in ("wrist95", "ankle95", "jerk", "longArcs"):
        for field, x in legacy["paired"][key].items():
            assert first["paired"][key][field] == pytest.approx(x)


def test_missing_contacts_and_unobservable_branch_windows_are_never_ties():
    data = study()
    data["recordings"][TRIAL]["rec-0"]["kneeWindows"] = None
    report, _ = matched.compare(data)
    json.dumps(report, allow_nan=False)
    group = report["methods"][TRIAL]["all"]
    touch = group["paired"]["touch95"]
    assert touch["n"] == 1 and touch["missing"] == 5
    assert touch["baseline_n"] == touch["candidate_n"] == 2
    assert touch["median"] == -2. and touch["better"] == 1 and not touch["tied"]
    assert group["totals"]["candidate_screened_n"] == group["paired"]["screened"]["n"] == 5
    for metric in ("slide95", "float95", "speedMissing", "miss"):
        row = group["paired"][metric]
        assert row["median"] is None and row["ci95"] == []
        assert row["better"] == row["tied"] == row["worse"] == row["n"] == 0


def test_orientation_of_effects_tie_tolerance_and_matched_bootstrap():
    report, _ = matched.compare(study(), seed=88, iterations=1097)
    paired = report["methods"][TRIAL]["all"]["paired"]
    jerk = paired["jerk"]
    assert jerk["better"] == jerk["worse"] == jerk["tied"] == 2
    passed = paired["passed"]
    assert passed["better"] == passed["worse"] == 2 and passed["preferable"] == "higher"
    # Equal weights despite >5x variation in recording lengths.
    delta = np.array([0., .5e-6, -4., -2., 3., 9.])
    ids = np.random.default_rng(88).integers(0, 6, size=(1097, 6))
    medians = np.array([np.median(delta[row]) for row in ids])
    np.testing.assert_allclose(jerk["ci95"], np.percentile(medians, [2.5, 97.5]), atol=1.e-12)
    assert jerk["median"] == pytest.approx(np.median(delta))
    assert paired["wrist95"]["median"] != paired["wrist95"]["candidate_median"]-paired["wrist95"]["baseline_median"]


def test_empty_or_incomplete_endpoint_subset_still_has_all_recordings_in_primary_table():
    data = study()
    for row in data["recordings"][TRIAL].values():
        row["ankle95"] = 100.
    data["recordings"][TRIAL]["rec-0"]["wrist95"] = None
    report, coverage = matched.compare(data, iterations=0)
    method = report["methods"][TRIAL]
    assert method["all"]["n"] == 6 and method["all"]["paired"]["wrist95"]["n"] == 5
    assert method["all"]["paired"]["jerk"]["ci95"] == []
    for group in method["sensitivity"].values():
        assert group["eligible"] == 5 and group["both"] == 0 and group["n"] == 0
        assert group["paired"]["jerk"]["n"] == 0 and group["paired"]["jerk"]["median"] is None
    assert all(r["both"] is None for r in coverage if r["clip"] == "rec-0")
    json.dumps(coverage, allow_nan=False)


@pytest.mark.parametrize("key", ("clip", "duration", "method", "dataset", "frames", "policy", "absent"))
def test_reject_unmatched_evidence(key):
    data = study()
    if key == "absent":
        del data["recordings"][TRIAL]["rec-0"]
    else:
        data["recordings"][TRIAL]["rec-0"][key] = "unpaired"
    with pytest.raises(ValueError):
        matched.compare(data)


def test_command_and_auditable_ledgers(tmp_path):
    src, out = tmp_path/"summary.json", tmp_path/"result"
    data = study()
    src.write_text(json.dumps(data))
    original = file_hash(src)
    cmd = [str(src), str(out), "--methods", TRIAL, "--iterations", "50", "--seed", "23"]
    matched.main(cmd)
    info = load(out/"matched.json")
    assert file_hash(src) == info["summary_sha256"] == original
    assert info["seed"] == 23
    for name, length in (("coverage", 18), ("all", len(matched.MEASURES)), ("symmetric", len(matched.MEASURES)),
                         ("sensitivity", 3*len(matched.MEASURES))):
        with (out/(name+".csv")).open(encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == length and all(r["method"] == TRIAL for r in rows)
        if name != "coverage":
            assert all(int(r["better"])+int(r["worse"])+int(r["tied"]) == int(r["n"]) for r in rows)
    with pytest.raises(FileExistsError):
        matched.main(cmd)
