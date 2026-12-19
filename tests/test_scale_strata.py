"""Recording-balanced strata, explicit missing data and directional reversals on common team targets."""
import csv
import json
from copy import deepcopy

import numpy as np
import pytest

from roto import load_robot
from roto.quality.files import dump, export, load
from roto.quality.source import file_hash
from roto.retarget.clip import write_npz
from roto.scale import matched, strata
from roto.scale.counterfactual import known

BASE, TRIAL = "team/hierarchy", "r3/other"


def study():
    clips, trial, gap = {}, {}, {}
    for i, (dataset, delta, mm) in enumerate([
        ("amass", 1., -42.), ("amass", 2., -40.), ("amass", 4., 40.),
        ("boneseed", -5., -19.99), ("boneseed", -3., 0.),
        ("lafan", -5., 20.), ("lafan", -4., 39.99), ("lafan", -6., -22.)]):
        key = f"clip-{i}"
        n = 10000 if dataset == "amass" else 10
        common = dict(clip=key, dataset=dataset, frames=n, duration=(n-1)/120., policy="frozen", group="demo",
                      action="action", wrist95=5., ankle95=8., floatN=0, float95=0., suspects=0, longArcs=0,
                      kneeWindows=0, elbowWindows=0, pelvisDeg95=10., kneePos95=40.)
        clips[key] = dict(**common, method=BASE, base95=20., base99=30., passed=int(i < 3))
        trial[key] = dict(**common, method=TRIAL, base95=20.+delta, base99=29., passed=int(i >= 3))
        gap[key] = mm
    clips["clip-0"].update(float95=70., floatN=3)
    trial["clip-0"].update(float95=60., floatN=3)
    clips["clip-1"].update(float95=1., floatN=3)
    return dict(recordings={BASE: clips, TRIAL: dict(reversed(list(trial.items())))},
                samples=len(clips), split="dev", manifest_hash="input"), gap


def test_equal_recording_votes_detect_overall_improvement_masking_amass_regression():
    summary, gaps = study()
    before = deepcopy(summary)
    rows, pairs = strata.compare(summary, gaps, iterations=101)
    assert summary == before
    json.dumps([rows, pairs], allow_nan=False)
    assert [p["clip"] for p in pairs] == sorted(gaps)
    lookup = {(r["dataset"], r["band"], r["measure"]): r for r in rows}
    pooled = lookup[None, None, "base95"]
    assert pooled["median"] == -3.5 and pooled["better"] == 5 and pooled["worse"] == 3
    assert pooled["worst_clip"] == "clip-2" and pooled["worst_delta"] == 4.
    amass = lookup["amass", None, "base95"]
    assert amass["masked_median"] and amass["masked_mean"]
    assert amass["n"] == amass["worse"] == 3 and amass["median"] == 2.
    assert lookup["amass", None, "passed"]["masked_median"]
    assert not lookup["amass", None, "base99"]["masked_median"]
    assert not lookup["boneseed", None, "base95"]["masked_median"]
    assert lookup["amass", "[40,inf)", "base95"]["worse"] == 3
    assert lookup[None, "[20,40)", "base95"]["n"] == 3
    assert lookup[None, "[0,20)", "base95"]["n"] == 2
    assert [r["gap_mm"] for r in pairs[:3]] == [-42., -40., 40.]
    assert all(r["band"] == "[40,inf)" for r in pairs[:3])
    assert pairs[0]["delta_base95"] == 1.
    assert pairs[2]["baseline_float95"] is None
    empty = lookup["lafan", "[40,inf)", "base95"]
    assert empty["n"] == 0 and empty["median"] is empty["masked_median"] is empty["ci95_low"] is None
    contact = lookup["amass", None, "float95"]
    assert (contact["baseline_n"], contact["candidate_n"], contact["n"], contact["missing"]) == (2, 1, 1, 2)
    assert contact["median"] == -10.


def test_bootstrap_matches_original_paired_report_and_uses_no_candidate_for_binning():
    summary, gaps = study()
    rows, pairs = strata.compare(summary, gaps, edges=[32.], seed=4, iterations=411)
    other, _ = matched.compare(summary, seed=4, iterations=411)
    pooled = {r["measure"]: r for r in rows if r["band"] is None and r["dataset"] is None}
    for k, orig in other["methods"][TRIAL]["all"]["paired"].items():
        for key in ("median", "n", "better", "worse", "tied", "baseline_median", "candidate_median"):
            assert pooled[k][key] == orig[key]
        assert (pooled[k]["ci95_low"], pooled[k]["ci95_high"]) == tuple(orig["ci95"] or (None, None))
    for row in summary["recordings"][TRIAL].values():
        row.update(base95=1000., ownKnee95=99., ownBase95=.01)
    _, revised = strata.compare(summary, gaps, edges=[32.], iterations=0)
    assert [p["band"] for p in revised] == [p["band"] for p in pairs]
    assert all(p["delta_base95"] == 980. for p in revised)


@pytest.mark.parametrize("edges", [(), (0.,), (20., 20.), (2., 1.), (np.nan,), (-1.,)])
def test_reject_invalid_absolute_bins(edges):
    with pytest.raises(ValueError, match="boundaries"):
        strata.compare(*study(), edges=edges)


def test_reject_missing_mismatch_or_changed_clock():
    summary, gaps = study()
    with pytest.raises(ValueError, match="shared mismatch"):
        strata.compare(summary, dict(list(gaps.items())[1:]))
    with pytest.raises(ValueError, match="invalid mismatch"):
        strata.compare(summary, gaps | {"clip-0": np.nan})
    summary["recordings"][TRIAL]["clip-1"]["frames"] += 1
    with pytest.raises(ValueError, match="clock"):
        strata.compare(summary, gaps)


def fixture(run):
    r = load_robot("unitree_g1")
    q = np.tile(r.bind_qpos, (7, 1))
    plan = known(r, q)
    m = plan.motion
    m.meta.update(start=0, stop=7, realtime_fps=120.)
    record = m.meta["record"]
    record.update(id="clip-0", dataset="amass", group="demo", action="action", split="dev")
    root = run/"clip-0"
    root.mkdir(parents=True)
    m.save(root/"human.npz")
    team = plan.xyz.copy()
    v = team[:, 7:9]-team[:, 4:6]
    team[:, 7:9] -= .043*v/np.linalg.norm(v, axis=-1, keepdims=True)
    team[0, 7] += 2.  # isolated glitch tests median instead of the average
    g1 = np.linalg.norm(plan.xyz[0, 4]-plan.xyz[0, 1])+np.linalg.norm(plan.xyz[0, 7]-plan.xyz[0, 4])
    write_npz(root/"targets.npz", time=m.time, source_frame=m.source_frame,
              team=team, native=plan.xyz, r3=plan.xyz, rotations=plan.rot)
    dump(root/"input.json", dict(input_record=record, human_sha256=file_hash(root/"human.npz"),
                                 targets_sha256=file_hash(root/"targets.npz"),
                                 maps=dict(team=dict(scale=.77, human_leg_m=(g1-.043)/.77, g1_leg_m=g1))))
    summary, _ = study()
    summary.update(samples=1)
    for name, records in summary["recordings"].items():
        scale, tag = name.split("/")
        output = root/scale/(tag+".npz")
        export(output, q, m, r, {})
        row = records["clip-0"]
        row.update(frames=7, duration=m.time[-1], exported=file_hash(output))
        summary["recordings"][name] = {"clip-0": row}
    dump(run/"summary.json", summary)
    return root


def test_cli_reconstructs_signed_leg_gap_and_verifies_exact_trajectory(tmp_path):
    run, dest = tmp_path/"run", tmp_path/"report"
    root = fixture(run)
    command = [str(run/"summary.json"), str(dest), "--run", str(run), "--methods", TRIAL, "--iterations", "0"]
    strata.main(command)
    summary = load(dest/"summary.json")
    assert summary["sources"]["clip-0"]["mismatch_mm"] == pytest.approx(-43.)
    with (dest/"pairs.csv").open(encoding="utf-8-sig") as f:
        row, = csv.DictReader(f)
    assert row["band"] == "[40,inf)" and float(row["delta_base95"]) == 1.
    assert (dest/"strata.csv").is_file() and (dest/"pelvis.csv").is_file()
    with pytest.raises(SystemExit):
        strata.main(command)
    args = [command[0], str(tmp_path/"other"), *command[2:]]
    meta = load(root/"input.json")
    meta["maps"]["team"]["scale"] = 1.
    dump(root/"input.json", meta)
    with pytest.raises(ValueError, match="mapping"):
        strata.main(args)
    with (root/"r3"/"other.npz").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="summary differs"):
        strata.main(args)
    assert not (tmp_path/"other").exists()
