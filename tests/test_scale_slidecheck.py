"""Independent contact diagnostics on known support motions and actual G1 exports."""
import csv

import numpy as np
import pytest

from roto import load_robot
from roto.quality.files import dump, export, load
from roto.quality.replay import source_soles
from roto.quality.source import file_hash
from roto.retarget.clip import write_npz
from roto.scale import slidecheck as sc
from roto.scale.counterfactual import known
from roto.scale.targets import construct


def test_same_speed_in_reverse_is_not_faithful():
    t = np.array([0., .03, .07, .10, .15])
    x = np.outer(t, [.3, -.4])
    v = sc.interval(t, x+1., 20.-x)
    assert v["source_net_mm"] == pytest.approx(75.)
    assert v["actual_net_mm"] == pytest.approx(75.)
    assert v["along_mm"] == pytest.approx(-75.)
    assert v["direction_deg"] == pytest.approx(180.)
    assert v["net_error_mm"] == pytest.approx(150.)
    assert v["max_drift_mm"] == pytest.approx(150.)
    assert v["max_added_mm"] == pytest.approx(0., abs=1.e-10)
    assert v["velocity_rms_m_s"] == pytest.approx(1.)
    for key in ("speed_mae_m_s", "source_jitter_mm", "actual_jitter_mm", "jitter_error_mm", "path_error_mm"):
        assert v[key] == pytest.approx(0., abs=1.e-10)
    flat = sc.interval(t, x, np.zeros_like(x))
    assert flat["direction_deg"] is None and flat["along_mm"] == 0.
    assert flat["path_bias_mm"] == pytest.approx(-75.)


def test_round_trip_and_jitter_on_a_nonuniform_clock():
    t = np.array([0., .01, .03, .04, .07])
    x = np.zeros((len(t), 2))
    y = x.copy()
    y[2] = (.003, -.004)
    out = sc.interval(t, x, y)
    assert out["actual_net_mm"] == out["net_error_mm"] == 0.
    assert out["direction_deg"] is None and out["along_mm"] is None
    assert out["actual_path_mm"] == pytest.approx(10.)
    assert out["max_drift_mm"] == pytest.approx(5.)
    assert out["peak_jitter_mm"] == pytest.approx(10.)
    assert out["peak_jitter_frame"] == out["peak_jitter_error_frame"] == 2
    assert out["jitter_error_mm"] == pytest.approx(np.sqrt(np.mean(np.square([10./3., 10., 7.5]))))
    same = sc.interval(t, y, y)
    assert same["actual_jitter_mm"] > 0. and same["jitter_error_mm"] == 0.
    two = sc.interval(t[:2], x[:2], x[:2])
    assert two["peak_jitter_mm"] is None and two["jitter_error_mm"] is None


def _feet(t):
    p = np.zeros((len(t), 2, 4, 3))
    p[:, 1, :, 2] = .2
    p[:, :, :2, 0] = -.18
    p[:, :, 1::2, 1] = .03
    return p


def test_pivot_about_a_planted_toe_keeps_the_rotating_heel():
    t = np.arange(61)/120.
    p = _feet(t)
    a = np.pi*t
    c, s = np.cos(a), np.sin(a)
    rotate = np.array([[c, -s], [s, c]]).transpose(2, 0, 1)
    p[:, 0, :, :2] = p[:, 0, :, :2]@rotate.transpose(0, 2, 1)
    methods = {"correct": p, "frozen": _feet(t)}
    rows = sc.measure(t, p, methods)
    found = {(r["method"], r["part"]): r for r in rows}
    heel = found["correct", "left_heel_inner"]
    assert heel["mode"] == "slide" and heel["toe_stance_frames"] == len(t)
    assert heel["source_turn_deg"] == pytest.approx(90.)
    assert heel["actual_turn_deg"] == pytest.approx(90.)
    assert heel["source_path_mm"] == pytest.approx(90.*np.pi, abs=.01)
    assert heel["net_error_mm"] == 0.
    assert found["correct", "left_toe_inner"]["mode"] == "stance"
    bad = found["frozen", "left_heel_inner"]
    assert bad["max_drift_mm"] == pytest.approx(180.*np.sqrt(2.))
    assert bad["actual_turn_deg"] == 0.
    summary = {(r["mode"], r["metric"]): r for r in sc.paired(rows, list(methods))}
    assert summary["slide_with_stance", "max_drift_mm"]["paired_events"] == 2
    assert summary["slide_without_stance", "max_drift_mm"]["events"] == 0
    assert summary["slide", "direction_deg"]["paired_events"] == 0
    assert summary["slide", "direction_deg"]["delta"] is None


def test_uncertain_intervals_and_gaps_have_no_synthetic_step():
    t = np.arange(121)/120.
    p = _feet(t)
    p[:, 0, :, 0] += .13*t[:, None]
    p[46:75, 0, :, 2] = .15
    other = p.copy()
    other[60:, 0, :, 0] += 2.
    other[103, 0, :, 0] += .01
    rows = sc.measure(t, p, {"jump": other})
    assert len(rows) == 8
    for r in rows:
        assert r["mode"] == "uncertain"
        assert r["stop"] < 60 or r["start"] > 60
        assert r["max_drift_mm"] <= 10.00001
        if r["start"] > 60:
            assert r["peak_jitter_frame"] == 103
            assert r["peak_jitter_error_mm"] == pytest.approx(20.)
        else:
            assert r["jitter_error_mm"] == 0.


def test_empty_evidence_is_missing_and_does_not_reweight_the_summary():
    t = np.arange(61)/120.
    p = _feet(t)
    p[..., 2] = .15
    assert sc.measure(t, p, {"flat": p}) == []
    blank = list(sc.paired([], ["flat", "other"], clip="empty"))
    assert len(blank) == len(sc.MODES)*len(sc.METRICS)
    assert all(row["events"] == 0 and row["delta"] is None for row in blank)
    groups = []
    for clip, repeat, error in (("many", 11, 5.), ("few", 1, 1.)):
        mock = [dict(event=i, method=name, mode="stance", reference="source", **dict.fromkeys(sc.METRICS, value))
                for i in range(repeat) for name, value in (("flat", 0.), ("other", error))]
        groups.extend(sc.paired(mock, ["flat", "other"], clip=clip))
    results = {(r["mode"], r["metric"]): r for r in sc._summary(blank+groups)}
    stance = results["stance", "max_drift_mm"]
    assert (stance["recordings"], stance["paired_recordings"], stance["paired_events"]) == (3, 2, 12)
    assert stance["delta"] == 3.
    assert results["slide", "max_drift_mm"]["delta"] is None


def test_reconstructed_feet_match_the_three_slot_cloud_fits():
    robot = load_robot("unitree_g1")
    q = np.tile(robot.bind_qpos, (121, 1))
    t = np.arange(len(q))/120.
    q[:, 2] = .7924
    q[:, 0] = .35*t
    q[:, 3], q[:, 6] = np.cos(.55*t), np.sin(.55*t)
    motion = known(robot, q).motion
    motion.meta.update(binding="smplx-segments", scale=.7)
    plans = construct(motion, robot)
    original = source_soles(motion, robot)
    goals = {k: v.xyz for k, v in plans.items()}
    soles = sc.mapped_soles(original, motion.joints, goals)
    for key, plan in plans.items():
        np.testing.assert_allclose(soles[key], source_soles(plan.motion, robot), atol=2.e-12, rtol=0.)
    assert np.abs(soles["team"]-soles["r3"]).max() > .01
    goals["native"] = goals["native"]+.01
    with pytest.raises(ValueError, match="unaligned ankle"):
        sc.mapped_soles(original, motion.joints, goals)


def test_reference_change_never_redetects_support_or_conflates_mapping_with_tracking():
    t = np.arange(61)/120.
    p = _feet(t)
    p[:, 0, :, 0] += .4*t[:, None]
    own = _feet(t)
    own[..., 2] += .25  # It has no support of its own.
    assert not sc.measure(t, own, {"m": p})
    methods = {"shift": own, "miss": p}
    rows = sc.measure(t, p, methods, own={name: own for name in methods})
    assert len(rows) == 4*len(methods)*3
    assert {(r["mode"], r["start"], r["stop"]) for r in rows} == {("slide", 0, 60)}
    errors = {(r["method"], r["reference"]): r["net_error_mm"] for r in rows}
    assert errors["shift", "source"] == pytest.approx(200.)
    assert errors["shift", "mapping"] == pytest.approx(200.)
    assert errors["shift", "own"] == 0.
    assert errors["miss", "source"] == 0.
    assert errors["miss", "mapping"] == pytest.approx(200.)
    assert errors["miss", "own"] == pytest.approx(200.)
    pairs = sc.paired(rows, list(methods), references=sc.REFERENCES)
    d = {r["reference"]: r["delta"] for r in pairs if r["mode"] == "slide" and r["metric"] == "net_error_mm"}
    assert d == pytest.approx(dict(source=-200., mapping=0., own=200.))


def _record(root, name, height, *, scene="flat", n_stance=61):
    robot = load_robot("unitree_g1")
    q = np.tile(robot.bind_qpos, (61, 1))
    q[:, 2] = height
    q[:, 0] = np.arange(len(q))/120.*.4
    mapping = known(robot, q)
    m = mapping.motion
    m.meta.update(start=0, stop=len(q), realtime_fps=120.)
    m.meta["record"].update(id=name, dataset="demo", scene=scene)
    m.meta["floor"]["n_stance_frames"] = n_stance
    folder = root/name
    folder.mkdir(parents=True)
    m.save(folder/"human.npz")
    source = file_hash(folder/"human.npz")
    write_npz(folder/"targets.npz", time=m.time, source_frame=m.source_frame, rotations=mapping.rot,
              native=mapping.xyz, team=mapping.xyz, r3=mapping.xyz)
    dump(folder/"input.json", dict(input_record=m.meta["record"], human_sha256=source,
                                   targets_sha256=file_hash(folder/"targets.npz")))
    for tag in ("forward", "back"):
        if tag == "back":
            q[:, 0] *= -1.
        file = folder/"team"/(tag+".npz")
        export(file, q, m, robot, {})
        dump(file.with_suffix(".json"), dict(input_record=m.meta["record"], source_hash=source, scale="team",
                                             method=tag, output_sha256=file_hash(file)))


def test_cli_replays_a_shared_source_and_rejects_changed_export(tmp_path):
    run, dest = tmp_path/"run", tmp_path/"new"
    _record(run, "slide", .7924)
    _record(run, "air", 1.)
    _record(run, "stairs", .7924, scene="stairs")
    _record(run, "unknown", .7924, n_stance=0)
    args = ["--methods", "team/forward", "team/back"]
    sc.main([str(run), str(dest), *args])
    report = load(dest/"summary.json")
    assert report["missing_contacts"] == ["air", "stairs", "unknown"]
    assert report["sources"]["air"]["known_floor"]
    assert not report["sources"]["stairs"]["known_floor"] and not report["sources"]["unknown"]["known_floor"]
    assert report["sources"]["slide"]["events"] == 8
    with (dest/"events.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 48
    for row in rows:
        assert row["clip"] == "slide" and row["mode"] == "slide"
        reverse = row["method"] == "team/back" and row["reference"] != "mapping"
        assert float(row["net_error_mm"]) == pytest.approx(400. if reverse else 0., abs=.001)
    by = {(r["mode"], r["metric"]): r for r in report["summary"] if r["reference"] == "source"}
    assert by["slide_without_stance", "direction_deg"]["delta"] == pytest.approx(180., abs=.001)
    assert by["slide", "direction_deg"]["paired_recordings"] == 1
    assert by["stance", "net_error_mm"]["delta"] is None
    with pytest.raises(SystemExit):
        sc.main([str(run), str(dest), *args])
    empty = tmp_path/"empty"
    sc.main([str(run), str(empty), *args, "--ids", "air"])
    assert load(empty/"summary.json")["missing_contacts"] == ["air"]
    assert all(r["delta"] is None for r in load(empty/"summary.json")["summary"])
    bad = run/"slide"/"team"/"back.npz"
    bad.write_bytes(bad.read_bytes()+b"changed")
    with pytest.raises(ValueError, match="different motion or export"):
        sc.main([str(run), str(tmp_path/"invalid"), *args])
    assert not (tmp_path/"invalid").exists()


def test_reject_invalid_tracks_and_names(tmp_path):
    t = np.arange(4.)
    p = _feet(t)
    for bad in (p[:, 0], p[:-1], p*np.nan):
        with pytest.raises(ValueError, match="sole positions"):
            sc.measure(t, p, {"bad": bad})
    with pytest.raises(ValueError, match="increasing clock"):
        sc.interval([0., .1, .1, .2], p[:, 0, 0, :2], p[:, 0, 0, :2])
    for name in ("team/x", "team/..", "other/a", "team/a/b"):
        with pytest.raises(SystemExit):
            sc.main([str(tmp_path), str(tmp_path/"new"), "--methods", "team/x", name, "--ids", "demo"])
