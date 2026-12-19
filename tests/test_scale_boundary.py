"""Paired edge diagnostics use archived world origins and original clocks without new smoothing."""
import csv

import numpy as np
import pytest

from roto import load_robot
from roto.quality.files import dump, export, load
from roto.quality.source import file_hash
from roto.retarget.clip import write_npz
from roto.scale import boundary as bd
from roto.scale.counterfactual import known
from roto.scale.targets import KEYS


def test_vector_speed_and_magnitude_disagree_at_an_instant_reversal():
    time = np.array([0., .01, .04, .05, .06])
    target = np.zeros((5, 4, 3))
    target[:, 0, 0] = [0., .02, .02, 0., -.01]
    target[:, 1, 1] = time
    other = target.copy()
    other[:, 0, 0] *= -1.
    data = bd.measure(time, target, [target, other])
    np.testing.assert_array_equal(data["frame_region"], [-1, 0, 0, 0, 1])
    np.testing.assert_array_equal(data["interval_region"], [-1, 0, 0, 1])
    np.testing.assert_allclose(data["velocity_m_s"][1, :, 0], [4., 0., 4., 2.])
    np.testing.assert_allclose(data["speed_abs_m_s"][1], 0.)
    np.testing.assert_allclose(data["speed_bias_m_s"][1], 0.)
    np.testing.assert_allclose(data["displacement_mm"][1, :, 0], [40., 0., 40., 20.])
    np.testing.assert_allclose(data["position_mm"][1, :, 0], [0., 40., 40., 0., 20.])
    np.testing.assert_allclose(data["frame_speed"][:, 0], [2., 2., 2., 2., 1.])
    for clock in ("frame", "interval"):
        masks = {(region, speed): mask for region, speed, mask in bd._masks(data, clock, slice(0, 2))}
        assert not masks["all", "fast"][:, 1].any()  # 1 m/s itself belongs to the lower band
        np.testing.assert_array_equal(masks["all", "fast"] ^ masks["all", "slow"], True)
        for speed in bd.SPEEDS:
            np.testing.assert_array_equal(masks["first", speed] | masks["last", speed], masks["boundary", speed])
            np.testing.assert_array_equal(masks["boundary", speed] ^ masks["interior", speed], masks["all", speed])


def test_fast_start_and_slow_stop_are_classified_by_the_target_only():
    time = np.arange(7)/120.
    target = np.full((7, 4, 3), 12.)
    target[1:, 2, 2] += 4.34/120.
    before = target.copy()
    before[0, 2, 2] += (4.34-2.58)/120.
    before[-1, 2, 2] += 3./120.
    data = bd.measure(time, target, [before, target], edge_frames=2)
    assert data["speed_bias_m_s"][0, 0, 2] == pytest.approx(-1.76)
    assert data["speed_bias_m_s"][0, -1, 2] == pytest.approx(3.)
    rows = list(bd._rows(data, ["a", "b"], {"left_ankle": slice(2, 3)}, clip="x"))
    by = {(r["region"], r["speed"], r["measure"]): r for r in rows}
    first = by["first", "fast", "position_mm"]
    assert first["n"] == 2 and first["baseline_peak_frame"] == 0
    assert first["baseline_max"] == pytest.approx(1000.*1.76/120.)
    assert first["delta_mean"] == pytest.approx(-first["baseline_mean"])
    last = by["last", "slow", "velocity_m_s"]
    assert last["baseline_max"] == pytest.approx(3.)
    assert last["baseline_peak_frame"] == 5 and last["n"] == 2
    empty = by["last", "fast", "velocity_m_s"]
    assert not empty["n"] and empty["delta_p95"] is None and empty["candidate_peak_frame"] is None
    assert by["interior", "all", "position_mm"]["n"] == 3
    assert by["interior", "all", "displacement_mm"]["n"] == 2


def test_vector_error_uses_each_actual_interval_and_is_translation_invariant():
    time = np.array([0., .01, .012, .025, .033, .063])
    rng = np.random.default_rng(12)
    p = rng.normal(size=(len(time), 4, 3))
    q = p+rng.normal(size=(2, *p.shape))
    data = bd.measure(time, p, q)
    shifted = bd.measure(time, p+2., q+2.)
    for key in data:
        np.testing.assert_allclose(shifted[key], data[key], atol=1.e-9)
    for i in range(len(time)-1):
        step = time[i+1]-time[i]
        da = (q[:, i+1]-q[:, i])/step
        dh = (p[i+1]-p[i])/step
        np.testing.assert_allclose(data["velocity_m_s"][:, i], np.linalg.norm(da-dh, axis=-1))
        bias = np.linalg.norm(da, axis=-1)-np.linalg.norm(dh, axis=-1)
        np.testing.assert_allclose(data["speed_bias_m_s"][:, i], bias)
        np.testing.assert_allclose(data["speed_abs_m_s"][:, i], np.abs(bias))


def test_invalid_inputs_are_not_pooled():
    t = np.arange(5.)
    p = np.zeros((5, 4, 3))
    for width in (0, -1, 3, 1.5):
        with pytest.raises(ValueError):
            bd.measure(t, p, [p], edge_frames=width)
    for clock in ([0., 1., 2., 2., 3.], [0., 1., 2., np.inf, 3.], [0., 1., 2., 1., 4.]):
        with pytest.raises(ValueError, match="clock"):
            bd.measure(clock, p, [p])
    for bad in (p[:, :2], p[1:], p+np.nan):
        with pytest.raises(ValueError, match="positions"):
            bd.measure(t, p, [bad])


def recording(run, clip, offset=0., changed=""):
    robot = load_robot("unitree_g1")
    q = np.tile(robot.bind_qpos, (7, 1))
    q[:, 0] = offset
    plan = known(robot, q)
    m = plan.motion
    m.meta.update(start=0, stop=len(q), realtime_fps=120.)
    record = m.meta["record"]
    record.update(id=clip, dataset="demo")
    root = run/clip
    root.mkdir(parents=True)
    m.save(root/"human.npz")
    source = file_hash(root/"human.npz")
    target = plan.xyz.copy()
    target[0, 7, 1] += .02
    write_npz(root/"targets.npz", time=m.time, source_frame=m.source_frame,
              team=target, native=plan.xyz, r3=plan.xyz, rotations=plan.rot)
    dump(root/"input.json", dict(input_record=record, human_sha256=source,
                                 targets_sha256=file_hash(root/"targets.npz")))
    for tag, points in (("before", plan.ends), ("after", target[:, KEYS])):
        file = root/"team"/(tag+".npz")
        archive = root/"team"/"review"/file.name
        export(file, q, m, robot, {})
        meta = dict(method=tag, scale="team", source_hash=source)
        digest = file_hash(file)
        dump(file.with_suffix(".json"), dict(**meta, input_record=record, output_sha256=digest))
        mismatch = changed if tag == "after" else ""
        write_npz(archive, time=m.time+int(mismatch == "time"), source_frame=m.source_frame+int(mismatch == "source"),
                  actual=points+int(mismatch == "positions"), team=np.linalg.norm(points-target[:, KEYS], axis=-1)*1e3,
                  r3=np.linalg.norm(points-plan.ends, axis=-1)*1e3)
        dump(archive.with_suffix(".json"), dict(**meta, clip=clip, export_sha256=digest,
                                                trace_sha256=file_hash(archive) if mismatch != "hash" else "bad"))


def test_cli_keeps_one_clock_per_export_and_no_cross_recording_steps(tmp_path):
    run, dest = tmp_path/"run", tmp_path/"summary"
    recording(run, "clip1")
    recording(run, "clip2", offset=10.)
    original = {p: file_hash(p) for p in run.rglob("*") if p.is_file()}
    command = [str(run), str(dest), "--methods", "team/before", "team/after"]
    bd.main(command)
    assert original == {p: file_hash(p) for p in run.rglob("*") if p.is_file()}
    with np.load(dest/"samples"/"clip1.npz", allow_pickle=False) as z:
        assert z["position_mm"].shape == (2, 7, 4) and z["velocity_m_s"].shape == (2, 6, 4)
        assert z["tips"].tolist() == list(bd.TIPS)
        assert z["methods"].tolist() == ["team/before", "team/after"]
    summary = load(dest/"summary.json")
    rows = {(r["part"], r["measure"], r["region"], r["speed"]): r for r in summary["pooled"]}
    first = rows["ankle", "velocity_m_s", "first", "fast"]
    assert first["n"] == 2 and first["baseline_max"] == pytest.approx(2.4) and first["candidate_max"] == 0.
    assert rows["wrist", "velocity_m_s", "all", "all"]["n"] == 24
    assert rows["ankle", "position_mm", "all", "all"]["n"] == 28
    with (dest/"pairs.csv").open(encoding="utf-8-sig") as file:
        pairs = [r for r in csv.DictReader(file) if r["region"] == "first" and r["speed"] == "fast"
                 and r["measure"] == "position_mm" and int(r["n"])]
    assert len(pairs) == 2 and all(r["part"] == "left_ankle" for r in pairs)
    assert all(float(r["delta_mean"]) == pytest.approx(-20.) for r in pairs)
    with pytest.raises(SystemExit):
        bd.main(command)
    other = tmp_path/"alt"
    bd.main([str(run), str(other), *command[2:], "--ids", "clip1", "--reference", "r3"])
    with np.load(other/"samples"/"clip1.npz") as z:
        np.testing.assert_allclose(z["position_mm"][0], 0.)
        assert z["position_mm"][1, 0, 2] == pytest.approx(20.)


@pytest.mark.parametrize("changed", ["hash", "positions", "time", "source"])
def test_provenance_mismatch_does_not_publish_any_tables(tmp_path, changed):
    dest = tmp_path/"out"
    recording(tmp_path/"run", "x", changed=changed)
    with pytest.raises(ValueError, match="review"):
        bd.main([str(tmp_path/"run"), str(dest), "--methods", "team/before", "team/after"])
    assert not dest.exists()
