"""Frame-only diagnosis at the R3 documentation boundaries, separately from ROTO acceptance."""
import csv
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto import load_robot
from roto.quality.files import dump, export, load
from roto.quality.replay import Geometry
from roto.quality.source import file_hash
from roto.retarget.clip import write_npz
from roto.scale import doccheck as dc
from roto.scale.counterfactual import known


def samples(n=9):
    q = np.zeros((n, 36))
    q[:, 3] = 1.
    # World offsets make equalities sensitive to floating-point cancellation.
    tip = np.full((n, 4, 3), 1.2)
    root = np.full((n, 3), 2.1)
    orientation = np.tile(np.eye(3), (n, 1, 1))
    return dict(q=q, target=tip, actual=tip.copy(), target_pelvis=root, pelvis=root.copy(),
                rotation=orientation.copy(), target_rotation=orientation,
                ground=np.zeros(n), collision=np.zeros(n), limit=np.zeros(n), tendon=np.zeros(n))


def test_six_checks_are_inclusive_and_do_not_use_velocity_or_root_steps():
    data = samples()
    data["actual"][:, 1, 0] += .080
    data["actual"][:, 2, 1] -= .020
    data["ground"][2] = 1.
    data["collision"][3] = 5.
    data["limit"][6] = data["tendon"][2] = dc.LIMIT_TOL
    data["q"][1:, 35] = np.deg2rad(15.)
    data["q"][1:, :3] += 5.
    data["q"][1:, 3] = -1.
    data["collision"][0], data["ground"][1] = -500., -200.
    report = dc.measure(**data)
    assert report["accepted"] and report["clean"] and not report["strict_accepted"]
    assert tuple(report["checks"]) == dc.CHECKS
    assert report["checks"]["step"]["part"] == 35
    assert report["checks"]["step"]["frame"] == 1
    assert report["checks"]["joint"]["part"] == "tendon"
    assert report["checks"]["collision"]["max"] == 5.
    assert report["checks"]["ground"]["frame"] == 2
    strict = dc.measure(**data, limit_tol=0.)
    assert strict["failures"] == ["joint"]
    assert strict["checks"]["joint"]["bad_frames"] == 2
    json.dumps(report, allow_nan=False)


def test_single_frame_and_single_tip_failures_keep_all_reasons_and_indices():
    d = samples()
    d["actual"][8, 1, 0] -= .0801
    d["actual"][0, 2, 1] += .02001
    d["ground"][4] = 1.001
    d["collision"][3] = 5.00001
    d["tendon"][6] = 3.e-6
    d["q"][5:, 8] = -.27
    report = dc.measure(**d)
    assert not report["accepted"] and not report["clean"]
    assert report["failures"] == list(dc.CHECKS)
    for key, frame, part in zip(dc.CHECKS, (8, 0, 3, 4, 6, 5), ("right_wrist", "left_ankle", None, None, "tendon", 8)):
        check = report["checks"][key]
        assert check["frame"] == check["first_bad"] == frame
        assert check.get("part") == part
        assert check["bad_frames"] == 1
    assert report["limits"]["limit"]["passed"] and not report["limits"]["tendon"]["passed"]
    assert report["checks"]["ankle"]["max"] == pytest.approx(20.01)


@pytest.mark.parametrize("kind", ["position", "rotation"])
def test_pelvis_warning_includes_equality_and_does_not_reject(kind):
    d = samples()
    if kind == "position":
        d["pelvis"][4, 1] += .050
    else:
        d["target_rotation"][4] = Rotation.from_euler("Z", 120., degrees=True).as_matrix()
        d["rotation"][4] = Rotation.from_euler("Z", 90., degrees=True).as_matrix()
    result = dc.measure(**d)
    assert result["accepted"] and not result["clean"] and result["warnings"] == ["pelvis"]
    assert result["pelvis"][kind]["frame"] == 4
    assert result["pelvis"][kind]["bad_frames"] == 1


def test_jumps_are_per_tip_and_reference_uses_its_own_full_clip_peak():
    d = samples()
    d["target"][1, 3, 0] += .005
    d["actual"][7, 3, 0] += .010
    assert dc.measure(**d)["clean"]
    d["actual"][7, 3, 0] += .0001
    report = dc.measure(**d)
    assert report["accepted"] and report["warnings"] == ["jump"] and report["pooled_jump"]
    trace = report["jump"]["right_ankle"]
    assert trace["target"]["frame"] == 1 and trace["actual"]["frame"] == 7
    assert trace["actual"]["max"] == pytest.approx(10.1)
    d["target"][1, 0, 0] += .006
    different = dc.measure(**d)
    assert different["warnings"] == ["jump"] and not different["pooled_jump"]
    d["target"][1, 3, 0] += .0001
    assert dc.measure(**d)["clean"]


@pytest.mark.parametrize("name,bad", [("target", np.zeros((9, 3, 3))), ("rotation", np.zeros((9, 3, 3))),
                                       ("pelvis", np.zeros((8, 3))), ("ground", np.zeros((9, 1))),
                                       ("collision", np.full(9, np.nan)), ("tendon", np.full(9, -.1)),
                                       ("q", np.zeros((9, 35)))])
def test_invalid_signal_never_appears_as_a_pass(name, bad):
    d = samples()
    d[name] = bad
    with pytest.raises(ValueError):
        dc.measure(**d)


def fixture(run, *, fps=120., shift=False):
    robot = load_robot("unitree_g1")
    q = np.tile(robot.bind_qpos, (9, 1))
    q[:, 2] = .9
    mean = known(robot, q, fps)
    motion = mean.motion
    motion.meta.update(start=0, stop=len(q), realtime_fps=fps)
    root = run/"known"
    root.mkdir(parents=True)
    motion.save(root/"human.npz")
    digest, record = file_hash(root/"human.npz"), motion.meta["record"]
    team = mean.xyz.copy()
    team[:, 21, 0] += .082
    team[:, 0, 0] -= .06
    write_npz(root/"targets.npz", time=motion.time+int(shift), source_frame=motion.source_frame,
              native=mean.xyz, team=team, r3=mean.xyz, rotations=mean.rot)
    dump(root/"input.json", dict(human_sha256=digest, input_record=record,
                                 targets_sha256=file_hash(root/"targets.npz")))
    for scale, method in (("r3", "firm"), ("team", "seed-offset")):
        folder = root/scale
        file = folder/(method+".npz")
        export(file, q, motion, robot, {})
        meta = dict(input_record=record, source_hash=digest, output_sha256=file_hash(file), scale=scale, method=method)
        if method == "seed-offset":
            stage = folder/"seed-offset-stages.npz"
            write_npz(stage, own=mean.ends)
            meta.update(trace_sha256=file_hash(stage))
        dump(file.with_suffix(".json"), meta)
    return root


def test_actual_g1_export_and_both_targets_are_measured_on_the_same_poses(tmp_path):
    run, dest = tmp_path/"run", tmp_path/"out"
    root = fixture(run)
    geo = Geometry(load_robot("unitree_g1"))
    spec, motion, targets = dc.inputs(root)
    _, q, refs = dc.references(root, "r3/firm", geo.model, spec, motion, targets)
    measures = dc.replay(geo, q, motion.time)
    np.testing.assert_allclose(measures["actual"], refs["own"][0], atol=5e-7)

    def snapshot():
        return {x: file_hash(x) for x in root.rglob("*") if x.is_file()}

    before = snapshot()
    command = [str(run), str(dest), "--methods", "r3/firm", "team/seed-offset", "--ids", "known"]
    dc.main(command)
    assert before == snapshot()
    summary = load(dest/"summary.json")
    assert len(summary["results"]) == 4 and summary["diagnostic_only"] and not summary["subframes"]
    for method in ("r3/firm", "team/seed-offset"):
        own, team = [r for r in summary["results"] if r["method"] == method]
        assert own["checks"]["wrist"]["max"] < 1.e-3
        assert team["checks"]["wrist"]["max"] == pytest.approx(82., abs=1.e-3)
        assert "wrist" in team["failures"] and "wrist" not in own["failures"]
        assert ("pelvis" in own["warnings"]) == (method == "team/seed-offset")
        assert "pelvis" in team["warnings"]
        for key in ("joint", "step", "collision", "ground"):
            assert own["checks"][key] == team["checks"][key]
        assert summary["totals"][method]["team"]["failures"]["wrist"] == 1
    with (dest/"recordings.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and rows[1]["wrist_part"] == "right_wrist"
    reflected = tmp_path/"mirror"
    dc.main([str(run), str(reflected), "--mirror", *command[2:]])
    mirrored = load(reflected/"reflection.json")
    assert mirrored["reflected"][1]["checks"]["wrist"]["part"] == "left_wrist"
    for method in ("team/seed-offset", "r3/firm"):
        assert mirrored["both_totals"][method]["team"]["failures"]["wrist"] == 1
        assert mirrored["both_totals"][method]["own"]["failures"]["wrist"] == 0
    assert load(reflected/"summary.json")["results"] == summary["results"]
    assert before == snapshot()
    with pytest.raises(SystemExit):
        dc.main(command)
    for file in (root/"team"/"seed-offset-stages.npz", root/"r3"/"firm.npz", root/"targets.npz"):
        with file.open("ab") as f:
            f.write(b"changed")
        other = tmp_path/"other"
        with pytest.raises(ValueError, match="changed|different"):
            dc.main([str(run), str(other), "--methods", "r3/firm", "team/seed-offset"])
        assert not other.exists()


@pytest.mark.parametrize("fps,shift,msg", [(60., False, "120 Hz"), (120., True, "target clock")])
def test_different_clocks_cannot_silently_use_120hz_thresholds(tmp_path, fps, shift, msg):
    with pytest.raises(ValueError, match=msg):
        dc.inputs(fixture(tmp_path, fps=fps, shift=shift))
