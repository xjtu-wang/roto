"""A proximal orientation change can both add and hide short-window corroboration."""
import json
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from roto import kin, load_robot
from roto.quality.files import clean, dump, export, load
from roto.quality.source import file_hash
from roto.scale import controls, linkcheck, local
from roto.scale.counterfactual import known
from roto.scale.targets import BODIES


@pytest.fixture(scope="module")
def rig():
    robot = load_robot("unitree_g1")
    return robot, kin.load_model(robot.model_path)


def swing(robot, fps, name):
    # Stop before controls.synthetic's orbital IK examples.
    for label, _, reference, q, _, _ in controls.synthetic(robot, fps, None):
        if label == name:
            return known(robot, reference, fps).motion, q
    raise AssertionError(name)


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_injected_branch_can_disappear_under_the_yaw_definition(rig, fps):
    robot, _ = rig
    motion, q = swing(robot, fps, "swing-3.5")
    poses = local.body_poses(robot, q)
    p, R = poses
    sources = [x.copy() for x in (motion.joints, motion.frames, p, R, q)]
    official = clean(local.inspect(motion, robot, q, poses=poses))
    result = linkcheck.measure(motion, robot, q, poses=poses)
    json.dumps(result, allow_nan=False)
    assert official == result["original"]["events"]
    assert result["original"]["counts"] == {"excess": 2}
    assert result["yaw"]["counts"] == {"active_source": 2}
    assert len(result["comparison"]["lost"]) == 2 and not result["comparison"]["added"]
    assert result["raw"]["changed_reasons"] == result["raw"]["transitions"]["excess->active_source"] > 0
    for old, new in zip(sources, (motion.joints, motion.frames, p, R, q)):
        np.testing.assert_array_equal(old, new)
    for label, n in (("matched-3.5", 0), ("cancel-static", 2), ("cancel-turning", 2)):
        src, pose = swing(robot, fps, label)
        paired = linkcheck.measure(src, robot, pose)
        assert paired["original"]["candidates"] == paired["yaw"]["candidates"] == paired["comparison"]["matched"] == n
        assert not paired["comparison"]["lost"] and not paired["comparison"]["added"]


@pytest.mark.parametrize("joint,slot,key,part", [(24, 8, 16, "left_arm"), (31, 9, 17, "right_arm"),
                                                 (9, 2, 1, "left_leg"), (15, 3, 2, "right_leg")])
def test_yaw_only_motion_can_create_excess_if_source_uses_an_earlier_link(rig, joint, slot, key, part):
    robot, model = rig
    q = np.tile(robot.bind_qpos, (73, 1))
    q[:, joint] = np.interp(np.arange(len(q))/120., [.1, .23, .35, .48], [0., 2.3, 2.3, 0.])
    motion = known(robot, q).motion
    pos, rot = local.body_poses(robot, q)
    yaw = linkcheck.yaw_frames(model, q, rot)
    for i, name in enumerate(BODIES):
        if name not in linkcheck.LINKS:
            np.testing.assert_array_equal(rot[:, i], yaw[:, i])
    d = mujoco.MjData(model)
    d.qpos[:] = q[32]
    mujoco.mj_forward(model, d)
    expected = part.replace("_arm", "_shoulder").replace("_leg", "_hip")+"_yaw_link"
    np.testing.assert_allclose(yaw[32, slot], d.body(expected).xmat.reshape(3, 3))
    result = linkcheck.measure(motion, robot, q, poses=(pos, rot))
    assert not result["original"]["candidates"]
    assert result["yaw"]["candidates"] == len(result["comparison"]["added"]) == 2
    assert all(e["part"] == part for e in result["comparison"]["added"])
    assert result["raw"]["transitions"]["active_source->excess"] > 0
    # With the source explicitly carrying the same final link, both definitions accept the actual motion.
    frames = motion.frames.copy()
    frames[:, key] = yaw[:, slot]
    control = linkcheck.measure(replace(motion, frames=frames), robot, q)
    assert not control["original"]["candidates"] and not control["yaw"]["candidates"]


def test_match_is_one_to_one_by_limb_and_window():
    def row(part, peak, reason="excess"):
        return dict(start=peak-5, stop=peak+5, peak=peak, reason=reason, joint=0, part=part)
    before = [row("left_leg", 20), row("left_arm", 20), row("left_arm", 31), row("right_arm", 60)]
    after = [row("left_leg", 19, "active_source"), row("left_arm", 26), row("right_arm", 71)]
    result = linkcheck._compare(before, after, 120)
    assert result["matched"] == 1 and len(result["changed"]) == 1
    assert len(result["lost"]) == 3 and len(result["added"]) == 1
    assert result["changed"][0]["original"]["peak"] == 31
    assert result["added"][0]["part"] == "right_arm"


def test_cli_records_provenance_and_preserves_all_study_files(tmp_path, rig):
    robot, _ = rig
    motion, q = swing(robot, 120, "swing-3.5")
    motion.meta.update(start=0, stop=len(q), realtime_fps=120.)
    run, out = tmp_path/"run", tmp_path/"diagnostic"
    root = run/"known"
    root.mkdir(parents=True)
    motion.save(root/"human.npz")
    digest, record = file_hash(root/"human.npz"), motion.meta["record"]
    dump(root/"input.json", dict(human_sha256=digest, input_record=record))
    archive = root/"team"/"selected.npz"
    export(archive, q, motion, robot, {})
    dump(archive.with_suffix(".json"), dict(output_sha256=file_hash(archive), input_record=record,
                                           scale="team", method="selected", source_hash=digest))

    def snapshot():
        return {p: file_hash(p) for p in run.rglob("*") if p.is_file()}

    original = snapshot()
    command = [str(run), str(out), "--methods", "team/selected"]
    linkcheck.main(command)
    assert snapshot() == original
    data = load(out/"summary.json")
    assert data["totals"]["team/selected"]["lost"] == 2
    assert data["results"][0]["export_sha256"] == file_hash(archive)
    for name in ("recordings", "events", "changes"):
        assert (out/(name+".csv")).is_file()
    with pytest.raises(SystemExit):
        linkcheck.main(command)
    with archive.open("ab") as f:
        f.write(b"damage")
    other = tmp_path/"other"
    with pytest.raises(ValueError, match="different motion or export"):
        linkcheck.main([str(run), str(other), "--methods", "team/selected", "--ids", "known"])
    assert not other.exists()
