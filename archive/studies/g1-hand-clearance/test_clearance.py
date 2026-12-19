"""Hand-only margin, physical G1 collision rows and a short paired export."""
import importlib.util
import shutil
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from roto.quality.files import load
from roto.quality.source import file_hash
from roto.quality.trajectory import canonical, velocities
from roto.scale import audit, package, pipeline, review, tables
from roto.scale.motion import COSTS, MotionSolver
from roto.scale.study import input_motion, robot
from roto.scale.targets import construct

spec = importlib.util.spec_from_file_location("hand_clearance", Path(__file__).with_name("experiment.py"))
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[3]/"tests"))
        from test_scale_package import _run
        result = _run(tmp_path_factory.mktemp("palm"), dense=False, scales=("team",))
    return result


def test_schedule_inside_only_and_at_recording_boundaries():
    x = exp.clearance(74, 120, .01, [[0, 16], [21, 38], [55, 73]])
    np.testing.assert_array_equal(x[np.r_[17:21, 39:55]], .01)
    np.testing.assert_array_equal(x[np.r_[0:12, 26:34, 60:74]], .001)
    assert np.all(np.diff(x[20:27]) < 0.) and np.all(np.diff(x[33:40]) > 0.)
    np.testing.assert_array_equal(x[20:27], x[33:40][::-1])
    assert np.all((.001 <= x) & (x <= .01))
    np.testing.assert_array_equal(exp.clearance(20, 120, .01, []), .01)
    np.testing.assert_array_equal(exp.clearance(20, 120, .001, [[2, 17]]), .001)
    for window in ([-1, 8], [1, 20], [3, 2]):
        with pytest.raises(ValueError):
            exp.clearance(20, 120, .01, [window])


def test_hand_evidence_uses_unscaled_source_slots_and_hysteresis(run):
    motion, r = input_motion(run/"clip"), robot()
    names = r.slots["body_names"]
    left, right = [np.flatnonzero(names == n) for n in exp.HANDS]
    xyz = motion.source.targets
    xyz[:, left] = [0., 0., 1.]
    xyz[:, right] = [.10, 0., 1.]
    assert exp.hand_windows(motion, r) == []
    xyz[2:12, right, 0] = .04
    assert exp.hand_windows(motion, r) == []  # insufficient duration
    xyz[12:18, right, 0] = .075  # above the entry threshold, below the exit threshold
    assert exp.hand_windows(motion, r) == [[2, 17]]


@pytest.mark.parametrize("roll", [-.121, -.143])
def test_assembled_rows_merit_and_correction_keep_true_distances(run, roll):
    motion, r = input_motion(run/"clip"), robot()
    plan = construct(motion, r)["team"]
    q = np.tile(r.bind_qpos, (len(motion.time), 1))
    q[:, 2] = .8
    q[:, 22:26] = -1., roll, 0., 0.
    q[:, 29:33] = -1., -roll, 0., 0.
    base = MotionSolver(r, plan, COSTS["glide"], human=motion, seed=q, max_iter=16)
    sv = exp.HandSolver(r, plan, human=motion, seed=q, windows=[[2, len(q)-3]])
    pair = sv.hand_pair
    assert set(sv.model.body(i).name for i in sv.coll.body_pairs[pair]) == set(exp.HANDS)
    assert sv.nominal == .01 and sv.hand_margin_m[8] == .001
    dist = base.frame(8, q[8], True).dist
    gap = dist[pair]
    assert (.001 < gap < .01) if roll == -.121 else gap < 0.
    np.testing.assert_array_equal(sv.frame(8, q[8], True).dist, dist)
    nominal, _, old = base.assemble(q, .1)
    new, _, terms = sv.assemble(q, .1)
    offset = sv.hand_margin_m - .01
    expected = np.maximum(sv.hand_margin_m-gap, 0.) - max(.01-gap, 0.)
    np.testing.assert_allclose(terms.frame_coll-old.frame_coll, expected, atol=1e-12)
    assert terms.coll_sum-old.coll_sum == pytest.approx(expected.sum(), abs=1e-12)
    assert terms.coll_min_dist == old.coll_min_dist and terms.f == old.f
    np.testing.assert_allclose(sv.evaluate(q, .01).frame_coll, terms.frame_coll, atol=1.e-12)
    dq = np.zeros((len(q), sv.nv))
    trial = sv.correction_stages(new, q, dq, [])
    # Inside a true penetration the slack changes by an additive constant only.
    if gap < 0.:
        np.testing.assert_allclose(expected, offset, atol=1.e-12)
    for t in range(len(q)):
        a, b = nominal[t], new[t]
        ids = sv.row_ids[t].pair
        np.testing.assert_array_equal(ids, base.row_ids[t].pair)
        assert pair in ids
        for name in ("C_coll", "w_coll", "C_ground", "l_ground", "H", "g"):
            np.testing.assert_array_equal(getattr(b, name), getattr(a, name))
        np.testing.assert_allclose(b.l_coll - a.l_coll, offset[t]*(ids == pair), atol=1.e-12)
        np.testing.assert_allclose(trial[t].l_coll, b.l_coll, atol=1e-12)
        _, _, jac, rhs, pair_ids = sv.trial_rows(t, q[t], dq[t])
        assert (pair in pair_ids) == (gap < sv.hand_margin_m[t])
        if pair in pair_ids:
            np.testing.assert_allclose(rhs[pair_ids == pair], sv.hand_margin_m[t]-gap)
            np.testing.assert_array_equal(jac[pair_ids == pair], a.C_coll[ids == pair])
    np.testing.assert_array_equal(sv.margin, base.margin)
    np.testing.assert_array_equal(sv.frame(0, q[0], False).dist, dist)
    # A cached query and nested trial rows must keep using the original search band.
    again, _, repeat = sv.assemble(q, .1)
    np.testing.assert_array_equal(repeat.frame_coll, terms.frame_coll)
    corrected = sv.correction_stages(again, q, dq, np.arange(len(q)))
    for t, stage in enumerate(corrected):
        _, _, _, rhs, _ = sv.trial_rows(t, q[t], dq[t])
        np.testing.assert_allclose(stage.l_coll, np.r_[new[t].l_coll, rhs], atol=1.e-12)
    np.testing.assert_array_equal(sv.margin, base.margin)


def test_end_to_end_uses_original_initial_and_stays_reviewable(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]/"tests"))
    from roto.scale import study
    from test_scale_package import _run

    read = study.read

    def clip(*args, **kwargs):
        motion = read(*args, **kwargs)
        names = robot().slots["body_names"]
        i, j = [np.flatnonzero(names == name)[0] for name in exp.HANDS]
        motion.source.targets[2:18, j] = motion.source.targets[2:18, i] + [.02, 0., 0.]
        return motion

    # Create a source event before constructing any targets or controls.
    monkeypatch.setattr(study, "read", clip)
    source = _run(tmp_path/"original", dense=False, scales=("team",))
    out = tmp_path/"job"
    version = dict(git_dirty=False, git_commit="unit")
    monkeypatch.setattr(exp, "versions", lambda _: version)
    snapshot = package._files(source)
    command = [str(source), str(out), "--workers", "1"]
    done, = exp.main(command)
    assert done["method"] == "glide-hands" and done["windows"] == 1
    protocol = load(out/"hand-clearance.json")
    assert protocol["ids"] == ["clip"] and protocol["windows"] == {"clip": [[2, 17]]}
    assert protocol["scanned"] == {"clip": file_hash(source/"clip/input.json")}
    record, = load(out/"manifest.json")
    assert record["id"] == "clip"
    folder = out/"clip/team"
    assert not (folder/"selected.npz").exists() and not (folder/"glide-lm.npz").exists()
    for name in ("input.json", "human.npz", "targets.npz"):
        new, original = out/"clip"/name, source/"clip"/name
        assert not new.samefile(original) and file_hash(new) == file_hash(original)
    control = source/"clip/team/glide-lm-stages.npz"
    receipt = load(folder/"glide-hands.json")
    trace = folder/"glide-hands-stages.npz"
    file = folder/"glide-hands.npz"
    assert receipt["config"] == asdict(COSTS["glide"]) and receipt["max_iter"] == 16
    assert receipt["initial_sha256"] == file_hash(source/"clip/team/hierarchy.npz")
    assert receipt["control_trace_sha256"] == file_hash(control)
    assert receipt["control_export_sha256"] == file_hash(source/"clip/team/glide-lm.npz")
    assert receipt["trace_sha256"] == file_hash(trace) and receipt["output_sha256"] == file_hash(file)
    assert receipt["hand_windows"] == [[2, 17]] and receipt["implementation"] == protocol["implementation"]
    assert receipt["minimum_m"] == .001 and receipt["nominal_m"] == .01
    with np.load(control) as base, np.load(trace) as z, np.load(file) as export:
        np.testing.assert_array_equal(z["initial"], base["initial"])
        np.testing.assert_array_equal(z["hand_margin_m"], exp.clearance(20, 120, .01, [[2, 17]]))
        np.testing.assert_array_equal(canonical(z["refined"]).astype(np.float32), export["qpos"])
        np.testing.assert_array_equal(velocities(export["qpos"].astype(float), export["time"]), export["qvel"])
    args = Namespace(out=out, cfg=pipeline.REGULAR, version=version, label="review", review="review",
                     pairs=[("team", "glide-hands")])
    review.review(record, "team", "glide-hands", args)
    args.label = "audit"
    assert audit.run(record, args)["measured"] == 1
    row, _, checked = tables.read_record(out, record, "team", "glide-hands", "review", "audit")
    assert row["method"] == "team/glide-hands" and row["exported"] == file_hash(file)
    assert set(checked["stages"]) == {"initial", "refined", "export"}
    args.label, args.cfg = "dense", pipeline.DENSE
    review.review(record, "team", "glide-hands", args)
    dense = load(folder/"dense/glide-hands.json")
    assert dense["metrics"]["interpolated_checks"] == 15*(row["frames"]-1)
    before = package._files(out)
    assert exp.main(command)[0]["reused"] and package._files(out) == before
    with trace.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(FileExistsError, match="hand-clearance"):
        exp.main(command)
    assert package._files(source) == snapshot


@pytest.mark.parametrize("target", ["human.npz", "targets.npz", "team/hierarchy.npz",
                                    "team/glide-lm-stages.npz", "team/glide-lm.npz", "team/selected.npz"])
def test_damaged_inputs_do_not_produce_candidates(target, run, tmp_path, monkeypatch):
    source = shutil.copytree(run.parent, tmp_path/"copy")/"run"
    with (source/"clip"/target).open("ab") as f:
        f.write(b"changed")
    monkeypatch.setattr(exp, "versions", lambda _: dict(git_dirty=False, git_commit="unit"))
    monkeypatch.setattr(exp, "hand_windows", lambda *_: [[2, 17]])
    monkeypatch.setattr(exp, "solve", lambda *args: pytest.fail("unexpected solve"))
    with pytest.raises(ValueError):
        exp.main([str(source), str(tmp_path/"job")])
    assert not (tmp_path/"job/manifest.json").exists()


def test_disjoint_paths_and_no_unsourced_controls(run, tmp_path, monkeypatch):
    for dest in (run, run/"nested", run.parent):
        with pytest.raises(SystemExit):
            exp.main([str(run), str(dest)])
    with pytest.raises(SystemExit):
        exp.main([str(run), str(tmp_path/"job"), "--workers", "0"])
    monkeypatch.setattr(exp, "versions", lambda _: dict(git_dirty=True, git_commit="dirty"))
    with pytest.raises(SystemExit):
        exp.main([str(run), str(tmp_path/"job")])
    monkeypatch.setattr(exp, "versions", lambda _: dict(git_dirty=False, git_commit="unit"))
    monkeypatch.setattr(exp, "hand_windows", lambda *_: [])
    with pytest.raises(ValueError, match="no source hand events"):
        exp.main([str(run), str(tmp_path/"job")])
    assert not (tmp_path/"job").exists()
