"""Time-matched continuation without borrowing the competing solution or changing its objective."""
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from roto import kin
from roto.quality.files import dump, export, load
from roto.quality.replay import read_export
from roto.quality.source import file_hash
from roto.retarget.clip import write_npz
from roto.scale import continuation as entry
from roto.scale.counterfactual import known


def prepare(path, *, trigger=True, cost="coupled", budget=1.5, changed=False):
    robot = entry.robot()
    q = np.tile(robot.bind_qpos, (17, 1))
    q[:, 2] = .84
    q[:, 22] = np.linspace(-.48, -.34, len(q))
    q[:, 29] = np.linspace(-.39, -.58, len(q))
    q[:, 10] = np.linspace(.4, .32, len(q))
    q[:, 16] = .39
    record = dict(id="toy", scene="flat", dataset="boneseed", group="exercise", split="dev", action="test")
    m = known(robot, q).motion
    m.meta.update(record=record, start=0, stop=len(q), binding="soma-skin", realtime_fps=120.)
    clip = path/record["id"]
    folder = clip/"team"
    folder.mkdir(parents=True)
    m.save(clip/"human.npz")
    source = file_hash(clip/"human.npz")
    dump(clip/"input.json", dict(input_record=record, human_sha256=source))
    args = SimpleNamespace(initial="primary", selection="selected", cost=cost, tag="continued", iterations=1,
                           out=path, version=dict(git_commit="test-version", git_dirty=False))
    prior = q.copy()
    prior[:, 22] -= .2
    export(folder/"primary.npz", q, m, robot, {})
    write_npz(folder/"primary-stages.npz", initial=prior, refined=q)
    meta = dict(input_record=record, scale="team", source_hash=source)
    digest = file_hash(folder/"primary.npz")
    dump(folder/"primary.json", dict(**meta, method="primary", warm_s=2.5, solve_s=1.25,
                                    config=asdict(entry.COSTS[cost]), output_sha256=digest,
                                    trace_sha256=file_hash(folder/"primary-stages.npz")))
    inspected = {"team/primary": digest}
    if trigger:
        inspected["team/other"] = "alternate"
    choice = "team/other" if changed else "team/primary"
    dump(folder/"selected.json", dict(**meta, method="selected", primary="primary", inspected=inspected,
                                     trigger=trigger, changed=changed, selected=choice, warm_s=3.75+budget,
                                     solve_s=355., candidate_review_s=79., candidate_audit_s=83.))
    return record, args, folder, m, prior


@pytest.mark.parametrize("changed", [True, False])
def test_one_clock_for_setup_and_solve_original_export_start_prior_retained(tmp_path, monkeypatch, changed):
    record, args, folder, m, prior = prepare(tmp_path, cost="guard", changed=changed)
    original, _ = read_export(folder/"primary.npz", kin.load_model(entry.robot().model_path), m)
    clock = iter([100., 100.125, 101.875])
    monkeypatch.setattr(entry, "perf_counter", lambda: next(clock))

    class Solver:
        def __init__(self, robot, mapping, cost, *, human, seed, max_iter):
            np.testing.assert_array_equal(seed, prior)
            assert mapping.name == "team" and cost == entry.COSTS["guard"]
            assert max_iter == 1 and human.meta["record"] == record

        def refine(self, start, *, deadline):
            # 2.5 + 1.25 is the cost of the primary. No selection, replay or audit overhead is included.
            assert deadline == 101.5
            np.testing.assert_array_equal(start, original)
            assert not np.array_equal(start, prior)
            return start.copy(), dict(iterations=1, reason="time_limit")

    monkeypatch.setattr(entry, "MotionSolver", Solver)
    result = entry.trial(record, "team", args)
    saved = load(folder/"continued.json")
    assert result["overrun_s"] == saved["overrun_s"] == .375 and saved["unused_s"] == 0.
    assert saved["setup_s"] == .125 and saved["refine_s"] == 1.75 and saved["solve_s"] == 1.875
    assert saved["warm_s"] == 3.75 and saved["budget_s"] == 1.5
    assert saved["stop_reason"] == "time_limit" and result["trigger"]
    assert saved["seed_sha256"] == file_hash(folder/"primary.npz")
    with np.load(folder/"continued-stages.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["initial"], original)
        np.testing.assert_array_equal(z["refined"], original)
    assert entry.trial(record, "team", args)["reused"]
    with (folder/"continued-stages.npz").open("ab") as f:
        f.write(b"broken")
    with pytest.raises(FileExistsError):
        entry.trial(record, "team", args)


@pytest.mark.parametrize("budget", [0., 60.])
def test_real_sqp_stops_and_replays_without_replacing_baseline(tmp_path, budget):
    record, args, folder, motion, _ = prepare(tmp_path, budget=budget)
    before = {f: file_hash(f) for f in folder.iterdir()}
    row = entry.trial(record, "team", args)
    assert {f: file_hash(f) for f in before} == before
    info = load(folder/"continued.json")
    assert row["reason"] == info["solver"]["reason"] == info["stop_reason"]
    if budget == 0.:
        assert row["iters"] == 0 and row["reason"] == "time_limit"
        assert row["overrun_s"] == row["seconds"] > 0.
    else:
        assert row["iters"] == 1 and row["reason"] == "max_iter"
        assert row["overrun_s"] == 0. and info["unused_s"] > 0.
    model = kin.load_model(entry.robot().model_path)
    original, _ = read_export(folder/"primary.npz", model, motion)
    exported, _ = read_export(folder/"continued.npz", model, motion)
    with np.load(folder/"continued-stages.npz", allow_pickle=False) as stages:
        np.testing.assert_array_equal(stages["initial"], original)
        np.testing.assert_allclose(stages["refined"], exported, atol=1.e-6)


def test_not_triggered_produces_nothing_and_rejects_stale_candidate(tmp_path):
    record, args, folder, *_ = prepare(tmp_path, trigger=False, budget=0.)
    original = set(folder.iterdir())
    assert entry.trial(record, "team", args)["skipped"]
    assert set(folder.iterdir()) == original
    (folder/"continued.npz").write_bytes(b"stale")
    with pytest.raises(FileExistsError):
        entry.trial(record, "team", args)


@pytest.mark.parametrize("defect", ["cost", "source", "primary", "budget", "seed", "digest", "prior"])
def test_incompatible_reference_cost_or_budget_fails_closed(tmp_path, defect):
    record, args, folder, *_ = prepare(tmp_path, cost="guard")
    path = folder/"selected.json"
    info = load(path)
    if defect == "cost":
        args.cost = "coupled"
    elif defect == "source":
        info["source_hash"] = "unknown"
    elif defect == "primary":
        info["primary"] = "other"
    elif defect == "budget":
        info["warm_s"] = 1.
    elif defect == "seed":
        info["inspected"]["team/primary"] = "other"
    elif defect in ("digest", "prior"):
        (folder/("primary.npz" if defect == "digest" else "primary-stages.npz")).write_bytes(b"broken")
    dump(path, info)
    with pytest.raises(ValueError):
        entry.trial(record, "team", args)
    assert not list(folder.glob("continued*"))


def test_cli_dispatch_skips_numerical_work_for_nonretry(tmp_path, monkeypatch):
    record, args, folder, *_ = prepare(tmp_path, trigger=False)
    manifest = tmp_path/"clips.json"
    dump(manifest, [dict(record, path="demo.bvh", sha256="source")])
    spec = load(folder.parent/"input.json")
    spec["input_record"] = load(manifest)[0]
    dump(folder.parent/"input.json", spec)
    for name in ("primary", "selected"):
        meta = load(folder/(name+".json"))
        meta["input_record"] = spec["input_record"]
        dump(folder/(name+".json"), meta)
    monkeypatch.setattr(entry, "versions", lambda _: args.version)
    seen = []
    monkeypatch.setattr(entry, "execute", lambda fn, jobs, workers: seen.extend(fn(*j) for j in jobs))
    cmd = [str(manifest), "--out", str(tmp_path), "--split", "dev", "--initial", "primary", "--cost", "coupled",
           "--selection", "selected.json", "--tag", "continued"]
    entry.main(cmd)
    assert len(seen) == 1 and seen[0]["skipped"]
    with pytest.raises(SystemExit):
        entry.main(cmd+["--tag", "primary"])
