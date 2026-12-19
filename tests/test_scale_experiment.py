"""The recorded G1 driver, using real freeze/settings receipts and simulated motion jobs."""
import importlib.util
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from roto.quality.files import dump, load
from roto.quality.source import file_hash
from roto.retarget.problem import REPO_ROOT
from roto.scale import pipeline


def _script(name, path):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT/path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def _archive(tmp_path, monkeypatch):
    """Create a non-alphabetic split. The pipeline independently sorts its timing list by ID."""
    monkeypatch.syspath_prepend(str(REPO_ROOT/"archive/scripts"))
    freeze = _script("scale_freeze", "archive/scripts/scale_freeze.py")
    driver = _script("experiment", "archive/studies/g1-scale/run.py")
    freeze.versions = driver.versions = lambda _: dict(git_dirty=False, git_commit="fixture")
    freeze.version = driver.version = lambda name: "fixture-"+name
    monkeypatch.setattr(pipeline, "versions", driver.versions)

    manifest = tmp_path/"held"/"manifest.json"
    manifest.parent.mkdir()
    rows = []
    for i, dataset in enumerate(["boneseed"]*18+["lafan"]*12+["amass"]*18):
        tag = f"clip-{47-i:02}"
        if dataset == "amass":
            path = manifest.parent/(tag+".npz")
            np.savez(path, gender="female", index=i)
        else:
            path = manifest.parent/(tag+".bvh")
            path.write_text(tag)
        rows.append(dict(id=tag, dataset=dataset, split="test", member=tag, path=path.name, sha256=file_hash(path)))
    dump(manifest, rows)
    driver.MANIFEST_HASH = file_hash(manifest)
    driver.COHORTS = tmp_path/"cohorts.json"
    dump(driver.COHORTS, {r["id"]: "ordinary" if i < 21 else "challenge" for i, r in enumerate(rows)})
    history = [tmp_path/"old.json", tmp_path/"stress.json"]
    for j, count in enumerate((60, 31)):
        dump(history[j], [dict.fromkeys(("id", "member", "sha256"), f"old-{j}-{i}") for i in range(count)])
    driver.HISTORY_HASHES = [file_hash(p) for p in history]
    rig = tmp_path/"rig.npz"
    rig.write_bytes(b"rig")
    (tmp_path/"SMPLX_FEMALE.npz").write_bytes(b"model")
    freeze.source_only = lambda _, records: {
        r["id"]: dict(history=dict(rms_m=.05), frames=10) for r in records}
    freeze.freeze(SimpleNamespace(out=tmp_path/"freeze.json", manifest=manifest, history=history, split="test",
                                  ids=None, cohorts=driver.COHORTS, rig=rig, smplx=tmp_path, extra=driver.VARIANTS))
    run = tmp_path/"evaluation"

    def generate(record, args):
        tag = record["id"]
        receipt = dict(trigger=tag in {"clip-07", "clip-33"}, changed=tag == "clip-33")
        dump(args.out/tag/"team"/"selected.json", receipt)
        return dict(clip=tag, **receipt)

    monkeypatch.setattr(pipeline, "generate", generate)
    monkeypatch.setattr(pipeline, "index_record", lambda *args: dict(review=[]))
    models = ["--rig", str(rig), "--smplx", str(tmp_path)]
    pipeline.main([str(manifest), "--out", str(run), "--controls", "--dense", "--split", "test",
                   "--scales", *driver.ARMS, "--workers", "1", *models])
    return driver


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    folder = tmp_path_factory.mktemp("repository")
    with pytest.MonkeyPatch.context() as patch:
        return folder, _archive(folder, patch)


@pytest.fixture
def experiment(tmp_path, monkeypatch, template):
    folder, driver = template
    shutil.copytree(folder, tmp_path, dirs_exist_ok=True)
    monkeypatch.setattr(driver, "COHORTS", tmp_path/"cohorts.json")

    calls, failures = [], {}

    def command(argv, *, check):
        assert check is False
        calls.append(argv)
        status = failures.get(len(calls), 0)
        if isinstance(status, Exception):
            raise status
        return subprocess.CompletedProcess(argv, status)

    monkeypatch.setattr(driver, "subprocess", SimpleNamespace(run=command))

    def invoke(*args):
        models = ["--rig", str(tmp_path/"rig.npz"), "--smplx", str(tmp_path)]
        monkeypatch.setattr(sys, "argv", ["run.py", *args, "--root", str(tmp_path), *models])
        driver.main()

    return SimpleNamespace(root=tmp_path, run=tmp_path/"evaluation", invoke=invoke, calls=calls, failures=failures)


def test_freeze_and_solve_protocol(experiment):
    experiment.invoke("freeze", "solve", "--history", str(experiment.root/"old.json"),
                      str(experiment.root/"stress.json"), "--workers", "3")
    freeze, solve = experiment.calls
    assert freeze[1] == "archive/scripts/scale_freeze.py"
    assert freeze[freeze.index("--extra")+1:] == list(load(experiment.root/"freeze.json")["variants"])
    assert solve[1:3] == ["-m", "roto.scale"]
    args, records = pipeline.arguments(solve[3:])
    assert args.split == "test" and args.controls and args.dense and args.workers == 3
    assert args.scales == ["native", "team", "r3"] and len(records) == 48


@pytest.mark.parametrize("field,value", [
    ("flags", ["clip-01"]), ("history_count", 90), ("history_sha256", []), ("masked_order_sha256", "new"),
    ("core_sha256", "new"), ("cost", {}), ("variants", {}), ("dense", None), ("packages", {"numpy": "other"}),
    ("fps", 30), ("reference", {}), ("split", "dev"), ("trigger_candidates", []), ("max_iterations", 60),
])
def test_frozen_protocol(experiment, field, value):
    path = experiment.root/"freeze.json"
    dump(path, {**load(path), field: value})
    with pytest.raises(ValueError, match="frozen G1 protocol"):
        experiment.invoke("package")
    assert not experiment.calls


@pytest.mark.parametrize("path,reason", [
    ("held/manifest.json", "frozen G1 protocol"), ("cohorts.json", "frozen G1 protocol"),
    ("rig.npz", "source models"), ("SMPLX_FEMALE.npz", "source models"), ("held/clip-47.bvh", "recording changed"),
])
def test_verify_sources_before_solve(experiment, path, reason):
    target = experiment.root/path
    target.write_bytes(target.read_bytes()+b"\n")
    with pytest.raises(ValueError, match=reason):
        experiment.invoke("solve")
    assert not experiment.calls


@pytest.mark.parametrize("field,value", [
    ("split", "dev"), ("controls", False), ("refinement_iterations", 30), ("methods", []), ("team_retries", []),
    ("input.fps", 30), ("input.max_iter", 16), ("input.rig", "changed"), ("input.models", {}), ("ids", None),
])
def test_changed_run_even_on_resume(experiment, field, value):
    path = experiment.run/"settings.json"
    data = load(path)
    if field.startswith("input."):
        data["input"][field.split(".")[1]] = value
    else:
        data[field] = sorted(data["ids"]) if field == "ids" else value
    dump(path, data)
    with pytest.raises(ValueError, match="run does not match"):
        experiment.invoke("summary", "--from-step", "3")
    assert not experiment.calls


@pytest.mark.parametrize("issue", ["missing", "duplicate", "foreign", "trigger", "changed"])
def test_reject_stale_or_incomplete_timing(experiment, issue):
    path = experiment.run/"timing.json"
    timing = load(path)
    rows = timing["rows"]
    if issue == "missing":
        rows.pop()
    elif issue == "duplicate":
        rows.append(rows[0])
    elif issue == "foreign":
        rows[0]["clip"] = "foreign"
    else:
        rows[7][issue] = not rows[7][issue]
    dump(path, timing)
    with pytest.raises(ValueError, match="retry receipt" if issue in ("changed", "trigger") else "timing records"):
        experiment.invoke("continuation")
    assert not experiment.calls


def test_triggered_and_full_population_are_distinct(experiment):
    experiment.invoke("continuation")
    assert [a[2] for a in experiment.calls] == [
        "roto.scale."+n for n in ("continuation", "review", "audit", "decision", "review", "audit", "tables")]
    for cmd in experiment.calls[1:3]:
        assert cmd[cmd.index("--ids")+1:] == ["clip-07", "clip-33"]
    for cmd in experiment.calls[3:]:
        assert "--ids" not in cmd
        assert "continued-selection" in cmd


def test_no_triggers_no_subprocess_or_phantom_steps(experiment):
    path = experiment.run/"timing.json"
    timing = load(path)
    for row in timing["rows"]:
        if row["trigger"]:
            row.update(trigger=False, changed=False)
            dump(experiment.run/row["clip"]/"team"/"selected.json", dict(trigger=False, changed=False))
    dump(path, timing)
    experiment.invoke("continuation")
    with pytest.raises(ValueError, match="beyond the last"):
        experiment.invoke("continuation", "--from-step", "2")
    assert not experiment.calls


def test_unfinished_invocation_remains_visible(experiment):
    experiment.failures[1] = OSError("spawn failed")
    with pytest.raises(OSError, match="spawn failed"):
        experiment.invoke("package")
    path, = (experiment.root/"invocations").glob("*.json")
    log = load(path)
    assert log["command"] == experiment.calls[0] and not log["finished"] and "returncode" not in log


def test_failed_command_receipt_and_inclusive_resume(experiment):
    e = experiment
    e.failures[3] = 17
    with pytest.raises(subprocess.CalledProcessError) as error:
        e.invoke("summary", "diagnostics")
    assert error.value.returncode == 17
    assert [a[2] for a in e.calls] == ["roto.scale.tables", "roto.scale.matched", "roto.scale.strata"]
    logs = e.root/"invocations"
    first = {p: load(p) for p in logs.glob("*.json")}
    assert sorted((r["step"], r["returncode"]) for r in first.values()) == [(1, 0), (2, 0), (3, 17)]
    for r in first.values():
        assert r["stage"] == "summary" and r["commit"] == "fixture"
        assert r["finished"] and r["wall_s"] >= 0 and r["command"] == e.calls[r["step"]-1]

    e.invoke("summary", "--from-step", "3")
    assert e.calls[3] == e.calls[2]
    assert [a[2] for a in e.calls[4:]] == ["roto.scale.episodes"]*2
    assert all(load(p) == r for p, r in first.items())
    resumed = [load(p) for p in logs.glob("*.json") if p not in first]
    assert sorted((r["step"], r["returncode"]) for r in resumed) == [(3, 0), (4, 0), (5, 0)]


@pytest.mark.parametrize("args", [
    ("summary", "--from-step", "0"), ("summary", "diagnostics", "--from-step", "2"),
    ("freeze", "--history", "a", "--from-step", "2"), ("solve", "--from-step", "2"),
])
def test_invalid_resume(experiment, args, capsys):
    with pytest.raises(SystemExit) as error:
        experiment.invoke(*args)
    assert error.value.code == 2 and "--from-step is for" in capsys.readouterr().err
    assert not experiment.calls


def test_past_last_step(experiment):
    with pytest.raises(ValueError, match="beyond the last"):
        experiment.invoke("summary", "--from-step", "6")
    assert not experiment.calls
    assert not (experiment.root/"invocations").exists()
