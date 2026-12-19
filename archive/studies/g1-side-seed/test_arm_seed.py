"""Single-arm controls, using the repository's 20-frame synthetic pipeline and real G1 audits."""
import shutil
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from restricted import exp

from roto.quality.files import dump, load
from roto.quality.source import file_hash
from roto.quality.trajectory import canonical, velocities
from roto.scale import audit, package, pipeline, review, tables
from roto.scale.motion import COSTS


@pytest.mark.parametrize("side,start", [("left", 22), ("right", 29)])
def test_raw_changes_only_the_requested_seven_hinges(side, start):
    team = np.arange(5*36, dtype=float).reshape(-1, 36)
    other = -team-.125
    old, src = team.copy(), other.copy()
    mixed = exp.arm_seed(team, other, side)
    expected = old.copy()
    expected[:, start:start+7] = src[:, start:start+7]
    np.testing.assert_array_equal(mixed, expected)
    mixed[:] = 0.
    np.testing.assert_array_equal(team, old)
    np.testing.assert_array_equal(other, src)


@pytest.mark.parametrize("bad", ["unknown", "short", "shape", "nan", "empty"])
def test_reject_bad_seed(bad):
    x = np.zeros((5, 36))
    y = x.copy()
    if bad == "short":
        y = y[:-1]
    if bad == "shape":
        y, x = y[:, :-1], x[:, :-1]
    if bad == "nan":
        y[2, 7] = np.nan
    if bad == "empty":
        x, y = x[:0], y[:0]
    with pytest.raises(ValueError):
        exp.arm_seed(x, y, "both" if bad == "unknown" else "left")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[3]/"tests"))
        from test_scale_package import _run
        result = _run(tmp_path_factory.mktemp("single-arm"), dense=False, scales=("team",), jump=True)
    entry, = load(result/"timing.json")["rows"]
    assert entry["trigger"] and not entry["changed"]
    return result


def test_cohort_includes_declined_retries_and_excludes_untriggered(tmp_path, monkeypatch):
    items = [dict(id=f"clip-{i}") for i in range(12)]
    cfg = dict(ids=[r["id"] for r in items], scales=["team"], cost=asdict(COSTS["glide"]), refinement_iterations=16)
    monkeypatch.setattr(package, "_settings", lambda _: (cfg, items))
    rows = [dict(clip=r["id"], frames=10, trigger=i < 8, changed=i < 3) for i, r in enumerate(items)]
    index = [dict(clip=t["clip"], frames=10, scale="team", changed=t["changed"], retry=t["trigger"]) for t in rows]
    dump(tmp_path/"timing.json", dict(rows=rows[::-1]))
    dump(tmp_path/"screened.json", index[:7])
    dump(tmp_path/"pending.json", index[7:])
    assert exp.cohort(tmp_path)[1] == items[:8]
    rows[0]["trigger"] = False
    dump(tmp_path/"timing.json", dict(rows=rows))
    with pytest.raises(ValueError, match="retry receipt"):
        exp.cohort(tmp_path)
    dump(tmp_path/"timing.json", dict(rows=rows[1:]+[rows[1]]))
    with pytest.raises(ValueError, match="duplicate"):
        exp.cohort(tmp_path)


def test_full_solves_keep_frozen_targets_and_replay_as_standard_candidates(run, tmp_path, monkeypatch):
    out = tmp_path/"experiment"
    monkeypatch.setattr(exp, "versions", lambda _: dict(git_dirty=False, git_commit="unit"))
    snapshot = package._files(run)
    command = [str(run), str(out), "--workers", "1"]
    done = exp.main(command)
    assert {r["method"] for r in done} == {"glide-r3-left", "glide-r3-right"}
    assert load(out/"side-seed.json")["timing_sha256"] == file_hash(run/"timing.json")
    record, = load(out/"manifest.json")
    assert record["id"] == "clip"
    folder = out/"clip/team"
    assert not (folder/"selected.npz").exists() and not (folder/"glide-lm.npz").exists()
    for suffix in ("input.json", "human.npz", "targets.npz"):
        new, original = out/"clip"/suffix, run/"clip"/suffix
        assert not new.samefile(original) and file_hash(new) == file_hash(original)
    primary = run/"clip/team/glide-lm-stages.npz"
    double = run/"clip/team/glide-r3-arms-stages.npz"
    initial, h0, _ = exp.load_path(run/"clip", "team/hierarchy")
    alternate, h1, _ = exp.load_path(run/"clip", "r3/hierarchy")
    args = Namespace(out=out, cfg=pipeline.REGULAR, version=dict(git_dirty=False, git_commit="unit"),
                     label="review", review="review", pairs=[("team", m) for m in exp.METHODS.values()])
    for side, name in exp.METHODS.items():
        f, saved = folder/(name+".npz"), folder/(name+"-stages.npz")
        meta = load(folder/(name+".json"))
        assert meta["source_hash"] == file_hash(out/"clip/human.npz")
        assert meta["targets_sha256"] == file_hash(run/"clip/targets.npz")
        assert meta["method"] == name and meta["scale"] == "team"
        assert meta["trace_sha256"] == file_hash(saved) and meta["output_sha256"] == file_hash(f)
        assert meta["initial_sha256"] == h1 and meta["local_initial_sha256"] == h0
        assert meta["seed_parts"] == side+"_arm" and meta["seed_scale"] == "r3"
        assert meta["max_iter"] == 16 and meta["config"] == asdict(COSTS["glide"])
        assert meta["control_trace_sha256"] == file_hash(double)
        cols = list(range(22, 29)) if side == "left" else list(range(29, 36))
        assert meta["seed_qpos"] == cols
        with np.load(primary) as a, np.load(double) as b, np.load(saved) as z, np.load(f) as data:
            seed = initial.copy()
            seed[:, cols] = alternate[:, cols]
            np.testing.assert_array_equal(z["pre_projection"], seed)
            expected = a["initial"].copy()
            expected[:, cols] = b["initial"][:, cols]
            np.testing.assert_array_equal(z["initial"], expected)
            np.testing.assert_array_equal(canonical(z["refined"]).astype(np.float32), data["qpos"])
            np.testing.assert_array_equal(velocities(data["qpos"].astype(float), data["time"]), data["qvel"])
        review.review(record, "team", name, args)
    args.label = "audit"
    assert audit.run(record, args)["measured"] == 2
    for side, name in exp.METHODS.items():
        row, _, audit_record = tables.read_record(out, record, "team", name, "review", "audit")
        assert row["method"] == "team/"+name
        assert set(audit_record["stages"]) == {"initial", "refined", "export"}
    before = package._files(out)
    assert all(r["reused"] for r in exp.main(command)) and package._files(out) == before
    assert package._files(run) == snapshot
    with (folder/"glide-r3-right-stages.npz").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(FileExistsError, match="single-arm"):
        exp.main(command)
    assert package._files(run) == snapshot


@pytest.mark.parametrize("target", ["human.npz", "targets.npz", "team/hierarchy.npz", "r3/hierarchy.npz",
                                    "team/glide-lm-stages.npz", "team/glide-r3-arms.npz", "team/selected.npz"])
def test_damaged_frozen_run_never_launches_a_solve(run, tmp_path, monkeypatch, target):
    copy = shutil.copytree(run.parent, tmp_path/"copy")/"run"
    with (copy/"clip"/target).open("ab") as f:
        f.write(b"changed")
    monkeypatch.setattr(exp, "versions", lambda _: dict(git_dirty=False, git_commit="unit"))
    monkeypatch.setattr(exp, "solve", lambda *args: pytest.fail("unexpected solve"))
    out = tmp_path/"job"
    with pytest.raises(ValueError):
        exp.main([str(copy), str(out)])
    assert not (out/"manifest.json").exists()


def test_disjoint_directories_positive_workers_and_source_identity(run, tmp_path, monkeypatch):
    for dest in (run, run/"nested", run.parent):
        with pytest.raises(SystemExit):
            exp.main([str(run), str(dest)])
    with pytest.raises(SystemExit):
        exp.main([str(run), str(tmp_path/"out"), "--workers", "0"])
    monkeypatch.setattr(exp, "versions", lambda _: dict(git_dirty=True, git_commit="dirty"))
    with pytest.raises(SystemExit):
        exp.main([str(run), str(tmp_path/"out")])
