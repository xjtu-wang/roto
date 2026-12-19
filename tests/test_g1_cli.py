"""The public executable must always run the complete release, with no research configuration needed."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import conftest
from roto import cli
from roto.g1 import DEFAULT, VERSION
from roto.quality.files import load
from roto.quality.source import file_hash
from roto.retarget.problem import REPO_ROOT

COMMANDS = ([str(Path(sys.executable).with_name("roto"))], [sys.executable, "-m", "roto"],
            [sys.executable, "-m", "roto.cli"])


@pytest.mark.parametrize("command", COMMANDS)
def test_help_and_version_are_unambiguous(command, tmp_path):
    def output(flag):
        return subprocess.run([*command, flag], cwd=tmp_path, text=True, capture_output=True, check=True).stdout
    assert VERSION in output("--version") and DEFAULT == "B40"
    help_text = output("--help")
    assert "R3 + B40" in help_text
    for option in ("--profile", "--controls", "--scales", "--robot", "Q40", "a3_ultra"):
        assert option not in help_text


def example(folder):
    path = conftest.write_fixture_bvh(folder/"input.bvh")
    lines = path.read_text().splitlines()
    i = lines.index("Frames: 160")
    path.write_text("\n".join(lines[:i]+["Frames: 20"]+lines[i+1:i+22])+"\n")
    return path


def test_release_run_resume_and_evidence(tmp_path):
    dest = tmp_path/"run"
    argv = [str(example(tmp_path)), "--dataset", "boneseed", "--rig", str(conftest.RIG), "--out", str(dest)]
    proc = subprocess.run([*COMMANDS[0], *argv], cwd=tmp_path, text=True, capture_output=True, check=True)
    summary = json.loads(proc.stdout.splitlines()[-1])
    assert summary == dict(release=VERSION, scale="r3", profile="B40", total=1, screened=1,
                           pending=0, retried=0, changed=0, index=str(dest/"robot/index.json"))
    config = load(dest/"settings.json")
    assert not any(config[k] for k in ("research", "controls", "benchmark", "continuation"))
    assert list(config["profiles"]) == ["B40"] and config["iterations"] == 16
    assert config["wrist_sigma_s"] == .040 and config["wrist_rate"] == .35
    assert config["dense"]["min_substeps"] == config["dense"]["max_substeps"] == 16
    assert config["seeds"] == ["firm", "arms"]
    assert list(load(dest/"summary.json")) == ["B40_full"]
    selected = load(dest/"results/clip/B40_full.json")["row"]
    assert selected["denseChecks"] == 19*15 and selected["released"] == 1
    choice = load(dest/"results/clip/B40-decision.json")
    entry, = load(dest/"robot/index.json")
    assert entry["export_sha256"] == choice["scores"][choice["selected"]["full"]]["sha256"]
    assert entry["file"] == "robot/B40/screened/clip.npz"
    assert file_hash(dest/entry["file"]) == entry["sha256"]
    with np.load(dest/entry["file"], allow_pickle=False) as z:
        assert z["joint_names"][0] == "floating_base_joint" and len(z["joint_names"][1:]) == 29
        assert z["qpos"].shape == (20, 36) and z["qvel"].shape == (20, 35)
        assert z["fps"] == 120 and np.isfinite(z["qpos"]).all()
    complete = file_hash(dest/"complete.json")
    replay = subprocess.run([*COMMANDS[1], *argv], cwd=tmp_path, text=True, capture_output=True, check=True)
    assert '"reused": true' in replay.stdout
    assert complete == file_hash(dest/"complete.json")
    with (dest/entry["file"]).open("ab") as output:
        output.write(b"damage")
    with pytest.raises(SystemExit, match="changed file"):
        cli.main(argv)


@pytest.mark.parametrize("options", (["--profile", "q40"], ["--scales", "native"], ["--benchmark"],
                                     ["--controls"], ["--robot", "a3_ultra_t3d0"], ["--workers", "0"]))
def test_no_accidental_legacy_or_research_dispatch(tmp_path, options):
    with pytest.raises(SystemExit) as exc:
        cli.main([str(example(tmp_path)), "--out", str(tmp_path/"run"), "--dataset", "boneseed",
                  "--rig", str(conftest.RIG), *options])
    assert exc.value.code == 2 and not (tmp_path/"run").exists()


def test_manifest_cannot_overlap_output(tmp_path):
    manifest = tmp_path/"selected.json"
    manifest.write_text(json.dumps([dict(id="robot", split="test", dataset="lafan", path="a", sha256="0"*64)]))
    with pytest.raises(SystemExit) as exc:
        cli.main([str(manifest), "--out", str(tmp_path/"run"), "--split", "test"])
    assert exc.value.code == 2


def test_user_facing_docs_expose_only_the_release():
    for page in ("README.md", "docs/index.md"):
        text = (REPO_ROOT/page).read_text()
        assert "R3 + B40" in text and "robot/index" in text
        assert "--profile" not in text and "Q40" not in text and "codex/" not in text
