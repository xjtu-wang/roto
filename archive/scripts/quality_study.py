"""Run a matched G1 study from a private manifest, with an isolated V0 and an explicit lock before blind solves."""
import argparse
import io
import json
import os
import subprocess
import sys
import sysconfig
import tarfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from roto import _core
from roto.quality.evidence import Policy
from roto.quality.files import dump, load
from roto.retarget.problem import REPO_ROOT

UPSTREAM = "1f715f3891b9ca5178818079d50aa68139ea9634"


def original_tree(dest):
    """Unmodified Python sources and the matching native core. Disable the editable-import hook for V0 only."""
    raw = subprocess.check_output(["git", "archive", UPSTREAM, "src/roto"], cwd=REPO_ROOT)
    with tarfile.open(mode="r:", fileobj=io.BytesIO(raw)) as tree:
        tree.extractall(dest, filter="data")
    (dest / "assets").symlink_to(REPO_ROOT / "assets", target_is_directory=True)
    lib = Path(_core.__file__).resolve()
    (dest / "src/roto" / lib.name).symlink_to(lib)
    sites = [dest / "src", sysconfig.get_path("platlib"), sysconfig.get_path("purelib")]
    return os.pathsep.join(dict.fromkeys(str(p) for p in sites))


def study(args):
    out, manifest = args.out.resolve(), args.manifest.resolve()
    entries = load(manifest)
    splits = {e["split"] for e in entries}
    if not {"dev", "blind"} <= splits <= {"dev", "blind", "probe"}:
        raise ValueError("need dev and blind, and optionally probe")
    if any(not e["id"].startswith(e["split"] + "-") or Path(e["id"]).name != e["id"] for e in entries):
        raise ValueError("use one safe filename per ID with the corresponding split prefix")
    if args.workers < 1 or not 0. < args.seconds < float("inf"):
        raise ValueError("need a positive worker count and budget")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT):
        raise ValueError("commit the study revision before solving")
    out.mkdir(parents=True, exist_ok=False)
    logs = out / "logs"
    logs.mkdir()
    tree, ref = out / "upstream", out / "reference"
    inputs, runs, audit = out / "inputs", out / "runs", out / "audit"
    dense, repairs, freeze = out / "dense", out / "repairs", out / "freeze.json"
    sites = original_tree(tree)
    workers = ["--workers", str(args.workers)]
    env = {**os.environ, **dict.fromkeys(["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"], "1")}
    extra = []
    for key in ("rig", "smplx"):
        if value := getattr(args, key):
            extra.extend(["--" + key, value.resolve()])

    def run(tag, *cmd, upstream=False):
        log = logs / (tag + ".log")
        command = [sys.executable, *map(str, cmd)]
        run_env = {**env, "PYTHONPATH": sites} if upstream else env
        with log.open("x") as f:
            print(json.dumps(command), file=f, flush=True)
            rc = subprocess.run(command, cwd=REPO_ROOT, env=run_env, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc:
            raise RuntimeError(f"{tag} failed ({rc}), see {log}")
        if not upstream:
            print(tag, "ok", flush=True)

    for key in sorted(splits):
        run("prepare-" + key, "-m", "roto.quality.prepare", manifest, "--out", inputs, "--split", key, *extra)
    dump(out / "dense.json", asdict(replace(Policy(), min_substeps=16, max_substeps=16)))

    def baseline(name):
        run("reference-" + name, "-S", "archive/scripts/quality_baseline.py", inputs / name / "human.npz",
            ref / (name + ".npz"), "--upstream", tree, upstream=True)

    for key in ("dev", "probe", "blind"):
        if key not in splits:
            continue
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(baseline, [e["id"] for e in entries if e["split"] == key]))
        split = ["--split", key]
        release, reports = out / "release" / key, out / "reports" / key
        run("solve-" + key, "-m", "roto.quality.run", inputs, "--out", runs, "--reference", ref, *split, *workers)
        if key == "dev":
            run("calibrate", "-m", "roto.quality.audit", inputs, runs, "--out", audit, "--calibrate", *split, *workers)
            run("freeze", "archive/scripts/quality_freeze.py", "--source", manifest, inputs, "--out", freeze,
                "--policy", audit / "policy.json", "--seconds", args.seconds)
        run("audit-" + key, "-m", "roto.quality.audit", inputs, runs, "--out", audit, "--stages", *split, *workers)
        run("dense-" + key, "-m", "roto.quality.audit", inputs, runs, "--out", dense,
            "--policy", out / "dense.json", *split, *workers)
        run("repair-" + key, "-m", "roto.quality.repair", inputs, runs, audit, "--out", repairs,
            "--seconds", args.seconds, "--mode", "paired", *split, *workers)
        run("release-" + key, "-m", "roto.quality.library", inputs, runs, audit, repairs, freeze,
            "--out", release, "--manifest", manifest, *split, *workers)
        run("report-" + key, "-m", "roto.quality.report", manifest, runs, audit, freeze, "--out", reports,
            "--stages", "--dense", dense, "--repairs", repairs, "--release", release, *split)
        run("residuals-" + key, "-m", "roto.quality.residuals", inputs, runs, audit, repairs, release, freeze,
            "--out", reports, *workers)
        index = load(release / "index.json")
        print(key, f"{index['admitted']}/{index['total']}", reports, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, required=True, help="new study folder")
    p.add_argument("--rig", type=Path, help="BONES-SEED SOMA rig")
    p.add_argument("--smplx", type=Path, help="SMPL-X model directory for AMASS")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seconds", type=float, default=45., help="extra wall time per clip in each repair arm")
    study(p.parse_args())


if __name__ == "__main__":
    main()
