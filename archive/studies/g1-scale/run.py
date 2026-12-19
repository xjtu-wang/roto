"""Recorded G1 experiment. Run from the repository root in a clean checkout. See README.md."""
import argparse
import platform
import shlex
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from roto import _core
from roto.quality.files import dump, load
from roto.quality.source import file_hash
from roto.retarget.clip import versions
from roto.retarget.problem import REPO_ROOT
from roto.scale import masked, pipeline, reference, study
from roto.scale.motion import COSTS

HERE = Path(__file__).resolve().parent
COHORTS = HERE/"cohorts.json"
MANIFEST_HASH = "4a4bf76153f8bedd44e2c81e0c834ed4fe54e672504a605a3dafbca507975f14"
HISTORY_HASHES = ["bada1f6c5f3ddaf4ff5684e702bfe3d807fa51002d0578d813f5754edb789061",
                  "31c3b275a9e14571fdd8069fca194c6a16dc4b8c0b305b5b6d2fdc44689f4ad5"]
PROFILE = "glide"
PRIMARY = PROFILE+"-lm"
ARMS = ("native", "team", "r3")
VARIANTS = ["position", PROFILE+"-half", PROFILE+"-double", "light", PROFILE+"-light"] + [
    PROFILE+"-no-"+term for term in ("soft", "direction", "support", "integral", "leg", "edge", "rate",
                                     "spin", "arc", "prominence", "proximity", "reserve", "velocity", "axis",
                                     "smoothing", "adaptive", "skin", "body", "base", "orientation", "returns",
                                     "crossing", "separation", "topology", "filter")]
REFERENCE = "team/hierarchy"
FINAL = "team/selected"
COMPARISONS = (REFERENCE, FINAL, "team/"+PRIMARY, "native/"+PRIMARY, "r3/"+PRIMARY)
STAGES = ("freeze", "solve", "package", "visual", "summary", "diagnostics", "ablate", "continuation", "routes")


def check(args, require_run=True):
    """Check the receipt before each independent stage. Do not reuse a visualization from a changed group."""
    meta = load(args.root/"freeze.json")
    fixed = dict(split="test", fps=pipeline.FPS, reference=asdict(reference.Settings()),
                 trigger_candidates=list(pipeline.RETRIES), controls=list(pipeline.CONTROLS),
                 max_iterations=30, extra_iterations=16, pairing=REFERENCE, iterations=10000,
                 bootstrap_seed=197703, masked_seed=197703, slack_mm=[0, 2, 5])
    valid = (all(meta[k] == v for k, v in fixed.items()) and meta["version"] == versions(study.robot())
             and meta["python"] == platform.python_version()
             and meta["history_sha256"] == HISTORY_HASHES
             and meta["core_sha256"] == file_hash(Path(_core.__file__))
             and all(file_hash(REPO_ROOT/name) == digest for name, digest in meta["implementation"].items())
             and all(version(package) == actual for package, actual in meta["packages"].items())
             and meta["manifest_sha256"] == file_hash(args.manifest) == MANIFEST_HASH
             and meta["cohorts_sha256"] == file_hash(COHORTS)
             and not meta["flags"] and meta["history_count"] == 91
             and meta["counts"] == dict(amass=18, boneseed=18, lafan=12)
             and meta["profile"] == PROFILE == pipeline.PROFILE
             and meta["cost"] == asdict(COSTS[PROFILE])
             and meta["variants"] == {v: asdict(COSTS[v]) for v in VARIANTS}
             and meta["regular"] == asdict(pipeline.REGULAR)
             and meta["dense"] == asdict(pipeline.DENSE)
             and meta["masked_order_sha256"] == study.fingerprint(masked.ordering(load(args.manifest))))
    if not valid:
        raise ValueError("the frozen G1 protocol or recording split differs")
    if not require_run and pipeline.verify_sources(args, load(args.manifest)) != meta["source_models"]:
        raise ValueError("source models changed after freezing")
    if require_run:
        settings = load(args.root/"evaluation"/"settings.json")
        expected = dict(split="test", scales=list(ARMS), profile=PROFILE, controls=True,
                        refinement_iterations=16, team_retries=list(pipeline.RETRIES))
        if (any(settings[k] != v for k, v in expected.items())
                or settings["input"]["fps"] != meta["fps"] or settings["input"]["max_iter"] != 30
                or settings["input"]["version"] != meta["version"] or settings["manifest_sha256"] != MANIFEST_HASH
                or file_hash(args.root/"evaluation"/settings["manifest"]) != MANIFEST_HASH
                or any(settings["input"][k] != v for k, v in meta["source_models"].items())
                or settings["cost"] != meta["cost"] or settings["reference"] != meta["reference"]
                or settings["policy"] != meta["regular"] or settings["dense"] != meta["dense"]
                or settings["methods"] != pipeline.methods(ARMS, True)
                or settings["ids"] != list(meta["nearest"])
                or settings["ids"] != [r["id"] for r in load(args.manifest)]):
            raise ValueError("run does not match the frozen inputs and primary method")
        folder = args.root/"evaluation"
        timing = load(folder/"timing.json")
        rows = {r["clip"]: r for r in timing["rows"]}
        if len(rows) != len(timing["rows"]) or set(rows) != set(settings["ids"]):
            raise ValueError("timing records do not match the recording split")
        for tag, row in rows.items():
            choice = load(folder/tag/"team"/"selected.json")
            if any(row[k] != choice[k] for k in ("trigger", "changed")):
                raise ValueError(f"retry receipt differs for {tag}")


def run(args, stage):
    root = args.root
    run_dir = root/"evaluation"
    src = (args.manifest, "--out", run_dir, "--split", "test")
    w = ("--workers", args.workers)
    common = (*src, *w, "--scales", "team")
    models = ("--rig", args.rig, "--smplx", args.smplx)
    step = 0

    def command(*opts):
        nonlocal step
        step += 1
        if step < args.from_step:
            print(f"Skipped {stage} step {step} at operator request", flush=True)
            return
        a = [str(x) for x in (sys.executable, *opts)]
        print(f"{stage} step {step}  {shlex.join(a)}", flush=True)
        start = datetime.now(UTC)
        target = root/"invocations"/f"{stage}-{step:02}-{start:%Y%m%dT%H%M%S%fZ}.json"
        log = dict(stage=stage, step=step, command=a, started=start.isoformat(),
                   commit=versions(study.robot())["git_commit"], finished=False)
        dump(target, log)
        t = perf_counter()
        result = subprocess.run(a, check=False)
        dump(target, dict(log, wall_s=perf_counter()-t, finished=True, returncode=result.returncode))
        result.check_returncode()

    def invoke(name, *opts):
        command("-m", "roto.scale."+name, *opts)

    def verify(names, *more):
        invoke("review", *common, "--methods", *names, *more)
        invoke("audit", *common, "--methods", *names, "--label", "checked", *more)

    def report(folder, names, refs, scales=("team",)):
        invoke("tables", *src, "--dest", root/folder, "--label", "checked", "--cohorts", COHORTS,
               "--scales", *scales, "--methods", *names, "--compare", *refs, "--iterations", "10000")

    if stage == "freeze":
        command("archive/scripts/scale_freeze.py", args.manifest, "--history", *args.history, *models,
                "--out", root/"freeze.json", "--cohorts", COHORTS, "--extra", *VARIANTS)
        check(args, False)
        return
    check(args, stage != "solve")
    if stage == "solve":
        command("-m", "roto.scale", *src, *models, *w, "--controls", "--dense", "--scales", *ARMS)
        check(args)
    elif stage == "package":
        invoke("package", run_dir, root/"packages")
    elif stage == "visual":
        invoke("masked", run_dir, root/"visual", "--views", "front", "side", "--batches", "2")
    elif stage == "summary":
        report("tablesFinal", ("plain", "firm", "hierarchy", PRIMARY, FINAL),
               (REFERENCE, "team/"+PRIMARY, "native/plain"), ARMS)
        summary = root/"tablesFinal"/"summary.json"
        invoke("matched", summary, root/"matched", "--methods", FINAL, "team/"+PRIMARY, "team/firm",
               "team/plain", "r3/"+PRIMARY, "native/"+PRIMARY)
        invoke("strata", summary, root/"strata", "--run", run_dir, "--methods", FINAL, "team/"+PRIMARY,
               "r3/"+PRIMARY, "native/"+PRIMARY, "--iterations", "10000")
        invoke("episodes", run_dir, root/"episodes", "--label", "checked", "--baseline", REFERENCE,
               "--methods", *COMPARISONS[1:])
        invoke("episodes", run_dir, root/"retries", "--label", "checked", "--baseline", "team/"+PRIMARY,
               "--methods", FINAL)
    elif stage == "diagnostics":
        invoke("reach", *src, "--dest", root/"reach-test.json")
        invoke("overlap", *src, "--scales", *ARMS, "--methods", *COMPARISONS, "--dest", root/"overlapFinal")
        invoke("linkcheck", run_dir, root/"linkFrames", "--methods", REFERENCE, FINAL)
        invoke("doccheck", run_dir, root/"r3-criteria", "--mirror", "--methods", *COMPARISONS)
        invoke("slidecheck", run_dir, root/"contactFinal", "--methods", *COMPARISONS)
    elif stage == "ablate":
        invoke("improve", *common, "--initial", "hierarchy", "--iterations", "16", "--tag", "lm",
               "--methods", *VARIANTS)
        outputs = [m+"-lm" for m in VARIANTS]
        verify(outputs)
        report("tablesRemoval", ("hierarchy", PRIMARY, "selected", *outputs),
               ("team/"+PRIMARY, REFERENCE, "team/position-lm"))
        invoke("boundary", run_dir, root/"boundary", "--methods", f"team/{PROFILE}-no-edge-lm", "team/"+PRIMARY)
        invoke("matched", root/"tablesRemoval"/"summary.json", root/"matchedRemoval", "--methods",
               f"team/{PROFILE}-half-lm", f"team/{PROFILE}-double-lm", "team/position-lm", f"team/{PROFILE}-no-soft-lm")
        invoke("slidecheck", run_dir, root/"contactRemoval", "--methods", f"team/{PROFILE}-no-filter-lm",
               "team/"+PRIMARY, "team/light-lm", f"team/{PROFILE}-light-lm")
    elif stage == "continuation":
        ids = [x["clip"] for x in load(run_dir/"timing.json")["rows"] if x["trigger"]]
        if not ids:
            if args.from_step > 1:
                raise ValueError("requested step beyond the last command")
            print("No trigger in the run")
            return
        invoke("continuation", *common, "--initial", PRIMARY, "--cost", PROFILE, "--selection", "selected",
               "--tag", "continued")
        verify(["continued"], "--ids", *ids)
        invoke("decision", *common, "--initial", PRIMARY, "--candidates", "continued",
               "--label", "checked", "--tag", "continued-selection")
        verify(["continued-selection"])
        report("tablesContinuation", (PRIMARY, "selected", "continued-selection"), ("team/"+PRIMARY,))
    elif stage == "routes":
        modes = ("full-whole", "full-dp", "guide-dp")
        invoke("routes", *common, "--stages", "make", *modes, "--profile", PROFILE)
        names = ["bank-"+s+"-"+PROFILE for s in modes]
        verify(names)
        report("tablesRoutes", ("hierarchy", PRIMARY, *names), ("team/"+PRIMARY, "team/"+names[0]))
    if step < args.from_step:
        raise ValueError("requested step beyond the last command")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stages", nargs="+", choices=STAGES)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--history", nargs="+", type=Path)
    p.add_argument("--rig", type=Path)
    p.add_argument("--smplx", type=Path)
    p.add_argument("--workers", default=4, type=int)
    p.add_argument("--from-step", type=int, default=1, help="restart a single stage at this 1-based command number")
    args = p.parse_args()
    if args.from_step != 1 and (args.from_step < 1 or len(args.stages) != 1 or args.stages[0] in ("freeze", "solve")):
        p.error("--from-step is for a single post-processing stage only")
    args.manifest = args.root/"held"/"manifest.json"
    if args.workers < 1 or "freeze" in args.stages and not args.history:
        p.error("use positive --workers and include the source manifests with --history for freeze")
    if set(args.stages) & {"freeze", "solve"} and not (args.rig and args.smplx):
        p.error("provide --rig and --smplx when freezing or solving")
    for stage in args.stages:
        print(f"Starting {stage}", flush=True)
        run(args, stage)
        print(f"Completed {stage}", flush=True)


if __name__ == "__main__":
    main()
