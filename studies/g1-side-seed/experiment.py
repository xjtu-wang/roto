"""Single-arm R3 seed controls on the frozen team retry cohort.

python experiment.py RUN DEST --workers 4
The input is a completed scale pipeline. The output contains only triggered recordings
and two full-body solves per recording. Controls are read from the original run.
Review and candidate selection are separate. RUN is never modified.
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np

from roto import kin
from roto.quality.files import dump, export, load
from roto.quality.replay import read_export
from roto.quality.source import file_hash
from roto.quality.verify import CHAINS, validate_g1
from roto.retarget.clip import versions, write_npz
from roto.scale import package, pipeline
from roto.scale.motion import COSTS, MotionSolver
from roto.scale.seed import feasible, load_path
from roto.scale.soft import SoftSolver, Weights
from roto.scale.study import execute, input_motion, robot
from roto.scale.targets import construct

CONTROLS = ("glide-lm", "glide-firm", "glide-r3-arms")
METHODS = {"left": "glide-r3-left", "right": "glide-r3-right"}
ITERATIONS = 16


def _check(ok, label):
    if not ok:
        raise ValueError(f"unexpected side-seed evidence: {label}")


def columns(side):
    if side not in METHODS:
        raise ValueError("expected left or right")
    return np.asarray(CHAINS[side+"_arm"][0]) + 7


def arm_seed(team, r3, side):
    """Replace exactly seven limited hinges before the common projection."""
    if (team.ndim != 2 or team.shape != r3.shape or team.shape[1] != 36 or not len(team)
            or not np.isfinite(team).all() or not np.isfinite(r3).all()):
        raise ValueError("expected matched finite G1 trajectories")
    raw = np.array(team, float, copy=True)
    cols = columns(side)
    raw[:, cols] = r3[:, cols]
    return raw


def cohort(run):
    """Select the original retry population, including retries that kept the primary."""
    cfg, records = package._settings(run)
    _check("team" in cfg["scales"] and cfg["cost"] == asdict(COSTS["glide"])
           and cfg["refinement_iterations"] == ITERATIONS, "control settings")
    rows = load(run/"timing.json")["rows"]
    times = {r["clip"]: r for r in rows}
    published = [r for g in package.GROUPS for r in load(run/(g+".json")) if r["scale"] == "team"]
    index = {r["clip"]: r for r in published}
    _check(len(rows) == len(published) == len(records) and set(times) == set(index) == set(cfg["ids"]),
           "missing or duplicate timing or team rows")
    chosen = []
    for record in records:
        clip = record["id"]
        t, row = times[clip], index[clip]
        _check(isinstance(t["trigger"], bool) and t["trigger"] is row["retry"]
               and t["changed"] is row["changed"] and t["frames"] == row["frames"], f"retry receipt {clip}")
        if t["trigger"]:
            chosen.append(record)
    _check(chosen, "no recorded retries")
    return cfg, chosen, index


def _copy(src, dst, expected):
    _check(file_hash(src) == expected, src)
    if dst.is_symlink():
        raise FileExistsError(dst)
    if not dst.exists():
        copyfile(src, dst)
    _check(file_hash(dst) == expected, dst)


def prepare(run, out, cfg, record, indexed):
    src, dst = run/record["id"], out/record["id"]
    motion, digest = package._input(src, cfg, record)
    r = robot()
    model = kin.load_model(r.model_path)
    validate_g1(model)
    # Recheck the original selection and all candidate, seed and review digests.
    actual = package._verify_scale(run, cfg, record, "team", motion, digest, model, file_hash(r.model_path))
    _check(actual == indexed and actual["retry"], "frozen retry selection")
    spec = load(src/"input.json")
    for scale in ("team", "r3"):
        read_export(src/scale/"hierarchy.npz", model, motion)
    folder = dst/"team"
    _check(folder.resolve() == folder, "linked output directory")
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in (("input.json", file_hash(src/"input.json")), ("human.npz", digest),
                           ("targets.npz", spec["targets_sha256"])):
        _copy(src/name, dst/name, expected)


def projected(raw, robot_model, plan, folder, side):
    start = perf_counter()
    initial = feasible(SoftSolver(robot_model, plan, Weights()), raw)
    elapsed = perf_counter()-start
    # The projection is intentionally unchanged. Record any propagation to unseeded hinges
    # rather than copying a post-projection arm or forcing the other side to stay fixed.
    cols = columns(side)
    rest = np.setdiff1d(np.arange(7, 36), cols)
    with np.load(folder/"glide-lm-stages.npz", allow_pickle=False) as parent, \
            np.load(folder/"glide-r3-arms-stages.npz", allow_pickle=False) as both:
        diff = dict(max_other_vs_primary_rad=np.max(abs(initial[:, rest]-parent["initial"][:, rest])),
                    max_seeded_vs_both_rad=np.max(abs(initial[:, cols]-both["initial"][:, cols])),
                    max_projection_rad=np.max(abs(initial[:, 7:]-raw[:, 7:])))
    return initial, elapsed, diff


def solve(record, side, args):
    clip = record["id"]
    root, src = args.out/clip, args.run/clip
    folder = root/"team"
    mode = METHODS[side]
    spec = load(root/"input.json")
    control = load(src/"team"/"glide-r3-arms.json")
    team, original, team_s = load_path(src, "team/hierarchy")
    r3, other, r3_s = load_path(src, "r3/hierarchy")
    _check(original == control["local_initial_sha256"] and other == control["initial_sha256"],
           "hierarchy seed changed")
    raw = arm_seed(team, r3, side)
    key = dict(version=args.version, method=mode, scale="team", input_record=record, source_hash=spec["human_sha256"],
               targets_sha256=spec["targets_sha256"], initial_sha256=other, local_initial_sha256=original,
               seed="hierarchy", seed_scale="r3", seed_parts=side+"_arm", seed_qpos=columns(side).tolist(),
               config=asdict(COSTS["glide"]), max_iter=ITERATIONS, implementation=args.code,
               timing_sha256=args.timing, control_trace_sha256=control["trace_sha256"])
    file, trace, dest = folder/(mode+".npz"), folder/(mode+"-stages.npz"), folder/(mode+".json")
    if dest.exists():
        old = load(dest)
        if (any(old.get(k) != v for k, v in key.items()) or old["output_sha256"] != file_hash(file)
                or old["trace_sha256"] != file_hash(trace)):
            raise FileExistsError("changed single-arm job")
        return dict(clip=clip, method=mode, scale="team", reused=True)
    if trace.exists() or file.exists():
        raise FileExistsError("partial output, choose a fresh destination")
    motion, r = input_motion(root), robot()
    plan = construct(motion, r)["team"]
    with np.load(root/"targets.npz", allow_pickle=False) as z:
        for k, v in (("time", motion.time), ("source_frame", motion.source_frame),
                     ("team", plan.xyz), ("rotations", plan.rot)):
            np.testing.assert_allclose(z[k], v, atol=1.e-12, rtol=0.)
    initial, setup_s, stat = projected(raw, r, plan, src/"team", side)
    start = perf_counter()
    sv = MotionSolver(r, plan, COSTS["glide"], human=motion, seed=initial, max_iter=ITERATIONS)
    refined, log = sv.refine(initial)
    elapsed = perf_counter()-start+setup_s
    extra = {"confidence": sv.trust} if COSTS["glide"].branch else {}
    write_npz(trace, initial=initial, refined=refined, pre_projection=raw, **extra)
    export(file, refined, motion, r, key)
    dump(dest, dict(**key, **stat, output_sha256=file_hash(file), trace_sha256=file_hash(trace), solver=log,
                    warm_s=team_s+r3_s, solve_s=elapsed, extra_s=elapsed))
    return dict(clip=clip, method=mode, scale="team", seconds=round(elapsed, 2),
                iters=log["iterations"], reason=log["reason"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    args.run, args.out = args.run.resolve(strict=True), args.out.resolve()
    if args.workers < 1 or args.out.is_relative_to(args.run) or args.run.is_relative_to(args.out):
        parser.error("use disjoint directories and positive workers")
    args.version = versions(robot())
    if args.version["git_dirty"] is not False or not args.version["git_commit"]:
        parser.error("use a clean checkout")
    args.code = {"experiment.py": file_hash(Path(__file__))}
    args.timing = file_hash(args.run/"timing.json")
    cfg, records, index = cohort(args.run)
    settings = dict(timing_sha256=args.timing, settings_sha256=file_hash(args.run/"settings.json"),
                    implementation=args.code, version=args.version, controls=CONTROLS, methods=METHODS,
                    ids=[r["id"] for r in records], iterations=ITERATIONS)
    if args.out.exists() and any(args.out.iterdir()) and not (args.out/"side-seed.json").is_file():
        parser.error("use a fresh output or an existing side-seed run")
    pipeline.write_once(args.out/"side-seed.json", settings)
    for record in records:
        prepare(args.run, args.out, cfg, record, index[record["id"]])
    _check(file_hash(args.run/"timing.json") == args.timing, "changed retry list")
    pipeline.write_once(args.out/"manifest.json", records)
    jobs = [(r, side, args) for r in records for side in METHODS]
    if args.workers == 1:
        results = []
        for i, job in enumerate(jobs, 1):
            results.append(solve(*job))
            print(json.dumps(dict(done=i, total=len(jobs), **results[-1])), flush=True)
        return results
    return execute(solve, jobs, args.workers)


if __name__ == "__main__":
    main()
