"""Paired supplementary study. Read a completed run and write into a separate directory."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np

from roto.g1 import wrist
from roto.g1.wrist import WristSolver
from roto.quality.files import dump, export, load
from roto.quality.source import file_hash
from roto.retarget.clip import versions, write_npz
from roto.scale.motion import COSTS
from roto.scale.seed import feasible, load_path
from roto.scale.soft import SoftSolver, Weights
from roto.scale.study import execute, input_motion, robot
from roto.scale.targets import SCALES, construct

# hand rate precision (s²/rad²), tracking versus damping, pose multiplier
VARIANTS = {
    "rerun": (0., True, 1.),
    "pose": (0., True, 2.),
    "damp": (.35, False, 1.),
    "track": (.35, True, 1.),
    "track40": (.35, True, 1.),
}
CONTROLS = ("glide", "glide-no-soft")


def copy_checked(path, target, checksum):
    if not checksum or file_hash(path) != checksum:
        raise ValueError(f"changed source {path}")
    if not target.exists():
        copyfile(path, target)
    if file_hash(target) != checksum:
        raise ValueError(f"conflicting copy {target}")


def configuration(control, variant):
    if control not in CONTROLS:
        raise ValueError("unknown position profile")
    weight, track, posture = VARIANTS[variant]
    cost = COSTS[control]
    cost = replace(cost, wrist_axis=posture*cost.wrist_axis)
    prefix = "wrist" if control == "glide" else "quadratic"
    return f"{prefix}-{variant}", cost, weight, track, .040 if variant == "track40" else .018


def prepare(src, dst, scales, control="glide"):
    if control not in CONTROLS:
        raise ValueError("unknown position profile")
    parent_name = control + "-lm"
    meta = load(src / "input.json")
    record = meta["input_record"]
    if record["id"] != src.name or not src.name or src.name != dst.name:
        raise ValueError("unexpected recording name")
    dst.mkdir(exist_ok=True, parents=True)
    for filename, checksum in (("input.json", file_hash(src/"input.json")),
                               ("human.npz", meta["human_sha256"]), ("targets.npz", meta["targets_sha256"])):
        copy_checked(src/filename, dst/filename, checksum)
    for scale in scales:
        parent = load(src/scale/(parent_name+".json"))
        if (parent["input_record"] != record or parent["source_hash"] != meta["human_sha256"]
                or parent["method"] != parent_name or parent["scale"] != scale
                or parent["seed"] != "hierarchy" or parent["seed_scale"] != scale
                or parent["max_iter"] != 16 or parent["config"] != asdict(COSTS[control])):
            raise ValueError(f"incompatible control {src.name}/{scale}")
        (dst / scale).mkdir(exist_ok=True)
        for name, checksum in ((parent_name+".json", file_hash(src/scale/(parent_name+".json"))),
                               (parent_name+".npz", parent["output_sha256"]),
                               (parent_name+"-stages.npz", parent["trace_sha256"])):
            copy_checked(src/scale/name, dst/scale/name, checksum)
    return record


def solve(record, scale, variant, args):
    clip = record["id"]
    folder = args.out/clip/scale
    parent_name = args.control + "-lm"
    parent = load(folder/(parent_name+".json"))
    mode, cost, w, track, sigma = configuration(args.control, variant)
    file, dest = folder/(mode+".npz"), folder/(mode+".json")
    stage = folder/(mode+"-stages.npz")
    key = dict(version=args.version, input_record=record, source_hash=parent["source_hash"],
               method=mode, scale=scale, initial_sha256=parent["initial_sha256"],
               targets_sha256=load(folder.parent/"input.json")["targets_sha256"],
               control_trace_sha256=parent["trace_sha256"], implementation=args.code,
               seed="hierarchy", seed_scale=scale, max_iter=16, config=asdict(cost),
               wrist_rate=w, track=track, reference_sigma_s=sigma)
    if dest.exists():
        r = load(dest)
        if (any(r[k] != v for k, v in key.items()) or r["output_sha256"] != file_hash(file)
                or r["trace_sha256"] != file_hash(stage)):
            raise FileExistsError(f"changed result at {dest}")
        return dict(clip=clip, scale=scale, method=mode, reused=True)
    if stage.exists() or file.exists():
        raise FileExistsError("orphan output, use a new directory")
    motion, r = input_motion(folder.parent), robot()
    plan = construct(motion, r)[scale]
    with np.load(folder.parent/"targets.npz", allow_pickle=False) as z:
        for k, v in [("rotations", plan.rot), (scale, plan.xyz), ("time", motion.time)]:
            np.testing.assert_allclose(z[k], v, atol=1.e-12, rtol=0.)
    q, digest, warm_s = load_path(args.run/clip, scale+"/hierarchy")
    if digest != parent["initial_sha256"]:
        raise ValueError("hierarchy seed changed")
    tic = perf_counter()
    initial = feasible(SoftSolver(r, plan, Weights()), q)
    setup_s = perf_counter()-tic
    with np.load(folder/(parent_name+"-stages.npz"), allow_pickle=False) as z:
        np.testing.assert_array_equal(z["initial"], initial)
    tic = perf_counter()
    solver = WristSolver(r, plan, cost, human=motion, seed=initial, max_iter=16,
                         weight=w, tracking=track, sigma_s=sigma)
    refined, info = solver.refine(initial)
    elapsed = perf_counter() - tic + setup_s
    if variant == "rerun":
        with np.load(folder/(parent_name+"-stages.npz"), allow_pickle=False) as z:
            np.testing.assert_allclose(z["refined"], refined, atol=1.e-10, rtol=0.)
    write_npz(stage, initial=initial, refined=refined)
    export(file, refined, motion, r, key)
    dump(dest, dict(**key, output_sha256=file_hash(file), trace_sha256=file_hash(stage),
                    solver=info, solve_s=elapsed, warm_s=warm_s))
    return dict(clip=clip, method=mode, scale=scale, seconds=round(elapsed, 2), reason=info["reason"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ids", nargs="+")
    p.add_argument("--scales", nargs="+", choices=SCALES, default=["team"])
    p.add_argument("--control", choices=CONTROLS, default="glide", help="position loss of the archived control")
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=["pose", "damp", "track"])
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    args.run, args.out = args.run.resolve(), args.out.resolve()
    if args.out.is_relative_to(args.run) or args.run.is_relative_to(args.out):
        p.error("input and output trees must be disjoint")
    ids = args.ids or sorted(f.parent.name for f in args.run.glob("*/input.json"))
    if (not ids or any(Path(i).name != i or i in ("", ".", "..") for i in ids) or args.workers < 1
            or any(len(a) != len(set(a)) for a in (ids, args.scales, args.variants))):
        p.error("expected unique clip IDs, variants, scales and positive worker count")
    args.version = versions(robot())
    if args.version["git_dirty"] is not False or not args.version["git_commit"]:
        p.error("use a clean checkout")
    args.code = {k: file_hash(Path(wrist.__file__) if k == "wrist.py" else Path(__file__).with_name(k))
                 for k in ("experiment.py", "wrist.py")}
    records = [prepare(args.run/i, args.out/i, args.scales, args.control) for i in ids]
    if len({r["split"] for r in records}) != 1:
        p.error("run one split per directory")
    path = args.out/"manifest.json"
    if path.exists() and load(path) != records:
        p.error("recording list changed")
    if not path.exists():
        dump(path, records)
    execute(solve, [(r, s, v, args) for r in records for s in args.scales for v in args.variants],
            args.workers)


if __name__ == "__main__":
    main()
