"""Run and record motion-preserving SQP candidates on the same exported start or a second scale's warm path."""
from dataclasses import asdict
from time import perf_counter

import numpy as np

from ..quality.files import dump, export, load
from ..quality.source import file_hash
from ..retarget.clip import versions
from .motion import COSTS, MotionSolver
from .study import execute, input_motion, parser, records, robot
from .targets import SCALES, construct


def improve(record, scale, mode, args):
    root = args.out / record["id"]
    folder = root / scale
    method = mode + ("" if not args.seed_scale else "-" + args.seed_scale)
    source = root / (args.seed_scale or scale)
    base = args.initial
    initial = source / f"{base}.npz"
    info = load(source / ("warm.json" if base == "initial" else f"{base}.json"))
    spec = load(root / "input.json")
    if spec["input_record"] != record or info["source_hash"] != spec["human_sha256"]:
        raise ValueError("incompatible source")
    digest = file_hash(initial)
    if digest != info["initial_sha256" if base == "initial" else "output_sha256"]:
        raise ValueError("changed initial trajectory")
    key = dict(version=args.version, input_record=record, source_hash=spec["human_sha256"], initial_sha256=digest,
               seed_scale=args.seed_scale or scale, seed=base, config=asdict(COSTS[mode]), method=method, scale=scale,
               max_iter=args.iterations)
    dest, file = folder / f"{method}.json", folder / f"{method}.npz"
    if dest.exists():
        data = load(dest)
        if any(data.get(k) != v for k, v in key.items()) or data["output_sha256"] != file_hash(file):
            raise FileExistsError(f"changed settings or output for {dest}")
        return dict(clip=record["id"], method=method, scale=scale, reused=True)
    m, r = input_motion(root), robot()
    plan = construct(m, r)[scale]
    with np.load(initial, allow_pickle=False) as z:
        q0 = z["qpos"].astype(float)
    start = perf_counter()
    solver = MotionSolver(r, plan, COSTS[mode], human=m, max_iter=args.iterations)
    q, log = solver.refine(q0)
    solve_s = perf_counter() - start
    warm = load(source / "warm.json")["elapsed_s"]
    export(file, q, m, r, key)
    dump(dest, dict(**key, output_sha256=file_hash(file), solver=log, extra_s=solve_s,
                    solve_s=solve_s + info.get("solve_s", 0.), warm_s=warm))
    return dict(clip=record["id"], method=method, scale=scale, iters=log["iterations"], reason=log["reason"],
                extra_s=round(solve_s, 3))


def main():
    p = parser()
    p.add_argument("--methods", nargs="+", required=True, choices=COSTS)
    p.add_argument("--iterations", type=int, default=16)
    p.add_argument("--initial", choices=["initial", "firm"], default="firm")
    p.add_argument("--seed-scale", choices=SCALES)
    args = p.parse_args()
    if args.iterations < 1:
        p.error("iterations must be positive")
    args.version = versions(robot())
    if args.version["git_dirty"]:
        p.error("use a clean commit")
    execute(improve, [(r, s, mode, args) for r in records(args) for s in args.scales
                      for mode in args.methods], args.workers)


if __name__ == "__main__":
    main()
