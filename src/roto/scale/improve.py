"""Run and record motion-preserving SQP candidates on the same exported start or a second scale's warm path."""
from dataclasses import asdict
from time import perf_counter

import numpy as np

from ..quality.files import dump, export, load
from ..quality.source import file_hash
from ..quality.verify import CHAINS
from ..retarget.clip import versions, write_npz
from .motion import COSTS, MotionSolver
from .seed import feasible, load_path
from .soft import SoftSolver, Weights
from .study import execute, input_motion, parser, records, robot
from .targets import SCALES, construct


def arm_start(local, alternate):
    """Initialize just the two serial arm chains. Do not change the reference or import another base path."""
    if local.shape != alternate.shape or local.ndim != 2 or local.shape[1] != 36:
        raise ValueError("expected matched G1 qpos")
    q = local.copy()
    for part in ("left_arm", "right_arm"):
        cols = np.array(CHAINS[part][0])+7
        q[:, cols] = alternate[:, cols]
    return q


def improve(record, scale, mode, args):
    root = args.out / record["id"]
    folder = root / scale
    method = mode + ("" if not args.seed_scale else "-" + args.seed_scale) + (f"-{args.tag}" if args.tag else "")
    base = args.initial
    spec = load(root / "input.json")
    if spec["input_record"] != record:
        raise ValueError("incompatible source")
    raw, digest, cost = load_path(root, f"{args.seed_scale or scale}/{base}")
    key = dict(version=args.version, input_record=record, source_hash=spec["human_sha256"], initial_sha256=digest,
               seed_scale=args.seed_scale or scale, seed=base, config=asdict(COSTS[mode]), method=method, scale=scale,
               max_iter=args.iterations)
    if args.seed_parts == "arms":
        same, origin, seconds = load_path(root, f"{scale}/{base}")
        raw = arm_start(same, raw)
        key.update(seed_parts="arms", local_initial_sha256=origin)
        cost += seconds
    dest, file = folder / f"{method}.json", folder / f"{method}.npz"
    if dest.exists():
        data = load(dest)
        if any(data.get(k) != v for k, v in key.items()) or data["output_sha256"] != file_hash(file):
            raise FileExistsError(f"changed settings or output for {dest}")
        return dict(clip=record["id"], method=method, scale=scale, reused=True)
    m, r = input_motion(root), robot()
    plan = construct(m, r)[scale]
    start = perf_counter()
    q0 = feasible(SoftSolver(r, plan, Weights()), raw)
    solver = MotionSolver(r, plan, COSTS[mode], human=m, seed=q0, max_iter=args.iterations)
    q, log = solver.refine(q0)
    solve_s = perf_counter() - start
    trace = folder / (method + "-stages.npz")
    extra = {"confidence": solver.trust} if COSTS[mode].branch else {}
    write_npz(trace, initial=q0, refined=q, **extra)
    export(file, q, m, r, key)
    dump(dest, dict(**key, output_sha256=file_hash(file), solver=log, extra_s=solve_s,
                    max_projection_rad=np.max(np.abs(q0[:, 7:] - raw[:, 7:])), trace_sha256=file_hash(trace),
                    solve_s=solve_s, warm_s=cost))
    return dict(clip=record["id"], method=method, scale=scale, iters=log["iterations"], reason=log["reason"],
                extra_s=round(solve_s, 3))


def main():
    p = parser()
    p.add_argument("--methods", nargs="+", required=True, choices=COSTS)
    p.add_argument("--iterations", type=int, default=16)
    p.add_argument("--initial", default="firm")
    p.add_argument("--tag", default="", help="suffix for paired initializations")
    p.add_argument("--seed-scale", choices=SCALES)
    p.add_argument("--seed-parts", choices=("all", "arms"), default="all")
    args = p.parse_args()
    if args.iterations < 1:
        p.error("iterations must be positive")
    if args.seed_parts == "arms" and (not args.seed_scale or args.seed_scale in args.scales or not args.tag):
        p.error("arm-only seeding needs a different source scale and a distinct tag")
    if not args.initial.replace("-", "").isalnum() or (args.tag and not args.tag.replace("-", "").isalnum()):
        p.error("use an alphanumeric method name or tag with optional hyphens")
    args.version = versions(robot())
    if args.version["git_dirty"]:
        p.error("use a clean commit")
    execute(improve, [(r, s, mode, args) for r in records(args) for s in args.scales
                      for mode in args.methods], args.workers)


if __name__ == "__main__":
    main()
