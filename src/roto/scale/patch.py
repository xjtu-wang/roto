"""Run local re-solves from an exported G1 path. Record every unsuccessful window and retain the original."""
from dataclasses import asdict
from time import perf_counter

import numpy as np

from ..quality.files import dump, export, load
from ..quality.source import file_hash
from ..quality.trajectory import canonical, velocities
from ..retarget.clip import versions, write_npz
from .local import REVIEW, inspect
from .motion import COSTS
from .repair import propose
from .seed import load_path
from .study import execute, input_motion, parser, records, robot
from .targets import construct


def trial(record, scale, args):
    clip = args.out / record["id"]
    folder = clip / scale
    source = load(clip/"input.json")
    if source["input_record"] != record:
        raise ValueError("unexpected manifest")
    parent = load(folder/(args.initial+".json"))
    q, digest, prior = load_path(clip, scale + "/" + args.initial)
    q = canonical(q)
    key = dict(input_record=record, source_hash=source["human_sha256"], version=args.version, scale=scale,
               method=args.tag, seed=args.initial, seed_sha256=digest, alternate=args.alternate,
               max_iter=args.iterations, cost=args.cost, config=asdict(COSTS[args.cost]),
               prefer_alternate=args.prefer_alternate, fixed_body=args.fixed_body,
               ik_only=args.ik_only, smoothing_s=args.arm_smoothing)
    dest, path = folder/(args.tag+".json"), folder/(args.tag+".npz")
    if dest.exists():
        cached = load(dest)
        if any(cached.get(k) != v for k, v in key.items()) or file_hash(path) != cached["output_sha256"]:
            raise FileExistsError("another patch already exists")
        return dict(clip=record["id"], reused=True)
    m, r = input_motion(clip), robot()
    plan = construct(m, r)[scale]
    before = perf_counter()
    events = inspect(m, r, q)
    suspects = [e for e in events if e["reason"] in REVIEW]
    seed, seed_cost = None, 0.
    details = []
    if suspects and args.alternate != "none":
        if args.alternate == "arms":
            from .alternate import alternate
            seed, details = alternate(r, plan, m, q, events, smoothing_s=args.arm_smoothing,
                                      include_original=not args.ik_only)
        else:
            seed, other, seed_cost = load_path(clip, scale+"/"+args.alternate)
            if args.alternate == parent.get("seed") and other == parent.get("initial_sha256"):
                seed_cost = 0.  # reusing the actual initialization
            details = [dict(sha256=other)]
    candidate, trials = propose(r, plan, m, q, seed, events, COSTS[args.cost], max_iter=args.iterations,
                                prefer_alternate=args.prefer_alternate, fixed_body=args.fixed_body)
    elapsed = perf_counter() - before
    changed = np.zeros(len(q), dtype=bool)
    for row in trials:
        if row["accepted"]:
            changed[row["first"]:row["last"]+1] = True
    if not np.array_equal(q[~changed], candidate[~changed]):
        raise ArithmeticError("repair changed a frozen frame")
    # Preserve every pose outside the proposed intervals bit for bit when quantizing the candidate.
    export(path, candidate, m, r, key)
    with np.load(folder/(args.initial+".npz"), allow_pickle=False) as z:
        original = z["qpos"]
    with np.load(path, allow_pickle=False) as z:
        output = dict(z)
    output["qpos"][~changed] = original[~changed]
    output["qvel"] = velocities(canonical(output["qpos"]), m.time)
    write_npz(path, **output)
    trace = folder / (args.tag+"-stages.npz")
    write_npz(trace, initial=q, refined=candidate, proposed=changed)
    dump(dest, dict(**key, warm_s=prior+seed_cost, solve_s=elapsed, alternate_s=seed_cost,
                    events=suspects, trials=trials, alternate_log=details, changed_frames=int(changed.sum()),
                    output_sha256=file_hash(path), trace_sha256=file_hash(trace)))
    return dict(clip=record["id"], suspects=len(suspects), windows=len(trials), method=args.tag,
                changed=int(changed.sum()), accepted=sum(bool(row["accepted"]) for row in trials),
                seconds=round(elapsed, 2))


def main():
    p = parser()
    p.add_argument("--initial", required=True)
    p.add_argument("--cost", required=True, choices=COSTS)
    p.add_argument("--alternate", default="none", help="another method on this scale, arms, or none")
    p.add_argument("--prefer-alternate", action="store_true",
                   help="give the single SQP budget to the alternate start if feasible")
    p.add_argument("--fixed-body", action="store_true", help="only move the flagged limbs")
    p.add_argument("--ik-only", action="store_true", help="keep only forward and reverse arm proposals in DP")
    p.add_argument("--arm-smoothing", default=0., type=float, help="second-difference regularization time in seconds")
    p.add_argument("--iterations", type=int, default=16)
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    names = [args.initial, args.alternate, args.tag]
    if (not all(k.replace("-", "").isalnum() for k in names) or len(set(names)) != 3 or args.iterations < 0):
        p.error("provide different, simple method names and nonnegative iterations")
    if not np.isfinite(args.arm_smoothing) or args.arm_smoothing < 0:
        p.error("use a finite, nonnegative smoothing time")
    if (args.ik_only or args.arm_smoothing) and args.alternate != "arms":
        p.error("arm routing and arm smoothing require --alternate arms")
    args.version = versions(robot())
    if args.version["git_dirty"]:
        p.error("use a clean checkout")
    execute(trial, [(r, scale, args) for r in records(args) for scale in args.scales], args.workers)


if __name__ == "__main__":
    main()
