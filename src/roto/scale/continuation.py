"""Give the original G1 trajectory the extra generation time spent on alternate initializations.

python -m roto.scale.continuation MANIFEST --out RUN --split dev --scales team \
    --initial coupled-lm --cost coupled --selection selected --tag continued
Only triggered recordings get an export. Verification and any later selection are independent steps.
"""
from dataclasses import asdict
from time import perf_counter

import numpy as np

from .. import kin
from ..quality.files import dump, export, load
from ..quality.replay import read_export
from ..quality.source import file_hash
from ..retarget.clip import versions, write_npz
from .motion import COSTS, MotionCost, MotionSolver
from .soft import Weights
from .study import execute, input_motion, parser, records, robot
from .targets import construct


def _seconds(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0.:
        raise ValueError("expected finite nonnegative generation times")
    return float(value)


def _budget(parent, selection):
    """Exclude selection, audit and replay times, including alternative candidates that were rejected."""
    prior = _seconds(parent["warm_s"]) + _seconds(parent["solve_s"])
    total = _seconds(selection["warm_s"])
    if total < prior:
        raise ValueError("reported generation time is shorter than the primary solve")
    return prior, total-prior


def _run(robot, mapping, motion, start, seed, cost, iterations, budget):
    # Include new solver setup in the same wall-clock budget as the competing retry. The solver
    # checks its deadline between iterations, and always evaluates the returned trajectory.
    begin = perf_counter()
    solver = MotionSolver(robot, mapping, cost, human=motion, seed=seed, max_iter=iterations)
    ready = perf_counter()
    q, log = solver.refine(start, deadline=begin+budget)
    end = perf_counter()
    elapsed = end-begin
    return q, dict(solver=log, solve_s=elapsed, setup_s=ready-begin, refine_s=end-ready,
                   overrun_s=max(0., elapsed-budget), unused_s=max(0., budget-elapsed),
                   stop_reason=log["reason"])


def trial(record, scale, args):
    clip = args.out/record["id"]
    folder = clip/scale
    spec = load(clip/"input.json")
    choice_file = folder/(args.selection+".json")
    choice = load(choice_file)
    primary = folder/(args.initial+".json")
    parent = load(primary)
    source = spec["human_sha256"]
    if (spec["input_record"] != record or any(meta["input_record"] != record or meta["source_hash"] != source
                                               or meta["scale"] != scale for meta in (parent, choice))
            or parent["method"] != args.initial or choice["method"] != args.selection
            or choice["primary"] != args.initial or not isinstance(choice["trigger"], bool)):
        raise ValueError("different source, scale or primary selection")
    original = primary.with_suffix(".npz")
    digest = file_hash(original)
    if digest != parent["output_sha256"] or digest != choice["inspected"][f"{scale}/{args.initial}"]:
        raise ValueError("the inspected primary differs from the original export")
    result = dict(clip=record["id"], scale=scale, method=args.tag, trigger=choice["trigger"])
    dest, path = folder/(args.tag+".json"), folder/(args.tag+".npz")
    trace = folder/(args.tag+"-stages.npz")
    if not choice["trigger"]:
        if any(p.exists() for p in (dest, path, trace)):
            raise FileExistsError("unexpected continuation on a non-triggered recording")
        return dict(**result, skipped=True)
    prior, budget = _budget(parent, choice)
    config = dict(parent["config"])
    old = MotionCost(tracking=Weights(**config.pop("tracking")), **config)
    if old != COSTS[args.cost]:
        raise ValueError("continuation requires the original motion objective")
    m, r = input_motion(clip), robot()
    start, _ = read_export(original, kin.load_model(r.model_path), m)
    # The branch prior is part of the objective. Keep its original center even as the SQP starts
    # at the quantized primary export. Never substitute the selected retry or the unrounded solution.
    seed = start
    stage_hash = None
    if old.branch:
        parent_trace = folder/(args.initial+"-stages.npz")
        stage_hash = file_hash(parent_trace)
        if stage_hash != parent["trace_sha256"]:
            raise ValueError("changed branch prior")
        with np.load(parent_trace, allow_pickle=False) as z:
            seed = z["initial"]
    key = dict(input_record=record, source_hash=source, version=args.version, scale=scale, method=args.tag,
               seed=args.initial, seed_sha256=digest, parent_sha256=file_hash(primary),
               selection=args.selection, selection_sha256=file_hash(choice_file), selection_warm_s=choice["warm_s"],
               prior_trace_sha256=stage_hash, cost=args.cost, config=asdict(old), max_iter=args.iterations,
               warm_s=prior, budget_s=budget)
    if dest.exists():
        cached = load(dest)
        if (any(cached.get(k) != v for k, v in key.items()) or file_hash(path) != cached["output_sha256"]
                or file_hash(trace) != cached["trace_sha256"]):
            raise FileExistsError("different continuation or damaged output")
        return dict(**result, reused=True, budget_s=budget, seconds=cached["solve_s"],
                    overrun_s=cached["overrun_s"], reason=cached["stop_reason"])
    if path.exists() or trace.exists():
        raise FileExistsError("untracked file already uses this continuation tag")
    plan = construct(m, r)[scale]
    q, detail = _run(r, plan, m, start, seed, old, args.iterations, budget)
    export(path, q, m, r, key)
    write_npz(trace, initial=start, refined=q)
    dump(dest, dict(**key, **detail, output_sha256=file_hash(path), trace_sha256=file_hash(trace)))
    return dict(**result, budget_s=budget, seconds=detail["solve_s"], overrun_s=detail["overrun_s"],
                iters=detail["solver"]["iterations"], reason=detail["stop_reason"])


def main(argv=None):
    p = parser()
    p.set_defaults(scales=["team"])
    p.add_argument("--initial", required=True, help="original motion method name")
    p.add_argument("--selection", required=True, help="selection receipt name within the same scale")
    p.add_argument("--cost", required=True, choices=COSTS)
    p.add_argument("--iterations", type=int, default=1000, help="safety cap, in addition to each recording's deadline")
    p.add_argument("--tag", required=True)
    args = p.parse_args(argv)
    args.selection = args.selection.removesuffix(".json")
    names = (args.initial, args.selection, args.tag)
    if (len(set(names)) != len(names) or not all(k.replace("-", "").isalnum() for k in names)
            or args.iterations < 1 or args.workers < 1 or len(set(args.scales)) != len(args.scales)):
        p.error("provide distinct simple names and scales, positive iterations and workers")
    args.version = versions(robot())
    if args.version["git_dirty"]:
        p.error("use a clean checkout")
    execute(trial, [(r, scale, args) for r in records(args) for scale in args.scales], args.workers)


if __name__ == "__main__":
    main()
