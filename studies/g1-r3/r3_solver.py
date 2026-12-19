"""G1 R3 profiles. A different start never changes the position target, clock, or final refinement cost."""
import hashlib
import sys
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from roto.quality.files import dump, export, load
from roto.quality.replay import read_export
from roto.quality.source import file_hash
from roto.retarget.clip import write_npz
from roto.scale import audit, pipeline, reference, review, study
from roto.scale.improve import arm_start
from roto.scale.motion import COSTS
from roto.scale.seed import feasible, load_path
from roto.scale.soft import SoftSolver, Weights
from roto.scale.targets import construct

HERE = Path(__file__).resolve().parent
WRIST = HERE.parent/"g1-wrist-path"/"wrist.py"
sys.path.insert(0, str(WRIST.parent))
try:
    from wrist import WristSolver
finally:
    sys.path.pop(0)
if Path(sys.modules["wrist"].__file__).resolve() != WRIST:
    raise ImportError("different wrist solver loaded")

PROFILES = {"B40": ("wrist-track40", "glide"), "Q40": ("quadratic-track40", "glide-no-soft")}
ITERATIONS = 16
WEIGHT = .35
SIGMA = .040


def implementation():
    return {p.name: file_hash(p) for p in (Path(__file__), WRIST)}


def starts(record, args, kind):
    """Only provision the extra initializer that the retry needs."""
    if kind in ("firm", "sequential"):
        opts = Namespace(**vars(args), protocol=args.control_protocol, iterations=30, fps=120)
        study.task(record, "r3", "warm", opts)
        if kind == "firm":
            study.task(record, "r3", "firm", opts)
    if kind == "arms":
        reference.run(record, args, "team")


def origin(ctx, profile, kind):
    name = PROFILES[profile][0]
    if kind == "more":
        parent = ctx.root/"r3"/(name+".npz")
        q, _ = read_export(parent, ctx.model, ctx.motion)
        meta = load(parent.with_suffix(".json"))
        if file_hash(parent) != meta["output_sha256"]:
            raise ValueError("continued a different export")
        return q, {name: file_hash(parent)}, meta["warm_s"] + meta["solve_s"]
    child = {"main": "r3/hierarchy", "arms": "r3/hierarchy", "sequential": "r3/initial", "firm": "r3/firm"}[kind]
    q, digest, elapsed = load_path(ctx.root, child)
    parents = {child: digest}
    if kind == "arms":
        alt, key, work = load_path(ctx.root, "team/hierarchy")
        q = arm_start(q, alt)
        parents["team/hierarchy"] = key
        elapsed += work
    return q, parents, elapsed


def mapping(ctx):
    result = construct(ctx.motion, study.robot())["r3"]
    for archived, rebuilt in (("r3", result.xyz), ("rotations", result.rot)):
        np.testing.assert_allclose(ctx.goals[archived], rebuilt, atol=1.e-12, rtol=0.)
    return result


def identify(ctx, profile):
    """Bind development runs made with the earlier CLI to these exact controls."""
    method, control = PROFILES[profile]
    folder = ctx.root/"r3"
    meta = load(folder/(method+".json"))
    q, sha, _ = load_path(ctx.root, "r3/hierarchy")
    key = dict(input_record=ctx.spec["input_record"], scale="r3", method=method, initial_sha256=sha,
               max_iter=ITERATIONS, targets_sha256=ctx.spec["targets_sha256"], source_hash=ctx.spec["human_sha256"],
               config=asdict(COSTS[control]), wrist_rate=WEIGHT, reference_sigma_s=SIGMA, track=True)
    if (any(meta.get(k) != v for k, v in key.items())
            or meta["trace_sha256"] != file_hash(folder/(method+"-stages.npz"))
            or meta["output_sha256"] != file_hash(folder/(method+".npz"))):
        raise ValueError("unpaired primary or changed solve")
    with np.load(folder/(method+"-stages.npz"), allow_pickle=False) as z:
        initial = z["initial"]
    expected = feasible(SoftSolver(study.robot(), mapping(ctx), Weights()), q)
    np.testing.assert_array_equal(expected, initial)
    return initial


def digest(q):
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def solve(ctx, args, profile, kind, *, plan=None, budget=None, used=None):
    """Save the projected start, parent signatures, G1 export and a verifiable receipt before replay."""
    if (kind == "more") != (budget is not None) or budget is not None and not (0. < budget < np.inf):
        raise ValueError("only the continued control uses a recorded time budget")
    parent, code = PROFILES[profile]
    name = parent if kind == "main" else profile.lower()+"-"+kind
    folder = ctx.root/"r3"
    file, trace, receipt = (folder/(name+s) for s in (".npz", "-stages.npz", ".json"))
    r = study.robot()
    if plan is None:
        plan = mapping(ctx)
    raw, parents, warm_s = origin(ctx, profile, kind)
    cost = COSTS[code]
    start = perf_counter()
    if kind == "more":
        initial = raw
        with np.load(folder/(parent+"-stages.npz"), allow_pickle=False) as z:
            prior = z["initial"]
    else:
        initial = prior = feasible(SoftSolver(r, plan, Weights()), raw)
    setup_s = perf_counter()-start
    fingerprint = digest(initial)
    if used is not None:
        if fingerprint in used:
            if any(f.exists() for f in (file, trace, receipt)):
                raise FileExistsError("unexpected result for a duplicate seed")
            return None, dict(skipped="duplicate", kind=kind, projected=fingerprint, same_as=used[fingerprint],
                              parents=parents, warm_s=warm_s, solve_s=0., setup_s=setup_s)
        used[fingerprint] = name
    iterations = 1000 if budget is not None else ITERATIONS
    key = dict(input_record=ctx.spec["input_record"], scale="r3", method=name, version=args.version,
               initial_sha256=next(iter(parents.values())), seed=kind, parents=parents, projected=fingerprint,
               implementation=implementation(), source_hash=ctx.spec["human_sha256"], config=asdict(cost),
               targets_sha256=ctx.spec["targets_sha256"], max_iter=iterations, wrist_rate=WEIGHT, track=True,
               reference_sigma_s=SIGMA, budget_s=budget, profile=profile, prior_sha256=digest(prior))
    if receipt.exists():
        cached = load(receipt)
        if (any(cached.get(k) != v for k, v in key.items()) or file_hash(file) != cached["output_sha256"]
                or file_hash(trace) != cached["trace_sha256"] or cached["warm_s"] != warm_s):
            raise FileExistsError(f"incompatible trial at {receipt}")
        with np.load(trace, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["initial"], initial)
        return name, cached
    if file.exists() or trace.exists():
        raise FileExistsError(f"incomplete trial at {receipt}")
    start = perf_counter()
    solver = WristSolver(r, plan, cost, human=ctx.motion, seed=prior, max_iter=iterations,
                         weight=WEIGHT, tracking=True, sigma_s=SIGMA)
    ready = perf_counter()
    deadline = start+budget-setup_s if budget is not None else None
    refined, info = solver.refine(initial, deadline=deadline)
    end = perf_counter()
    elapsed = setup_s+end-start
    write_npz(trace, initial=initial, refined=refined)
    export(file, refined, ctx.motion, r, key)
    result = dict(**key, solver=info, warm_s=warm_s, solve_s=elapsed, setup_s=setup_s+ready-start,
                  refine_s=end-ready, output_sha256=file_hash(file), trace_sha256=file_hash(trace),
                  overrun_s=max(0., elapsed-budget) if budget is not None else None,
                  unused_s=max(0., budget-elapsed) if budget is not None else None)
    dump(receipt, result)
    return name, result


def replay(record, args, pairs):
    if not pairs:
        return
    for scale, name in pairs:
        for label, policy in (("review", pipeline.REGULAR), ("dense", pipeline.DENSE)):
            review.review(record, scale, name, Namespace(**vars(args), label=label, cfg=policy))
    audit.run(record, Namespace(**vars(args), pairs=pairs, review="review", label="audit"))


def trigger(row):
    # Preserve the legacy verdict separately. Extra channels are review leads rather than physical labels.
    result = dict(row["flagged"])
    for key in ("handExtra", "returnRad", "twistSigned"):
        if row[key] is not None and row[key] > 1.5:
            result[key] = row[key]
    return result


def retries(ctx, args, profile, seeds, *, continuation=False):
    used = {digest(identify(ctx, profile)): PROFILES[profile][0]}
    plan = mapping(ctx)
    record = ctx.spec["input_record"]
    results, receipts, spent = [], {}, 0.
    for kind in seeds:
        starts(record, args, kind)
        name, meta = solve(ctx, args, profile, kind, plan=plan, used=used)
        receipts[kind] = meta
        # The existing R3 hierarchy is shared. Count each *additional* initializer once.
        if kind == "arms":
            spent += load_path(ctx.root, "team/hierarchy")[2]
        if kind == "firm":
            spent += load(ctx.root/"r3"/"firm.json")["solve_s"]
        if kind in ("firm", "sequential") and not ({"firm", "sequential"} - {kind}) & receipts.keys():
            spent += load(ctx.root/"r3"/"warm.json")["elapsed_s"]
        spent += meta["solve_s"] if name else meta["setup_s"]
        if name:
            results.append(("r3", name))
    if continuation and spent > 0:
        name, meta = solve(ctx, args, profile, "more", plan=plan, budget=spent)
        receipts["more"] = meta
        results.append(("r3", name))
    replay(record, args, results)
    return results, receipts, spent
