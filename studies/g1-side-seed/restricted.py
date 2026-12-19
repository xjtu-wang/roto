"""Factor the choice of movable joints out of the R3 restart on the eight original retried recordings.

python restricted.py RUN DEST --workers 4

Use the final primary body's exact double-precision trajectory. Pair an unrestricted
restart with an arm-only restart from the same hybrid trajectory. An arm-only
continuation from the primary path controls for additional iterations.
"""
import argparse
import importlib.util
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from roto import ocp
from roto.quality.files import dump, export, load
from roto.quality.source import file_hash
from roto.retarget.clip import versions, write_npz
from roto.retarget.config import HARD_TOL
from roto.scale import pipeline
from roto.scale.motion import COSTS, MotionSolver
from roto.scale.study import execute, input_motion, robot
from roto.scale.targets import construct

# Resolve this study's sibling even when another experiment.py was imported first.
# The worker itself must stay importable by name in a fresh multiprocessing interpreter.
_spec = importlib.util.spec_from_file_location("arm_seed", Path(__file__).with_name("experiment.py"))
exp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp)

MODES = ("free", "hold", "repeat")
TAGS = {f"glide-{mode}-{side}": (mode, side) for side in ("left", "right") for mode in MODES}


def restrict(stage, dofs, hinges):
    """Exact column restriction of the QP objective, box and linearized constraints.

    Remove constant rows from the step model. They have zero predicted change.
    All physical distances and penalties still contribute in full-trajectory
    evaluations and all exported poses undergo the same independent review.
    """
    def project(c):
        return None if c is None else np.ascontiguousarray(c[:, dofs])

    def hinges_of(v):
        return None if v is None else v[hinges]

    def rows(c, lower):
        if c is None:
            return None, None
        a = project(c)
        keep = (a != 0).any(axis=1)
        return a[keep], lower[keep]

    ground, lo = rows(stage.C_ground, stage.l_ground)
    ten, y = rows(stage.C_ten, stage.l_ten)
    cc = project(stage.C_coll)
    active = (cc != 0).any(axis=1)
    return replace(stage, H=stage.H[np.ix_(dofs, dofs)], g=stage.g[dofs],
                   lb=stage.lb[dofs], ub=stage.ub[dofs],
                   C_ground=ground, l_ground=lo, C_ten=ten, l_ten=y,
                   C_coll=cc[active], l_coll=stage.l_coll[active], w_coll=stage.w_coll[active],
                   con_C=project(stage.con_C), con_D=project(stage.con_D),
                   vel_lo=hinges_of(stage.vel_lo), vel_hi=hinges_of(stage.vel_hi))


def reduced(problem, dofs):
    loc = {int(j): i for i, j in enumerate(problem.hinge_dof)}
    if not len(dofs) or len(set(dofs)) != len(dofs) or any(j not in loc for j in dofs):
        raise ValueError("choose distinct hinge coordinates")
    hinges = np.asarray([loc[j] for j in dofs])
    stages = [restrict(s, dofs, hinges) for s in problem.stages]
    return ocp.OcpProblem(stages, np.ascontiguousarray(problem.c[:, dofs]),
                          np.ascontiguousarray(problem.lam[..., dofs]), np.arange(len(dofs)), problem.delta)


class ArmOnly(MotionSolver):
    """Seven free joint angles per frame. Root, trunk, legs and the other arm stay fixed."""

    def __init__(self, *args, side, **kwargs):
        super().__init__(*args, **kwargs)
        self.free = exp.columns(side) - 1  # tangent coordinates, accounting for the root quaternion

    def step_qp(self, stages, c, delta):
        lam = self.lam if self.temporal is None else self.temporal
        full = ocp.OcpProblem(stages, c, lam, self.hinge_dof, delta)
        step = ocp.solve_step(reduced(full, self.free), self.hp_cache)
        dq = np.zeros_like(c)
        dq[:, self.free] = step.dq
        return replace(step, dq=dq)

    def restore_ground(self, q):
        # A root lift would break the fixed-body condition. Reject new floor violations instead.
        return q.copy()

    def _trial(self, q, dq, alpha):
        trial = super()._trial(q, dq, alpha)
        if trial.terms is not None and trial.terms.ground_max > HARD_TOL:
            return trial._replace(merit=np.inf)
        return trial


def seed(src, mode, side, record):
    paths = []
    spent = 0.
    names = ("glide-lm", "glide-r3-arms")
    digests = {}
    for name, key in zip(names, ("refined", "initial")):
        folder = src/"team"
        meta = load(folder/(name+".json"))
        stage = folder/(name+"-stages.npz")
        if not (file_hash(stage) == meta["trace_sha256"] and meta["input_record"] == record
                and meta["config"] == asdict(COSTS["glide"]) and meta["max_iter"] == exp.ITERATIONS):
            raise ValueError("inconsistent frozen start")
        digests[name] = meta["trace_sha256"]
        with np.load(stage, allow_pickle=False) as z:
            paths.append(z[key].copy())
        if name == "glide-lm":
            spent = meta["warm_s"] + meta["solve_s"]
    if mode != "repeat":
        # The primary has already paid for the team hierarchy. Add just the R3 hierarchy.
        spent += exp.load_path(src, "r3/hierarchy")[2]
        start = exp.arm_seed(paths[0], paths[1], side)
    else:
        start = paths[0].copy()
    return start, digests, spent


def solve(record, tag, args):
    mode, side = TAGS[tag]
    clip = record["id"]
    src, root = args.run/clip, args.out/clip
    folder = root/"team"
    spec = load(root/"input.json")
    initial, digests, warm_s = seed(src, mode, side, record)
    columns = exp.columns(side)
    key = dict(version=args.version, input_record=record, scale="team", method=tag, seed=mode,
               source_hash=spec["human_sha256"], targets_sha256=spec["targets_sha256"],
               side=side, restricted=mode != "free", active_columns=columns.tolist() if mode != "free" else None,
               starts=digests, implementation=args.code, warm_s=warm_s,
               max_iter=exp.ITERATIONS, config=asdict(COSTS["glide"]))
    file, trace, dest = folder/(tag+".npz"), folder/(tag+"-stages.npz"), folder/(tag+".json")
    if dest.exists():
        old = load(dest)
        if (any(old.get(k) != v for k, v in key.items()) or old["output_sha256"] != file_hash(file)
                or old["trace_sha256"] != file_hash(trace)):
            raise FileExistsError("changed restricted solve")
        return dict(clip=clip, method=tag, reused=True)
    if file.exists() or trace.exists():
        raise FileExistsError("partial solve")
    m, r = input_motion(root), robot()
    plan = construct(m, r)["team"]
    with np.load(root/"targets.npz", allow_pickle=False) as z:
        for label, value in (("time", m.time), ("source_frame", m.source_frame),
                             ("team", plan.xyz), ("rotations", plan.rot)):
            np.testing.assert_allclose(z[label], value, atol=1.e-12, rtol=0.)
    t0 = perf_counter()
    solver, opts = (MotionSolver, {}) if mode == "free" else (ArmOnly, dict(side=side))
    sv = solver(r, plan, COSTS["glide"], human=m, seed=initial, max_iter=exp.ITERATIONS, **opts)
    refined, log = sv.refine(initial)
    elapsed = perf_counter()-t0
    rest = np.setdiff1d(np.arange(36), columns)
    change = float(np.max(np.abs(refined[:, rest]-initial[:, rest])))
    if mode != "free" and change > 1.e-12:
        raise ArithmeticError("passive coordinate changed")
    extra = {"confidence": sv.trust} if COSTS["glide"].branch else {}
    write_npz(trace, initial=initial, refined=refined, **extra)
    export(file, refined, m, r, key)
    dump(dest, dict(**key, output_sha256=file_hash(file), trace_sha256=file_hash(trace), solver=log,
                    solve_s=elapsed, extra_s=elapsed, max_other_change=change))
    return dict(clip=clip, method=tag, seconds=round(elapsed, 3), iters=log["iterations"], reason=log["reason"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args(argv)
    args.run, args.out = args.run.resolve(strict=True), args.out.resolve()
    if args.workers < 1 or args.out.is_relative_to(args.run) or args.run.is_relative_to(args.out):
        p.error("choose disjoint paths and a positive worker count")
    args.version = versions(robot())
    if args.version["git_dirty"] is not False or not args.version["git_commit"]:
        p.error("use a clean checkout")
    args.code = {p.name: file_hash(p) for p in (Path(__file__), Path(exp.__file__))}
    cfg, records, index = exp.cohort(args.run)
    receipt = args.out/"restricted.json"
    if args.out.exists() and any(args.out.iterdir()) and not receipt.is_file():
        p.error("choose a fresh destination")
    pipeline.write_once(receipt, dict(timing_sha256=file_hash(args.run/"timing.json"),
                                     version=args.version, implementation=args.code, tags=TAGS,
                                     ids=[r["id"] for r in records], steps=exp.ITERATIONS))
    for r in records:
        exp.prepare(args.run, args.out, cfg, r, index[r["id"]])
    pipeline.write_once(args.out/"manifest.json", records)
    jobs = [(r, name, args) for r in records for name in TAGS]
    if args.workers != 1:
        return execute(solve, jobs, args.workers)
    results = []
    for j, task in enumerate(jobs, 1):
        results.append(solve(*task))
        print(json.dumps(dict(done=j, total=len(jobs), **results[-1])), flush=True)
    return results


if __name__ == "__main__":
    main()
