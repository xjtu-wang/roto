"""Development ablation for nearly parallel shoulder pitch/yaw axes on R3 exports.

The weak direction of the two-axis angular Jacobian has one non-zero coefficient of either sign.
Estimate it at the unchanged primary trajectory and keep that direction fixed during the trial.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import mujoco
import numpy as np
from r3_metrics import Context, checked, flat
from r3_select import decide
from r3_solver import ITERATIONS, PROFILES, SIGMA, WEIGHT, WristSolver, digest, implementation, mapping, replay

from roto.quality.files import dump, export, load
from roto.quality.replay import read_export
from roto.quality.source import file_hash
from roto.retarget.clip import versions, write_npz
from roto.scale import local, study
from roto.scale.motion import COSTS, add_interval

SIDES = ("left", "right")
GAINS = {"zero": 0., "weak": .35, "strong": 1.4}


def windows(item):
    observations = item.details["local"]
    events = [e for e in observations["events"] if e["reason"] in local.REVIEW]+observations["long"]
    return [(SIDES.index(e["part"].split("_")[0]), e["start"], e["stop"]) for e in events if e["part"].endswith("_arm")]


def axes(model, poses):
    d = mujoco.MjData(model)
    joints = np.array([[model.joint(side+"_shoulder_"+kind+"_joint").id for kind in ("pitch", "yaw")]
                       for side in SIDES])
    mid = (poses[1:]+poses[:-1])*.5
    mid[:, 3:7] = (1., 0., 0., 0.)  # common orientation cancels
    dots = np.empty((len(mid), 2))
    for i, pose in enumerate(mid):
        d.qpos[:] = pose
        mujoco.mj_kinematics(model, d)
        dots[i] = np.sum(d.xaxis[joints[:, 0]]*d.xaxis[joints[:, 1]], axis=1)
    return dots, model.jnt_qposadr[joints], model.jnt_dofadr[joints]


def measure(model, q, events):
    c, poses, _ = axes(model, q)
    v = np.diff(q[:, poses], axis=0)
    norm = np.sum(v*v, axis=-1)
    offset = -2*c*v[..., 0]*v[..., 1]
    positive = np.maximum(offset, 0.)
    result = []
    for s, i, j in [*events, *((s, 0, len(q)-1) for s in range(2))]:
        view = (slice(i, j), s)
        total = norm[view].sum()
        result.append(dict(side=SIDES[s], start=i, stop=j, cosine=np.median(c[view]),
                           fraction=offset[view].sum()/total if total > 1e-12 else None,
                           travel=np.abs(v[view]).sum(axis=0), net=v[view].sum(axis=0),
                           cancellation=np.sqrt(positive[view]).sum(), work=120.*total))
    return result


class WeakAxis:
    def __init__(self, model, q, fps, sides, weight):
        if not np.isfinite(weight) or weight < 0. or not sides or not set(sides) <= {0, 1}:
            raise ValueError("expected active shoulders and non-negative weight")
        c, self.indices, dof = axes(model, q)
        self.precision = weight * c**4 * np.isin(np.arange(2), sides)
        self.row = np.stack([np.ones_like(c), -np.sign(c)], axis=-1) * (fps/np.sqrt(2.))
        self.J = np.einsum("tsi,sij->tsj", self.row, np.eye(model.nv)[dof])

    def apply(self, q, stages):
        v = np.sum(self.row*np.diff(q[:, self.indices], axis=0), axis=-1)
        if stages is not None:
            for i, J in enumerate(self.J):
                add_interval(stages[i], J, J, -v[i], self.precision[i])
        return .5*np.sum(self.precision*v**2)


class Solver(WristSolver):
    penalty = None

    def _pass(self, q, with_jac, delta, coll_cutoff):
        stages, c, terms = super()._pass(q, with_jac, delta, coll_cutoff)
        if self.penalty is not None:
            terms.smooth += self.penalty.apply(q, stages if with_jac else None)
        return stages, c, terms


def refine(ctx, args, profile, item, events, tag, gain):
    parent, code = PROFILES[profile]
    name = profile.lower()+"-"+tag
    folder = ctx.root/"r3"
    file, trace, receipt = (folder/(name+s) for s in (".npz", "-stages.npz", ".json"))
    parent_file = folder/(parent+".npz")
    if file_hash(parent_file) != item.row["exported"]:
        raise ValueError("unexpected primary")
    q, _ = read_export(parent_file, ctx.model, ctx.motion)
    key = dict(input_record=ctx.spec["input_record"], scale="r3", method=name, version=args.version,
               initial_sha256=item.row["exported"], projected=digest(q), seed=parent,
               source_hash=ctx.spec["human_sha256"],
               implementation={**implementation(), "shoulder_trial.py": file_hash(Path(__file__))},
               targets_sha256=ctx.spec["targets_sha256"], max_iter=ITERATIONS, wrist_rate=WEIGHT, track=True,
               reference_sigma_s=SIGMA, profile=profile, warm_s=item.row["seconds"], config=asdict(COSTS[code]),
               weak_axis=gain, sides=sorted(set(w[0] for w in events)))
    if receipt.exists():
        meta = load(receipt)
        if (any(meta.get(k) != v for k, v in key.items()) or file_hash(file) != meta["output_sha256"]
                or file_hash(trace) != meta["trace_sha256"]):
            raise ValueError("changed candidate")
        return name, meta
    if file.exists() or trace.exists():
        raise FileExistsError("incomplete trial")
    plan = mapping(ctx)
    start = perf_counter()
    solver = Solver(study.robot(), plan, COSTS[code], human=ctx.motion, seed=q, max_iter=ITERATIONS, weight=WEIGHT,
                    tracking=True, sigma_s=SIGMA)
    if gain:
        solver.penalty = WeakAxis(ctx.model, q, solver.fps, key["sides"], gain)
    refined, info = solver.refine(q)
    seconds = perf_counter()-start
    write_npz(trace, initial=q, refined=refined)
    export(file, refined, ctx.motion, study.robot(), key)
    product, _ = read_export(file, ctx.model, ctx.motion)
    meta = dict(**key, solver=info, solve_s=seconds, output_sha256=file_hash(file), trace_sha256=file_hash(trace),
                pre=measure(ctx.model, q, events), post=measure(ctx.model, product, events))
    dump(receipt, meta)
    return name, meta


def job(record, profile, gain, args):
    source = args.run/record["id"]
    base = checked(Context.read(source), "r3", PROFILES[profile][0])
    events = windows(base)
    if not events:
        return dict(clip=record["id"], profile=profile, skipped=True)
    args = argparse.Namespace(**vars(args), out=args.dest/profile/gain)
    dest = args.out/record["id"]
    (dest/"r3").mkdir(parents=True, exist_ok=True)
    for f in ("input.json", "human.npz", "targets.npz", "r3/"+PROFILES[profile][0]+".npz"):
        if not (dest/f).is_file():
            copyfile(source/f, dest/f)
        if file_hash(source/f) != file_hash(dest/f):
            raise ValueError("changed control")
    ctx = Context.read(dest)
    name, meta = refine(ctx, args, profile, base, events, gain, GAINS[gain])
    replay(record, args, [("r3", name)])
    trial = checked(ctx, "r3", name)
    best, comparison = decide(base, [trial], ctx.allowance)
    dump(dest/"comparison.json", dict(before=flat(base.row), after=flat(trial.row), decision=comparison,
                                      pre=meta["pre"], post=meta["post"], events=events))
    return dict(clip=record["id"], profile=profile, gain=gain, eligible=best is trial,
                reasons=comparison["scores"][1]["reasons"], remaining=trial.row["flagged"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.version = versions(study.robot())
    if args.version["git_dirty"] or not args.version["git_commit"]:
        raise RuntimeError("clean checkout required")
    pairs = []
    for f in sorted((args.run/"results").glob("*/?40.json")):
        src = load(f)
        if (any(s["reason"] in local.REVIEW and s["part"].endswith("_arm") for s in src["local"]["events"])
                or any(s["part"].endswith("_arm") for s in src["local"]["long"])):
            pairs.append((load(args.run/f.parent.name/"input.json")["input_record"], f.stem))
    if not pairs:
        raise ValueError("no paired shoulder observations")
    jobs = [(r, p, k, args) for r, p in pairs for k in GAINS]
    out = study.execute(job, jobs, args.workers)
    dump(args.dest/"index.json", out)


if __name__ == "__main__":
    main()
