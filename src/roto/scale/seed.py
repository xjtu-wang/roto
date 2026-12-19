"""Change only initialization or only the upper-body anchor against a fixed team-scale SQP control."""
from dataclasses import asdict
from time import perf_counter

import numpy as np

from ..quality.files import dump, export, load
from ..quality.source import file_hash
from ..retarget.clip import versions, write_npz
from .soft import SoftSolver
from .study import PRESETS, execute, input_motion, parser, records, robot
from .targets import construct, without_base_offset

SEEDS = {"same": "team/initial", "ik": "team/hierarchy-start", "lm": "team/hierarchy",
         "r3": "r3/initial", "r3fit": "r3/firm", "native": "native/initial", "offset": "team/initial",
         "close": "team/hierarchy", "normal": "team/hierarchy", "both": "team/hierarchy"}
SURFACE = {"close": (.002, 1.), "normal": (.010, .15), "both": (.002, .15)}


def feasible(solver, q):
    """Rate-limit both directions and average. Use a common interpolation factor within each coupled joint group.

    A convex blend of two hinge poses inside a fixed-tendon polytope remains inside it. This preprocessing never
    wraps a hinge, moves the root or consults endpoint performance. Geometry is rechecked after the SQP.
    """
    result = np.array(q, dtype=float, copy=True)
    h = result[:, 7:]
    if np.any(solver.limit_violation(h) > 1e-8) or np.any(solver.tendon_violation(h) > 1e-8):
        for i in range(len(q)):
            h[i] = solver.clip_hinges(h[i])
    if np.any(solver.velocity_violation(np.diff(h, axis=0)) > 1e-8):
        limit = solver.vmax_frame * (1 - 1e-6)
        coupled = np.any(solver.ten_Ah != 0, axis=0)
        def project(x):
            y = x.copy()
            for i in range(1, len(y)):
                delta = x[i] - y[i-1]
                fraction = np.minimum(1., limit / np.maximum(np.abs(delta), 1e-14))
                fraction[coupled] = fraction[coupled].min(initial=1.)
                y[i] = y[i-1] + delta * fraction
            return y
        h[:] = .5 * (project(h) + project(h[::-1])[::-1])
    result[:, 3:7] /= np.linalg.norm(result[:, 3:7], axis=1, keepdims=True)
    return result


def load_path(root, arm):
    scale, name = arm.split("/")
    folder = root / scale
    meta = load(folder / ("warm.json" if name == "initial" else
                          "hierarchy.json" if name == "hierarchy-start" else name + ".json"))
    raw = folder / (name + ".npz")
    expected = meta.get("initial_sha256") if name in ("initial", "hierarchy-start") else meta["output_sha256"]
    digest = file_hash(raw)
    if expected and digest != expected:
        raise ValueError("changed seed trajectory")
    if meta["source_hash"] != load(root / "input.json")["human_sha256"]:
        raise ValueError("seed belongs to another recording")
    seconds = meta.get("warm_s")
    if seconds is None:
        seconds = load(folder / "warm.json")["elapsed_s"]
    if name not in ("initial", "hierarchy-start"):
        seconds += meta["solve_s"]
    with np.load(raw, allow_pickle=False) as z:
        return z["qpos"].astype(float), digest, seconds


def seed_trial(record, mode, args):
    root = args.out / record["id"]
    folder = root / "team"
    label = "seed-" + mode
    meta = load(root / "input.json")
    if record != meta["input_record"]:
        raise ValueError("inconsistent recording")
    original, digest, warm_s = load_path(root, SEEDS[mode])
    file, dest = folder / (label + ".npz"), folder / (label + ".json")
    key = dict(input_record=record, version=args.version, source_hash=meta["human_sha256"], seed=SEEDS[mode],
               seed_sha256=digest, method=label, scale="team", max_iter=30, weights=asdict(PRESETS["firm"]))
    if mode in SURFACE:
        key.update(clearance=SURFACE[mode][0], shoulder=SURFACE[mode][1])
    if dest.exists():
        old = load(dest)
        if any(old.get(k) != v for k, v in key.items()) or old["output_sha256"] != file_hash(file):
            raise FileExistsError("different seed job")
        return dict(clip=record["id"], method=label, reused=True)
    m, r = input_motion(root), robot()
    team = construct(m, r)["team"]
    plan = without_base_offset(m, r, team) if mode == "offset" else team
    tic = perf_counter()
    sv = SoftSolver(r, plan, PRESETS["firm"], human=m, max_iter=30)
    if mode in SURFACE:
        sv.surface_balance(*SURFACE[mode])
    q0 = feasible(sv, original)
    q, info = sv.refine(q0)
    solve_s = perf_counter() - tic
    trace = folder / (label + "-stages.npz")
    write_npz(trace, initial=q0, refined=q, own=plan.ends)
    export(file, q, m, r, key)
    dump(dest, dict(**key, solver=info, warm_s=warm_s, solve_s=solve_s, output_sha256=file_hash(file),
                    max_projection_rad=np.max(np.abs(q0[:, 7:] - original[:, 7:])), trace_sha256=file_hash(trace)))
    return dict(clip=record["id"], method=label, seconds=round(solve_s, 2), iters=info["iterations"])


def main():
    p = parser()
    p.add_argument("--seeds", nargs="+", choices=SEEDS, required=True)
    args = p.parse_args()
    args.version = versions(robot())
    if args.version["git_dirty"]:
        p.error("use a clean commit")
    execute(seed_trial, [(r, k, args) for r in records(args) for k in args.seeds], args.workers)


if __name__ == "__main__":
    main()
