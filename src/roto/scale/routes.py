"""G1 pose banks for a paired comparison of candidate coverage and whole-path versus second-order selection."""
from dataclasses import asdict
from time import perf_counter

import numpy as np

from .. import kin
from ..quality.evidence import unit
from ..quality.files import dump, export, load
from ..quality.search import Costs, cheapest, huber, motion_terms
from ..quality.source import file_hash
from ..quality.trajectory import canonical
from ..quality.verify import CHAINS, validate_g1
from ..retarget import warm
from ..retarget.clip import versions, write_npz
from ..retarget.config import HARD_TOL
from .guard import LIMBS
from .local import source_chain
from .motion import COSTS, MotionSolver
from .seed import feasible, load_path
from .soft import SoftSolver
from .study import PRESETS, execute, input_motion, parser, records, robot
from .targets import BODIES, LENGTHS, REACH, construct

SOURCES = ("team/initial", "native/initial", "r3/initial", "team/hierarchy-start")
# A hypothesis changes the elbow circle angle and *initializes* shoulder axes. Never join limbs from two poses.
FAN = ((0, -1.3), (0, 1.3), (1, -1.3), (1, 1.3))
BANKS = {"basic": 3, "guide": 4, "full": len(SOURCES) + len(FAN)}
SELECT = ("whole", "dp")
MODES = tuple(f"{bank}-{search}" for bank in BANKS for search in SELECT)


def circle(shoulder, wrist, elbow, angle):
    """Swivel a nominal elbow around the shoulder-wrist line. Singular axes receive no fabricated side label.

    This is an initialization target only. The shoulder and wrist are mobile on the real articulated model.
    """
    ray = wrist - shoulder
    r = np.linalg.norm(ray, axis=-1, keepdims=True)
    axis = unit(ray)
    upper, lower = LENGTHS
    reach = np.clip(r, *REACH)
    centre = (upper**2 - lower**2 + reach**2) / (2 * reach)
    arm = elbow - shoulder
    lever = arm - np.sum(arm * axis, axis=-1, keepdims=True) * axis
    radius = np.sqrt(np.maximum(0., upper**2 - centre**2))
    azimuth = np.cos(angle) * unit(lever) + np.sin(angle) * np.cross(axis, unit(lever))
    goal = shoulder + centre * axis + radius * azimuth
    observable = (np.linalg.norm(lever, axis=-1, keepdims=True) >= .018) & (r > .035)
    return np.where(observable, goal, elbow)


def fan_path(solver, plan, nodes, start, side, swivel, orientation):
    """Seven-DOF damped IK on a complete pose, with the trunk and other three chains fixed at this proposal."""
    q = start.copy()
    m, d = solver.model, solver.data
    ids = [m.body(BODIES[k+side]).id for k in (8, 10, 12)]
    e_id, w_id = ids[1:]
    goal = plan.xyz[nodes, 20 + side]
    shoulder = np.empty_like(goal)
    for j, pose in enumerate(q):
        kin.forward(m, d, pose)
        shoulder[j] = d.xpos[ids[0]]
    bend = circle(shoulder, goal, plan.xyz[nodes, 18+side], swivel)
    j0 = 15 + 7*side
    lo, hi = solver.hinge_lo[j0:j0+7], solver.hinge_hi[j0:j0+7]
    dof = slice(6+j0, 13+j0)
    for j, pose in enumerate(q):
        limb = pose[7+j0:14+j0]
        # A large correlated pitch-yaw perturbation also explores shoulder redundancy at a nearly straight elbow.
        limb[0] += swivel * (1. if side == 0 else -1.)
        limb[2] += swivel
        np.clip(limb, lo, hi, out=limb)
        seed = limb.copy()
        rot = orientation[j, 12+side].T.ravel()
        for _ in range(9):
            kin.forward(m, d, pose)
            bj = kin.body_jacobians(m, d)
            axes = bj.xmat[w_id].T
            Jr = kin.normal_jacobians(bj, np.full(3, w_id), axes).reshape(-1, solver.nv)
            J = np.vstack([bj.jacp[w_id], .20 * bj.jacp[e_id], .021 * Jr])[:, dof]
            err = np.concatenate([goal[j] - d.xpos[w_id], .20 * (bend[j] - d.xpos[e_id]),
                                  .021 * (rot - axes.ravel())])
            step = np.linalg.solve(J.T @ J + np.eye(7) * .00037, J.T @ err + .00003 * (seed - limb))
            limb[:] = np.clip(limb + np.clip(step, -.42, .42), lo, hi)
            if np.max(np.abs(step)) < .001:
                break
    return solver.restore_ground(q)


def expand(model, path, nodes, time):
    """SLERP the root quaternion, use physical-time linear interpolation on the finite hinges."""
    if nodes[0] != 0 or nodes[-1] != len(time)-1 or len(path) != len(nodes) or np.any(np.diff(nodes) <= 0):
        raise ValueError("incomplete or unordered knot sequence")
    q = canonical(path)
    if len(nodes) == 1:
        return q
    index = np.minimum(len(nodes)-2, np.searchsorted(nodes, np.arange(len(time)), side="right")-1)
    t = time[nodes]
    alpha = (time - t[index]) / (t[index+1] - t[index])
    dq = kin.differentiate(model, q[:-1], q[1:])
    out = kin.integrate(model, q[index], dq[index] * alpha[:, None])
    out[nodes] = q
    return canonical(out)


def energies(sv, human, plan, nodes, q):
    n, k = q.shape[:2]
    times = human.time[nodes]
    costs = np.empty((n, k))
    pose = np.empty((n, k, 4, 3))
    for i, t in enumerate(nodes):
        problem = warm.FrameProblem(sv, t, True)
        for j in range(k):
            value, _, worst, *_ = problem.merit(q[i, j])
            costs[i, j] = value if worst <= HARD_TOL else np.inf
            pose[i, j] = sv.data.xpos[sv.end_bodies]
    # The same robust acceleration scale as the trajectory SQP in physical time.
    edge, triple = motion_terms(q, times, sv.vmax_frame * sv.fps, sv.fps**2 / np.sqrt(sv.lam), tol=HARD_TOL)
    dt = np.diff(times)
    if not len(dt):
        return Costs(costs, edge, triple)
    delta = pose[1:, None] - pose[:-1, :, None]
    target = np.diff(plan.ends[nodes], axis=0)
    mismatch = (delta - target[:, None, None]) / dt[:, None, None, None, None]
    edge += .5 * huber(mismatch / .5).sum(axis=(-1, -2))
    joint = np.abs(q[1:, None, :, 7:] - q[:-1, :, None, 7:]) / dt[:, None, None, None]
    for part in LIMBS:
        # A moving parent, a genuine limb reversal and a stationary endpoint are distinct.
        arc = np.diff(source_chain(human, part).arc()[nodes], axis=0)
        activity = np.maximum(arc[:, :3].max(1) / .20, arc[:, 3:].max(1)) / dt
        observed = joint[..., list(CHAINS[part][0])]
        second = np.partition(observed, -2)[..., -2]
        excess = np.maximum(0., second - 1.5*activity[:, None, None] - 4.)
        edge += 4. * huber(excess / 3.)
    return Costs(costs, edge, triple)


def choose(costs, count, whole):
    if not 0 < count <= costs.node.shape[1]:
        raise ValueError("no such candidate subset")
    subset = Costs(costs.node[:, :count], costs.edge[:, :count, :count], costs.triple[:, :count, :count, :count])
    return cheapest(subset, whole=whole)


def rescore(sv, nodes, q, costs):
    """Only change positive clearance in node ranking. Leave the solver, all edges and all poses unchanged."""
    narrow = np.minimum(sv.margin, .002)
    parts = np.empty((*q.shape[:2], 3))
    for i, t in enumerate(nodes):
        for j, pose in enumerate(q[i]):
            d = sv.frame(t, pose, False, sv.cfg.coll_margin).dist
            parts[i, j] = [sv.cfg.w_coll * np.maximum(0., m - d).sum() for m in (sv.margin, narrow, 0.)]
    new = Costs(costs.node + (parts[..., 1] - parts[..., 0]), costs.edge, costs.triple)
    return new, parts


def breakdown(costs, route, penalties):
    i, k = np.arange(len(costs.node)), route.pick
    a = costs.node[i, k].sum()
    b = costs.edge[i[:-1], k[:-1], k[1:]].sum()
    c = costs.triple[i[:-2], k[:-2], k[1:-1], k[2:]].sum()
    if not np.isclose(a+b+c, costs.value(k)):
        raise ArithmeticError("decomposition mismatch")
    return dict(node=a, edge=b, acceleration=c, clearance=penalties[i, k].sum(0), total=a+b+c)


def candidates(root, plans, sv, human):
    validate_g1(sv.model)
    if human.source.fps != 120.:
        raise ValueError("the 5-frame knot protocol requires 120 Hz motion")
    nodes = np.unique(np.r_[np.arange(0, sv.T, 5), sv.T-1])
    team = plans["team"]
    paths, digests, times = [], {}, {}
    tic = perf_counter()
    for name in SOURCES:
        q, digest, secs = load_path(root, name)
        origin = plans[name.split("/")[0]].xyz[:, 0]
        if len(q) != sv.T:
            raise ValueError("mismatched candidate length")
        q[:, :3] += team.xyz[:, 0] - origin
        paths.append(sv.restore_ground(feasible(sv, q)[nodes]))
        digests[name], times[name] = digest, secs
    read_s = perf_counter() - tic
    start = perf_counter()
    orientation = team.filtered_rotations(.05)[nodes]
    for side, swivel in FAN:
        paths.append(fan_path(sv, team, nodes, paths[3], side, swivel, orientation))
    q = np.stack(paths, axis=1)
    fan_s = perf_counter() - start
    tic = perf_counter()
    costs = energies(sv, human, team, nodes, q)
    meta = dict(seed_hashes=digests, seed_s=times, read_s=read_s, fan_s=fan_s, score_s=perf_counter()-tic,
                names=[*SOURCES, *(f"{i}/{a}" for i, a in FAN)])
    return nodes, q, costs, meta


def origin(record, args):
    root = args.out / record["id"]
    meta = load(root / "input.json")
    if meta["input_record"] != record:
        raise ValueError("recording mismatch")
    return root, dict(input_record=record, version=args.version, source_hash=meta["human_sha256"],
                      weights=asdict(PRESETS["firm"]), scale="team")


def verify_sources(root, meta):
    """Check even unselected starts. A bank is paired by its actual input files, not just its recording."""
    expected = [*SOURCES, *(f"{i}/{a}" for i, a in FAN)]
    if meta["names"] != expected or set(meta["seed_hashes"]) != set(SOURCES):
        raise ValueError("candidate bank composition changed")
    for name in SOURCES:
        _, digest, _ = load_path(root, name)
        if digest != meta["seed_hashes"][name]:
            raise ValueError(f"candidate bank source changed: {name}")


def make(record, args):
    root, key = origin(record, args)
    folder = root / "team"
    archive, meta = folder / "bank.npz", folder / "bank.json"
    if meta.exists():
        info = load(meta)
        if any(info.get(k) != v for k, v in key.items()) or file_hash(archive) != info["sha256"]:
            raise FileExistsError("different bank")
        verify_sources(root, info)
        return dict(clip=record["id"], reused=True)
    m, r = input_motion(root), robot()
    plans = construct(m, r)
    sv = SoftSolver(r, plans["team"], PRESETS["firm"])
    nodes, q, costs, data = candidates(root, plans, sv, m)
    write_npz(archive, nodes=nodes, q=q, node=costs.node, edge=costs.edge, triple=costs.triple)
    dump(meta, dict(**key, **data, sha256=file_hash(archive)))
    return dict(clip=record["id"], nodes=len(nodes), fan_s=round(data["fan_s"], 2),
                bad_nodes=int(np.isinf(costs.node).sum()), valid_edges=int(np.isfinite(costs.edge).sum()))


def solve(record, mode, args):
    root, key = origin(record, args)
    folder = root / "team"
    archive, meta = folder / "bank.npz", load(folder / "bank.json")
    if (meta["sha256"] != file_hash(archive) or meta["source_hash"] != key["source_hash"]
            or meta["input_record"] != record or meta["weights"] != key["weights"]):
        raise ValueError("candidate bank mismatch")
    verify_sources(root, meta)
    label = ("rescore-" if args.narrow else "bank-") + mode
    profile = getattr(args, "profile", None)
    if profile:
        label += "-" + profile
        key.update(profile=profile, config=asdict(COSTS[profile]))
    file, dest = folder / (label + ".npz"), folder / (label + ".json")
    bank, search = mode.split("-")
    count = BANKS[bank]
    key.update(bank_sha256=meta["sha256"], method=label, max_iter=16 if profile else 30,
               candidates=meta["names"][:count])
    if dest.exists():
        old = load(dest)
        if (any(old.get(k) != v for k, v in key.items()) or file_hash(file) != old["output_sha256"]
                or file_hash(folder/(label+"-stages.npz")) != old["trace_sha256"]):
            raise FileExistsError("different route")
        return dict(clip=record["id"], method=label, reused=True)
    m, r = input_motion(root), robot()
    plan = construct(m, r)["team"]
    sv = SoftSolver(r, plan, PRESETS["firm"], max_iter=30)
    with np.load(archive, allow_pickle=False) as z:
        nodes, q = z["nodes"], z["q"]
        costs = Costs(z["node"], z["edge"], z["triple"])
    tic = perf_counter()
    details = {}
    if args.narrow:
        old = choose(costs, count, search == "whole")
        reduced, margins = rescore(sv, nodes, q, costs)
        route = choose(reduced, count, search == "whole")
        details = dict(original=breakdown(costs, old, margins), fixed=breakdown(reduced, old, margins),
                       reranked=breakdown(reduced, route, margins), original_at_new=breakdown(costs, route, margins),
                       changed=int(np.count_nonzero(route.pick != old.pick)))
    else:
        route = choose(costs, count, search == "whole")
    if route.pick is None:
        # The rate-feasible native path is part of all banks. Never relax a hard edge limit.
        raise RuntimeError(f"disconnected pose bank at node {route.first_break}")
    path = q[np.arange(len(nodes)), route.pick]
    interp = expand(sv.model, path, nodes, m.time)
    q0 = feasible(sv, interp)
    selection_s = perf_counter() - tic
    tic = perf_counter()
    # Do not change the bank, edge costs or feasibility projection when testing a later refinement.
    # In particular, start from q0 directly without an intermediate 30-step fit.
    refine = MotionSolver(r, plan, COSTS[profile], human=m, seed=q0, max_iter=16) if profile else sv
    result, solver = refine.refine(q0)
    solve_s = perf_counter() - tic
    trace = folder / (label + "-stages.npz")
    write_npz(trace, nodes=nodes, chosen=route.pick, initial=q0, refined=result)
    export(file, result, m, r, key)
    # Charge full shared bank assembly and scoring to each arm. Record the unused part separately.
    shared = meta["read_s"] + meta["score_s"] + meta["fan_s"] + sum(meta["seed_s"].values())
    unused = (meta["fan_s"] if bank != "full" else 0.) + sum(meta["seed_s"][s] for s in SOURCES[count:])
    switches = int(np.count_nonzero(np.diff(route.pick)))
    dump(dest, dict(**key, output_sha256=file_hash(file), trace_sha256=file_hash(trace), solver=solver,
                    solve_s=solve_s, warm_s=shared+selection_s, selection_s=selection_s, unused_s=unused,
                    objective=route.cost, switches=switches, occupancy=np.bincount(route.pick, minlength=count),
                    rescoring=details,
                    max_projection_rad=np.max(np.abs(q0[:, 7:] - interp[:, 7:]))))
    return dict(clip=record["id"], method=label, switches=switches, cost=round(route.cost, 2),
                seconds=round(solve_s, 2), iters=solver["iterations"])


def main():
    p = parser()
    p.add_argument("--stages", nargs="+", choices=("make", *MODES), default=["make", *MODES])
    p.add_argument("--narrow", action="store_true", help="cap only the bank scoring margin at 2 mm")
    p.add_argument("--profile", choices=COSTS, help="use a motion profile for the final 16-step refinement")
    args = p.parse_args()
    args.version = versions(robot())
    if args.version["git_dirty"] or len(set(args.stages)) != len(args.stages):
        p.error("use a clean commit and unique stages")
    batch = records(args)
    if "make" in args.stages:
        execute(make, [(r, args) for r in batch], args.workers)
    jobs = [(r, k, args) for r in batch for k in args.stages if k != "make"]
    if jobs:
        execute(solve, jobs, args.workers)


if __name__ == "__main__":
    main()
