"""Use native IK and the original pre-SQP path as one candidate bank for both ablations."""
import time
from dataclasses import dataclass

import numpy as np

from .. import kin, ocp
from ..retarget import Solver, warm
from ..retarget.config import HARD_TOL
from .search import Costs, Route, cheapest, huber, motion_terms
from .trajectory import canonical, intervals

PASSES = ("forward", "reverse", "locked")


@dataclass
class Bank:
    names: list[str]
    q: np.ndarray             # (T, K, nq)
    original: np.ndarray      # native, before hemisphere normalization
    native_pick: np.ndarray   # native pass IDs prior to blending
    native_info: dict
    times: dict


def distinct(paths: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    kept = {}
    for name, q in paths.items():
        p = canonical(q)
        if p[0, 3] < 0:
            p[:, 3:7] *= -1
        if not any(np.allclose(p, x, atol=1e-9, rtol=0.) for x in kept.values()):
            kept[name] = p
    return list(kept), np.stack(list(kept.values()), axis=1)


def generate(sv: Solver) -> Bank:
    start, cache = time.perf_counter(), ocp.DenseCache()
    passes = warm.generate_passes(sv, cache)
    after_ik = time.perf_counter()
    q, info, pick = warm.native_start(sv, passes, cache, start)
    original = sv.restore_ground(q)
    after_native = time.perf_counter()
    names, poses = distinct({"native": original, **{PASSES[k]: p[0] for k, p in passes.items()}})
    times = dict(ik=after_ik - start, native=after_native - after_ik, dedup=time.perf_counter() - after_native)
    return Bank(names, poses, original, pick, info, times)


def _chain_cost(sv, poses, slots, dt):
    """Additional cost for a compensating joint swing with quiet human segments and a quiet robot endpoint."""
    n, k = poses.shape[:2]
    extra = np.zeros((n - 1, k, k))
    bodies = np.char.lower(sv.body_names)
    for prefix in ("left_", "right_"):
        for joints, tip, middle in ((("shoulder", "elbow"), "wrist_yaw", "elbow"),
                                    (("hip", "knee"), "ankle_roll", "knee")):
            ids = [j for j in range(sv.model.njnt) if
                   sv.model.joint(j).name.lower().startswith(tuple(prefix + w for w in joints))]
            end = np.char.startswith(bodies, prefix + tip)
            segment = end | np.char.startswith(bodies, prefix + middle)
            if not ids or not end.any():
                continue
            limb = poses[:, :, sv.model.jnt_qposadr[ids]]
            speed = np.abs(limb[1:, None] - limb[:-1, :, None]) / dt[:, None, None, None]
            source = np.linalg.norm(np.diff(sv.targets[:, segment], axis=0), axis=-1).max(-1) / dt
            wrist = slots[:, :, end].mean(2)
            task = np.linalg.norm(wrist[1:, None] - wrist[:-1, :, None], axis=-1) / dt[:, None, None]
            # Two fast axes with little corresponding motion, not a penalty for a label change or a fast punch.
            weight = np.clip(1 - source[:, None, None] / .85, 0, 1) * np.clip(1 - task / .65, 0, 1)
            if len(ids) > 1:
                extra += 4 * weight * huber(np.maximum(np.partition(speed, -2)[..., -2] / 4. - 1., 0.))
    return extra


def score(sv: Solver, poses: np.ndarray, stamps: np.ndarray) -> Costs:
    """Tracking, normals, collision, ground, ranges, tendons and contact from V0, plus motion and task increments."""
    n, k = poses.shape[:2]
    dt = intervals(stamps, n)
    if n != sv.T or poses.shape[2] != sv.model.nq:
        raise ValueError("candidate grid and problem disagree")
    node = np.empty((n, k))
    slots = np.empty((n, k, *sv.targets.shape[1:]))
    for t in range(n):
        fp = warm.FrameProblem(sv, t, True)
        for j in range(k):
            value, _, worst, _, _, fr = fp.merit(poses[t, j])
            node[t, j] = value if worst <= HARD_TOL else np.inf
            slots[t, j] = fr.p_s
    # The quadratic region coincides with V0's second difference at every uniform rate.
    acc_scale = sv.fps ** 2 / np.sqrt(sv.lam)
    edge, triple = motion_terms(poses, stamps, sv.vmax_frame * sv.fps, acc_scale, tol=HARD_TOL)
    if n > 1:
        edge += _chain_cost(sv, poses, slots, dt)
        for t in range(n - 1):
            for i, j in zip(*np.nonzero(np.isfinite(edge[t]))):
                prev, cur = slots[t, i], slots[t + 1, j]
                err = ((cur - prev) - (sv.targets[t + 1] - sv.targets[t]))[sv.wmask]
                edge[t, i, j] += .25 * huber(err / (.5 * dt[t])).sum(-1).mean()
                if len(sv.con_w[t]):
                    edge[t, i, j] += sv.contact_huber(t + 1, cur, prev)[1].sum()
    return Costs(node, edge, triple)


def bridge(sv: Solver, poses: np.ndarray, costs: Costs, stop: int) -> tuple[np.ndarray | None, list[dict]]:
    """Connect reachable endpoints by interpolation and two-sided constrained IK. Never increase a velocity cap."""
    n, k = poses.shape[:2]
    attempts = []
    for seconds in (.25, .5, 1.):
        width = max(1, round(seconds * sv.fps))
        left, right = max(0, stop - width), min(n - 1, stop + width)
        if right - left < 2:
            continue
        starts = np.flatnonzero(np.isfinite(costs.node[left]))
        ends = np.flatnonzero(np.isfinite(costs.node[right]))
        for i in starts:
            for j in ends:
                a, b = poses[left, i], poses[right, j]
                dq = kin.differentiate(sv.model, a[None], b[None])[0]
                if (np.abs(dq[sv.hinge_dof]) > (right - left) * sv.vmax_frame + HARD_TOL).any():
                    continue
                u = np.linspace(0., 1., right - left + 1)[:, None]
                q = np.concatenate([poses[:left, i], kin.integrate(sv.model, np.repeat(a[None], len(u), axis=0),
                                                                  u * dq), poses[right + 1:, j]])
                q = sv.restore_ground(q)
                cache = ocp.DenseCache()
                for t in range(left + 1, right):
                    sides = [(s, q[t - s], q[t - 2 * s] if 0 <= t - 2 * s < n else None) for s in (1, -1)]
                    fp = warm.FrameProblem(sv, t, True, *sides)
                    q[t] = fp.solve(q[t], warm.WARM_ITER, cache)[0]
                attempts.append(dict(left=left, right=right, before=int(i), after=int(j)))
                extended = np.concatenate([poses, q[:, None]], axis=1)
                if cheapest(score(sv, extended, np.arange(n) / sv.fps)).pick is not None:
                    return extended, attempts
    return None, attempts


def choose(sv: Solver, bank: Bank) -> tuple[dict[str, Route], dict]:
    """A broken path stays marked unresolved. Only V1b can use a locally bridged path."""
    t0 = time.perf_counter()
    stamps = np.arange(sv.T) / sv.fps
    costs = score(sv, bank.q, stamps)
    t1 = time.perf_counter()
    whole = cheapest(costs, whole=True)
    t2 = time.perf_counter()
    dp = cheapest(costs)
    attempts, initial_break = [], dp.first_break
    if dp.pick is None:
        bridged, attempts = bridge(sv, bank.q, costs, dp.first_break)
        if bridged is not None:
            bank.q = bridged
            bank.names.append("bridge")
            dp = cheapest(score(sv, bank.q, stamps))
    bank.times.update(score=t1 - t0, v1a=t2 - t1, v1b=time.perf_counter() - t2)
    return {"v1a": whole, "v1b": dp}, dict(first_break=initial_break, bridge_attempts=attempts,
                                           invalid_nodes=int(np.isinf(costs.node).sum()),
                                           invalid_edges=int(np.isinf(costs.edge).sum()))
