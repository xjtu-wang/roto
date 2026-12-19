"""Bidirectional, bounded shoulder-to-wrist IK for branch-repair starts on a fixed G1 body trajectory."""
from time import perf_counter

import mujoco
import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .. import collision, kin
from ..quality.evidence import unit
from ..quality.files import clean
from ..quality.search import Costs, cheapest, motion_terms
from ..quality.verify import CHAINS, validate_g1
from .local import source_chain
from .repair import _regions
from .targets import BODIES


class _Arms:
    """Fit all flagged arms jointly. The original root, trunk and every unflagged chain are fixed."""
    def __init__(self, model, mapping, human, parts, s):
        self.m, self.d = model, mujoco.MjData(model)
        self.sides = np.array([int(x.startswith("right")) for x in parts])
        self.cols = np.concatenate([np.asarray(CHAINS[x][0])+7 for x in parts])
        self.dof = self.cols-1
        self.lo, self.hi = (x[self.dof] for x in kin.joint_limits(model))
        self.fps = human.source.fps
        self.vmax = kin.velocity_limits(model)[self.dof]
        # Include only pairs with a moving link in the IK objective. Full replay inspects all pairs.
        ids = model.dof_bodyid[self.dof]
        pairs = collision.tree_pairs(model)
        self.pairs = collision.CollisionPairs(model, pairs[np.isin(pairs, ids).any(1)])
        self.ids = np.array([[model.body(BODIES[k+i]).id for k in (8, 10, 12)] for i in self.sides])
        self.wrist = self.ids[:, 2]
        self.goal = mapping.xyz[s][:, self.sides+20]
        self.axes = mapping.rot[s][:, self.sides+12].transpose(0, 1, 3, 2)
        xyz = human.joints[s][:, np.stack([CHAINS[x][1] for x in parts])]
        self.direction = unit(np.diff(xyz, axis=2))
        # Cumulative local source travel, including reversals, rather than world speed or raw hinge speed.
        activity = []
        for part in parts:
            arc = np.diff(source_chain(human, part).arc()[s], axis=0) * self.fps
            activity.append(np.maximum(arc[:, :3].max(1)/.2, arc[:, 3:].max(1)))
        self.rate = np.repeat(np.stack(activity, axis=1), 7, axis=1)
        # Different source bindings can have different rest-axis offsets. Spatial *increments* in the
        # moving chest frame cancel a fixed right-side rest rotation of the measured upper arm.
        chest = mapping.rot[s, 1].transpose(0, 2, 1)
        upper = chest[:, None] @ human.frames[s][:, self.sides+16]
        delta = upper[1:] @ upper[:-1].transpose(0, 1, 3, 2)
        self.increment = Rotation.from_matrix(delta.reshape(-1, 3, 3)).as_rotvec().reshape(len(delta), -1, 3)
        self.torso = model.body(BODIES[1]).id
        self.axes_ids = model.dof_jntid[self.dof.reshape(-1, 7)[:, :2]]

    def predict(self, pose, i, direction, prev, last):
        # At nearly parallel pitch/yaw axes, wrist IK alone can spuriously exchange pitch for wrist roll.
        # Transport the measured upper-arm turn through the two actual shoulder axes as a soft prediction.
        pose[self.cols] = prev
        kin.forward(self.m, self.d, pose)
        axes = self.d.xaxis[self.axes_ids]
        omega = direction * self.increment[i] @ self.d.xmat[self.torso].reshape(3, 3).T
        change = .65 * last
        change.reshape(-1, 7)[:, :2] = np.einsum("nik,nk->ni", axes, omega)
        return prev + change

    def task(self, t, pose, linear):
        """Soft wrist position, wrist axes and two unit segment directions, plus a small clearance buffer."""
        m, d = self.m, self.d
        kin.forward(m, d, pose)
        xyz = d.xpos[self.ids]
        v = np.diff(xyz, axis=1)
        u = unit(v)
        axes = d.xmat[self.wrist].reshape(-1, 3, 3).transpose(0, 2, 1)
        rec = self.pairs.query(m, d, .001)
        near = np.flatnonzero(rec.dist < .001)
        error = np.concatenate([((xyz[:, 2]-self.goal[t])/.005).ravel(),
                                ((axes-self.axes[t])/(.18*np.sqrt(2.))).ravel(),
                                ((u-self.direction[t])/.31).ravel(), (rec.dist[near]-.001)/.0005])
        if not linear:
            return error, None
        bj = kin.body_jacobians(m, d)
        p = bj.jacp[self.ids]
        ju = (np.eye(3)-u[..., None]*u[..., None, :]) @ np.diff(p, axis=1)
        ju /= np.linalg.norm(v, axis=-1)[..., None, None]
        jr = kin.normal_jacobians(bj, np.repeat(self.wrist, 3), axes.reshape(-1, 3))
        jc = self.pairs.gradients(m, d, bj, rec, near)[1]
        J = np.vstack([p[:, 2].reshape(-1, m.nv)/.005, jr.reshape(-1, m.nv)/(.18*np.sqrt(2.)),
                       ju.reshape(-1, m.nv)/.31, jc/.0005])
        return error, J[:, self.dof]

    def solve(self, t, pose, prior, scale, low, high):
        """Projected damped Gauss-Newton. Re-solve on the free variables when a limit would block the step."""
        pose[self.cols] = np.clip(prior, low, high)
        x = pose[self.cols]
        damping = 1.
        for _ in range(6):
            e, J = self.task(t, pose, True)
            g = J.T @ e + scale*(x-prior)
            H = J.T @ J + np.diag(scale+damping)
            active = ((x <= low+1.e-8) & (g > 0.)) | ((x >= high-1.e-8) & (g < 0.))
            step = np.zeros_like(x)
            free = ~active
            if not free.any():
                break
            step[free] = np.linalg.solve(H[np.ix_(free, free)], -g[free])
            step = np.clip(step, -.32, .32)
            if np.max(np.abs(step)) < 2.e-5:
                break
            initial = e @ e + scale @ ((x-prior)**2)
            for alpha in (1., .5, .25):
                trial = np.clip(x+alpha*step, low, high)
                pose[self.cols] = trial
                y, _ = self.task(t, pose, False)
                if y @ y + scale @ ((trial-prior)**2) < initial:
                    x = trial
                    damping = max(.05, damping*.5)
                    break
            else:
                damping *= 8.
                pose[self.cols] = x
        return pose

    def sweep(self, original, direction, fixed_left, fixed_right):
        """Predict from one neighbour while retaining enough reachable travel to the opposite fixed endpoint."""
        q = original.copy()
        start, end = (0, len(q)-1) if direction > 0 else (len(q)-1, 0)
        fixed = fixed_right if direction > 0 else fixed_left
        prev = q[start, self.cols]
        delta = np.zeros_like(prev)
        reach = self.vmax/self.fps
        for t in range(start+direction, end+direction, direction):
            i = min(t, t-direction)
            low, high = np.maximum(self.lo, prev-reach), np.minimum(self.hi, prev+reach)
            if fixed:
                endpoint = original[end, self.cols]
                remaining = abs(t-end)*reach
                low, high = np.maximum(low, endpoint-remaining), np.minimum(high, endpoint+remaining)
                if np.any(low > high+1.e-7):
                    return None
            # A fast source permits rapid articulation. Near singularities the predictor damps redundant turns.
            strength = (self.fps/(9. + 2.*self.rate[i]))**2
            self.solve(t, q[t], self.predict(q[t], i, direction, prev, delta), strength, low, high)
            delta, prev = q[t, self.cols]-prev, q[t, self.cols]
        if fixed:
            q[end] = original[end]
        return q

    def scores(self, poses):
        n, k = poses.shape[:2]
        node = np.empty((n, k))
        for t in range(n):
            for j in range(k):
                e, _ = self.task(t, poses[t, j], False)
                node[t, j] = .5*(e @ e)
        # One complete pose per node. Both arms, when active, share the same path selection.
        grid = poses[:, :, np.r_[0:7, self.cols]]
        scale = np.r_[np.full(3, 25.), np.full(3, 65.), np.full(len(self.cols), 115.)]
        edge, triple = motion_terms(grid, np.arange(n)/self.fps, self.vmax, scale, tol=1.e-7)
        travel = np.abs(grid[1:, None, :, 7:]-grid[:-1, :, None, 7:])*self.fps
        unsupported = np.maximum(0., travel-1.4*self.rate[:, None, None]-2.)
        edge += .5*np.sum((unsupported/3.)**2, axis=-1)
        return Costs(node, edge, triple)


def _smooth(arm, trajectory, chosen, s, first, last, seconds):
    """Regularize actual hinge angles in physical time, including second differences across both seams.

    Minimize ||x - chosen||² + (seconds * fps)^4 ||D2 x||² with the two neighbours on each existing
    side fixed. Restrict the result to the joint box and the reachable cones of the fixed endpoints,
    then remove speed overshoots symmetrically. No angle wrapping or fictitious stops at clip ends.
    """
    begin, end = max(0, first-2), min(len(trajectory), last+3)
    x = trajectory[begin:end, arm.cols].copy()
    x[s.start-begin:s.stop-begin] = chosen[:, arm.cols]
    n = len(x)
    a, b = first-begin, last-begin+1
    if n < 3:
        return chosen.copy()
    d2 = diags((1., -2., 1.), (0, 1, 2), shape=(n-2, n))
    penalty = (seconds * arm.fps)**4 * (d2.T @ d2)
    free = slice(a, b)
    lhs = eye(b-a, format="csc") + penalty.tocsc()[free, free]
    x[free] += spsolve(lhs, -(penalty @ x)[free])
    step = arm.vmax / arm.fps
    t = np.arange(a, b)[:, None]
    lo, hi = arm.lo, arm.hi
    for i in (a-1, b):
        if 0 <= i < n:
            radius = np.abs(t-i) * step
            lo, hi = np.maximum(lo, x[i]-radius), np.minimum(hi, x[i]+radius)
    x[free] = np.clip(x[free], lo, hi)
    # Upper and lower rate-limited envelopes agree wherever the unconstrained result is feasible.
    low, high = x[free].copy(), x[free].copy()
    for y, z in ((low, high), (low[::-1], high[::-1])):
        for i in range(1, len(y)):
            y[i] = np.minimum(y[i], y[i-1]+step)
            z[i] = np.maximum(z[i], z[i-1]-step)
    result = chosen.copy()
    result[first-s.start:last-s.start+1, arm.cols] = .5*(low+high)
    return result


def alternate(robot, mapping, human, q, events, *, smoothing_s=0., include_original=True):
    """Return one full G1 initialization and diagnostics for each corroborated arm interval.

    This function is a proposal generator. Use repair.propose to test the stitched version, then independently
    recheck the complete export. With include_original=False the original is only a diagnostic reference:
    a more expensive IK route can seed the refinement. An infeasible search always leaves the input intact.
    Optional post-route smoothing is retained only when it improves the same physical path objective.
    """
    if not np.isfinite(smoothing_s) or smoothing_s < 0.:
        raise ValueError("smoothing_s must be finite and nonnegative")
    m = kin.load_model(robot.model_path)
    validate_g1(m)
    n = len(human.time)
    out = np.asarray(q, dtype=float).copy()
    if (out.shape != (n, m.nq) or not np.isfinite(out).all()
            or not np.allclose(np.linalg.norm(out[:, 3:7], axis=1), 1., rtol=0., atol=1.e-5)
            or not np.array_equal(mapping.motion.time, human.time)):
        raise ValueError("incompatible G1 poses or clock")
    logs = []
    for block in _regions([e for e in events if e["part"].endswith("_arm")], n, human.source.fps):
        start = perf_counter()
        a, b = block["first"], block["last"]
        left, right = a > 0, b < n-1
        s = slice(max(a-1, 0), min(b+2, n))
        parts = sorted({e["part"] for e in block["events"]})
        arm = _Arms(m, mapping, human, parts, s)
        original = out[s].copy()
        paths = {"retained": original} if include_original else {}
        for label, step in (("forward", 1), ("reverse", -1)):
            candidate = arm.sweep(original, step, left, right)
            if candidate is not None:
                paths[label] = candidate
        trial = dict(first=a, last=b, parts=parts, names=list(paths), changed=False,
                     include_original=include_original, smoothing_s=smoothing_s, smoothed=False)
        zeros = np.zeros(len(original), dtype=int)
        if not include_original:
            trial["initial"] = arm.scores(original[:, None]).value(zeros)
        if not paths:
            logs.append(clean(dict(**trial, whole=[], objective=None, first_break=None,
                                   fallback="no_ik_track", seconds=perf_counter()-start)))
            continue
        grid = np.stack(list(paths.values()), axis=1)
        costs = arm.scores(grid)
        route, whole = cheapest(costs), cheapest(costs, whole=True)
        # Identical reconstructions can differ by roundoff. Prefer one path to artificial label switches.
        if whole.pick is not None and np.isclose(route.cost, whole.cost, atol=1.e-8, rtol=1.e-10):
            route = whole
        if include_original:
            trial["initial"] = costs.value(zeros)
        trial.update(whole=[costs.value(np.full(len(grid), i)) for i in range(len(paths))],
                     objective=route.cost, route_objective=route.cost, first_break=route.first_break)
        if route.pick is None:
            trial["fallback"] = "no_feasible_route"
        else:
            chosen = grid[np.arange(len(grid)), route.pick]
            if smoothing_s:
                candidate = _smooth(arm, out, chosen, s, a, b, smoothing_s)
                score = arm.scores(candidate[:, None]).value(zeros)
                trial["smoothed_objective"] = score
                if score < route.cost-1.e-7:
                    chosen = candidate
                    trial.update(smoothed=True, objective=score)
            if not include_original or trial["objective"] < trial["initial"]-1.e-7:
                out[s] = chosen
                trial.update(used=np.bincount(route.pick, minlength=len(paths)),
                             switches=np.count_nonzero(np.diff(route.pick)),
                             changed=not np.array_equal(original, chosen))
            else:
                trial["fallback"] = "no_improvement"
        logs.append(clean(dict(**trial, seconds=perf_counter()-start)))
    return out, logs
