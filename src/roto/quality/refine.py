"""Trust-region refinement of a full trajectory or an event window with two frozen neighbouring frames per side."""
import time
from dataclasses import replace

import numpy as np
from scipy import sparse

from .. import kin
from ..retarget import Solver, SqpConfig, problem_from_source
from ..retarget.config import HARD_TOL
from .constraints import Modules, Rows, Tasks
from .evidence import phase_curves
from .trajectory import difference


def constrained_step(hessian, gradient, matrix, lo, hi, deadline):
    """Solve a sparse convex QP, keeping equalities separate from the one-sided inequalities."""
    import clarabel

    if np.any(lo > hi):
        return None, "PrimalInfeasible"
    eq = lo == hi
    lower, upper = np.isfinite(lo) & ~eq, np.isfinite(hi) & ~eq
    rows = sparse.vstack([matrix[eq], -matrix[lower], matrix[upper]], format="csc")
    b = np.r_[lo[eq], -lo[lower], hi[upper]]
    neq = int(eq.sum())
    cones = []
    if neq:
        cones.append(clarabel.ZeroConeT(neq))
    if neq < len(b):
        cones.append(clarabel.NonnegativeConeT(len(b) - neq))
    options = clarabel.DefaultSettings()
    options.verbose = False
    options.direct_solve_method = "qdldl"
    options.max_threads = 1
    options.max_iter = 60
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        return None, "time_limit"
    options.time_limit = min(remaining, 30.)
    P = sparse.triu(hessian, format="csc")
    result = clarabel.DefaultSolver(P, gradient, rows, b, cones, options).solve()
    status = str(result.status)
    if status not in ("Solved", "AlmostSolved") or not np.isfinite(result.x).all():
        return None, status
    return np.asarray(result.x), status


def window_solver(verifier, begin, end):
    src = verifier.motion.source
    cut = slice(begin, end)
    sub = replace(src, targets=src.targets[cut], normal_targets=src.normal_targets[cut],
                  toe=src.toe[cut], heel=src.heel[cut])
    return Solver(problem_from_source(sub, verifier.robot), SqpConfig())


class Refiner:
    """A single set of pose increments, per-contact anchors and fixed outside context.

    Frame constraints are exact in the QP for hinges, velocity and fixed tendons. Distances are linearized at the
    current pose and the subframe poses. Trial queries and the independent replay check the nonlinear constraints.
    """
    def __init__(self, verifier, report, first, last, modules: Modules):
        if not 0 <= first <= last < len(verifier.t):
            raise ValueError("invalid repair window")
        self.v, self.first, self.last, self.modules = verifier, first, last, modules
        self.begin, self.end = max(0, first - 2), min(len(verifier.t), last + 3)
        self.sv = sv = window_solver(verifier, self.begin, self.end)
        self.tasks = Tasks(sv, verifier, self.begin, self.end, modules, report)
        hip, _, _, shoulder, _, wrist = verifier.body_points()
        self.tasks.references = phase_curves(verifier.r.soles, hip.mean(1), shoulder, wrist, verifier.t)
        self.active = np.isin(np.arange(self.begin, self.end), np.arange(first, last + 1))
        # Smoothly damp the first/last movable poses, without adding artificial endpoint stops at clip ends.
        k = np.arange(self.begin, self.end)
        taper = np.ones(len(k))
        if first > 0:
            taper = np.minimum(taper, (k - first + 1) / 4.)
        if last < len(verifier.t) - 1:
            taper = np.minimum(taper, (last + 1 - k) / 4.)
        self.taper = np.clip(taper, 0., 1.)
        self.tether = (1.5 + 90. * (1. - self.taper) ** 2)[:, None] * np.r_[np.full(3, 30.), np.ones(sv.nv - 3)]
        self.reference = verifier.r.q[self.begin:self.end].copy()
        # Always include original offending fractions, even if a step slows the interval down.
        r = verifier.r
        samples = r.samples[(r.low < .0004) | (r.gap < .002)]
        self.grid = {t: set(samples[(samples > t + self.begin) & (samples < t + self.begin + 1)] - t - self.begin)
                     for t in range(sv.T - 1) if np.any(self.active[t:t + 2])} if modules.geometry else {}

    def _subframes(self, q, rows=None):
        """Check real geometry. A new near pair becomes a row on the next linearization."""
        sv, nv = self.sv, self.sv.nv
        if not self.grid:
            return 0.
        worst = 0.
        fs = sv.floor_samples
        for t, points in self.grid.items():
            # The replay fixes the initial grid. Add samples for a new angular sweep and at least one midpoint.
            delta = difference(q[t], q[t + 1])
            count = int(np.clip(np.ceil(np.max(np.abs(delta[3:])) / self.v.cfg.step_rad),
                                2, self.v.cfg.max_substeps))
            points.update(i / count for i in range(1, count))
            for u in sorted(points):
                pose = kin.integrate(sv.model, q[t:t + 1], delta[None], u)[0]
                kin.forward(sv.model, sv.data, pose)
                d = sv.data
                gp = fs.heights(d.xpos, d.xmat.reshape(-1, 3, 3), .012)
                pairs = sv.coll.query(sv.model, d, .015)
                worst = max(worst, sv.cfg.ground_margin - gp.d.min(initial=.1), -pairs.dist.min(initial=.1))
                if rows is None:
                    continue
                bj = kin.body_jacobians(sv.model, d)
                near = np.flatnonzero(gp.d < .009)
                # Keep the extremal rows for each face over a trust box, including a small curvature buffer.
                box = np.full(nv, .10)
                keep = fs.undominated(bj, gp, near, -box, box)
                ground = fs.jacobians(bj, gp, keep)
                active = np.flatnonzero(pairs.dist < .012)
                dist, coll = sv.coll.gradients(sv.model, d, bj, pairs, active)
                J = np.vstack([ground, coll])
                rhs = np.r_[sv.cfg.ground_margin + .0001 - gp.d[keep], -dist]
                if len(rhs):
                    # First-order interpolation on the tangent increments. Re-evaluate the exact slerp at trial time.
                    rows.add([(t * nv, (1. - u) * J), ((t + 1) * nv, u * J)], rhs)
        return worst

    def _value(self, q, terms, extra, violation):
        sv = self.sv
        v = kin.differentiate(sv.model, q[:-1], q[1:])
        c = np.diff(v, axis=0)
        adapt = .5 * np.sum(sv.lam * (self.tasks.weights[1:-1] - 1.) * c * c)
        regularizer = .5 * np.sum(self.tether * difference(self.reference, q) ** 2)
        bad = max(terms.limit_max, terms.vel_max, terms.tendon_max, terms.ground_max, violation,
                  -terms.coll_min_dist if self.modules.geometry else 0., 0.)
        return (float(bad), float(terms.merit(sv.cfg) + adapt + regularizer + extra))

    def _qp(self, q, delta, deadline):
        sv, T, D = self.sv, self.sv.T, self.sv.nv
        stages, c, terms = sv.assemble(q, delta)
        extra, soft = self.tasks.eval(q, True)
        n = self.tasks.n
        hard = Rows(n)
        violation = self._subframes(q, hard)
        metric = self._value(q, terms, extra, violation)
        identity, hinge = np.eye(D), np.eye(D)[sv.hinge_dof]
        tether = difference(self.reference, q)
        for t, st in enumerate(stages):
            i = t * D
            if self.active[t]:
                scale = delta * self.taper[t] * np.r_[np.full(3, .35), np.ones(D - 3)]
                hard.add([(i, identity)], np.maximum(st.lb, -scale), np.minimum(st.ub, scale))
                C, low = st.hard()
                if len(C):
                    low = low.copy()
                    low[:len(st.l_ground)] += .00015
                    hard.add([(i, C)], low)
                if len(st.l_coll):
                    clear = sv.margin[sv.row_ids[t].pair]
                    # The soft native margin remains in the merit. A zero-distance contact is legal.
                    if self.modules.geometry:
                        hard.add([(i, st.C_coll)], st.l_coll - clear)
                    near = st.l_coll > -.001
                    if near.any():
                        soft.add([(i, st.C_coll[near])], np.maximum(st.l_coll[near], 0.), 2.e5)
                st.H[np.diag_indices(D)] += self.tether[t]
                st.g += self.tether[t] * tether[t]
            else:
                hard.add([(i, identity)], np.zeros(D), np.zeros(D))
            if t < T - 1 and (self.active[t] or self.active[t + 1]):
                # The two trust boxes imply most velocity rows. Retain every row that could bind, also at seams.
                width = delta * (self.taper[t] + self.taper[t + 1])
                keep = (st.vel_lo >= -width) | (st.vel_hi <= width)
                if keep.any():
                    hard.add([(i, -hinge[keep]), (i + D, hinge[keep])], st.vel_lo[keep], st.vel_hi[keep])
                if st.con_C is not None and len(st.con_C):
                    soft.add([(i, st.con_C), (i + D, st.con_D)], st.con_grad / st.con_curv, st.con_curv)
            if 0 < t < T - 1:
                soft.add([(i - D, identity), (i, -2 * identity), (i + D, identity)], -c[t],
                         self.tasks.weights[t] * sv.lam)
        H = sparse.block_diag([s.H for s in stages] + [sparse.csc_matrix((n - T * D, n - T * D))], format="csc")
        g = np.concatenate([s.g for s in stages] + [np.zeros(n - T * D)])
        A, lo, hi = hard.build()
        B, r, w = soft.build()
        H = H + B.T @ sparse.diags(w) @ B
        g -= B.T @ (w * r)
        step, status = constrained_step(H, g, A, lo, hi, deadline)
        if step is None:
            return metric, None, status
        dq = step[:T * D].reshape(T, D).copy()
        dq[~self.active] = 0.
        return metric, dq, status

    def solve(self, *, initial=None, max_iter=6, deadline=np.inf):
        q = self.reference.copy()
        if initial is not None:
            q[self.active] = initial[self.first:self.last + 1]
        history, delta = [], .105
        for _ in range(max_iter):
            if time.perf_counter() >= deadline:
                break
            (old_bad, old_loss), dq, status = self._qp(q, delta, deadline)
            log = dict(status=status, delta=delta, accepted=False, before_m=old_bad, before=old_loss)
            history.append(log)
            if dq is None:
                if "Infeasible" in status and delta < .2:
                    delta *= 2.
                    continue
                break
            for alpha in (1., .5, .25, .125, .0625):
                if time.perf_counter() >= deadline:
                    break
                y = kin.integrate(self.sv.model, q, dq, alpha)
                terms = self.sv.evaluate(y)
                # Never introduce new joint, tendon or velocity violations, including at a seam.
                if max(terms.limit_max, terms.tendon_max, terms.vel_max) > HARD_TOL:
                    continue
                extra, _ = self.tasks.eval(y, False)
                bad, loss = self._value(y, terms, extra, self._subframes(y))
                restoring = old_bad > HARD_TOL and bad < old_bad - 1e-7
                if restoring or (bad <= HARD_TOL and loss < old_loss - 1e-8):
                    q = y
                    log.update(accepted=True, alpha=alpha, loss=loss, violation_m=bad,
                               max_step=float(alpha * np.abs(dq).max()))
                    break
            if log["accepted"] and (log["max_step"] < 2.e-4 or (
                    bad <= HARD_TOL and old_bad <= HARD_TOL and old_loss - loss < 1.e-5 * abs(old_loss))):
                break
            if len(history) >= 3 and not any(h["accepted"] for h in history[-3:]):
                break
            delta = min(delta * 1.3, .18) if log["accepted"] and alpha == 1 else delta * .55
            if delta < .001:
                break
        result = self.v.r.q.copy()
        result[self.first:self.last + 1] = q[self.active]
        return result, history
