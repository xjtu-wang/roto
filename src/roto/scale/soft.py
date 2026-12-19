"""Soft wrist and ankle losses inside ROTO's trajectory SQP, with optional source-based stance anchors."""
from dataclasses import dataclass

import numpy as np

from .. import collision, kin
from ..quality.evidence import Evidence, Policy
from ..quality.replay import sole_samples
from ..retarget import Solver, SqpConfig, problem_from_source
from .targets import BODIES, KEYS, segment_id


@dataclass(frozen=True)
class Weights:
    wrist: float = 0.
    ankle: float = 0.
    radius: float = .010
    floor: float = .08
    stance_xy: float = 0.
    stance_z: float = 0.
    smoothness: float = 1.
    root_smoothness: float = 1.
    contact: float = 1.

    def __post_init__(self):
        if (not all(np.isfinite(x) and x >= 0 for x in vars(self).values())
                or not self.radius or self.floor > 1.):
            raise ValueError("invalid soft tracking parameters")


def radial(displacement, weights, radius, floor):
    """Sum of smooth radial costs, exact gradient and PSD curvature in Cartesian coordinates.

    At distance r the multiplier on the quadratic gradient is floor + (1-floor) r²/(r² + radius²).
    There is neither a kink at the radius nor a feasibility test. This is not the outlier downweighting of Huber.
    """
    squared = np.einsum("ij,ij->i", displacement, displacement)
    scale = radius ** 2
    v = .5 * (weights @ (squared - (1. - floor) * scale * np.log1p(squared / scale)))
    lam = weights * (floor + (1. - floor) * squared / (squared + scale))
    rank_one = 2. * weights * (1. - floor) * scale / (squared + scale) ** 2
    return float(v), lam, rank_one


class SoftSolver(Solver):
    """Direct joint-position terms share the native hard constraints, QP and line-search objective."""

    def __init__(self, robot, mapping, weights: Weights, *, human=None, max_iter=30):
        cfg = SqpConfig(max_iter=max_iter, w_acc=10. * weights.smoothness,
                        w_root_acc=3e3 * weights.root_smoothness, w_root_rot=3e2 * weights.root_smoothness,
                        w_contact=100. * weights.contact)
        super().__init__(problem_from_source(mapping.motion.source, robot), cfg)
        self.settings = weights
        self.end_bodies = np.array([self.model.body(BODIES[i]).id for i in (12, 13, 6, 7)])
        self.goal = mapping.ends
        self.reweighted = None
        self.precision = np.repeat([float(weights.wrist), float(weights.ankle)], 2)
        self.anchor = None
        if weights.stance_xy or weights.stance_z:
            if human is None:
                raise ValueError("stance tracking requires the unmodified human motion")
            ev = Evidence(human, robot, Policy())
            self.foot_ids = np.repeat(self.end_bodies[2:], 4)
            self.local_sole = sole_samples(robot).reshape(-1, 3)
            world = mapping.xyz[:, 7:9, None] + np.einsum("tfij,fkj->tfki", mapping.rot[:, 6:8], sole_samples(robot))
            goals = world.copy()
            force = np.zeros_like(goals)
            for s in ev.contacts:
                if s.mode == "uncertain":
                    continue
                ix = (slice(s.start, s.stop + 1), s.foot, s.corner)
                w = ev.confidence[ix] ** 2
                if s.mode == "stance":
                    goals[ix][:, :2] = np.average(world[ix][:, :2], axis=0, weights=w)
                goals[ix][:, 2] = .0018
                force[ix] = w[:, None] * [weights.stance_xy, weights.stance_xy, weights.stance_z]
            self.anchor, self.strength = goals.reshape(self.T, 8, 3), force.reshape(self.T, 8, 3)

    def surface_balance(self, clearance=.010, shoulder=1.):
        """Vary positive self clearance and shoulder normals independently. Never drop collision pairs.

        The original cutoffs for collision queries, floor margin and slope on actual penetration stay fixed.
        Only the target clearance for a pair may decrease, never below the smaller of 1 mm and its rest value.
        Call once before solving.
        """
        if (not .001 <= clearance <= self.cfg.coll_margin or not 0. <= shoulder <= 1.
                or self.reweighted is not None):
            raise ValueError("invalid or repeated surface adjustment")
        self.margin = np.minimum(self.margin, clearance)
        idx = np.flatnonzero(self.nmask & np.array(["_shoulder_" in n for n in self.body_names]))
        self.reweighted = (idx, self.cfg.w_normal * shoulder)
        if shoulder < 1.:
            self.nmask = self.nmask.copy()
            self.nmask[idx] = False

    def frame(self, t, qt, with_jac, coll_cutoff=collision.DISTMAX):
        fr = super().frame(t, qt, with_jac, coll_cutoff)
        d, w = self.data, self.settings
        if self.reweighted is not None:
            ids, c = self.reweighted
            if 0. < c < self.cfg.w_normal:
                res = (fr.n_s[ids] - self.normal_targets[t, ids]).ravel()
                fr.normal += .5 * c * float(res @ res)
                if with_jac:
                    J = kin.normal_jacobians(fr.bj, self.slot_bid[ids], fr.n_s[ids]).reshape(-1, self.nv)
                    fr.g += c * (J.T @ res)
                    fr.H += c * (J.T @ J)
        e = d.xpos[self.end_bodies] - self.goal[t]
        value, lam, slope = radial(e, self.precision, w.radius, w.floor)
        fr.point += value
        if with_jac:
            J = fr.bj.jacp[self.end_bodies]
            rows = J.reshape(-1, self.nv)
            projected = np.einsum("bi,bij->bj", e, J)
            fr.g += lam @ projected
            fr.H += rows.T @ (np.repeat(lam, 3)[:, None] * rows) + projected.T @ (slope[:, None] * projected)
        if self.anchor is not None:
            xyz, lever = kin.point_positions(d.xpos, d.xmat.reshape(-1, 3, 3), self.foot_ids, self.local_sole)
            r, c = (xyz - self.anchor[t]).ravel(), self.strength[t].ravel()
            fr.point += .5 * float(c @ (r * r))
            if with_jac:
                rows = kin.point_jacobians(fr.bj, self.foot_ids, lever).reshape(-1, self.nv)
                fr.g += rows.T @ (c * r)
                fr.H += rows.T @ (c[:, None] * rows)
        return fr


class CenteredSolver(SoftSolver):
    """Subtract exactly the translation component of each of four endpoint patches.

    sum w_i ||e_i - mean_w(e)||² = sum w_i ||e_i||² - sum(w_i) ||mean_w(e)||².
    The same identity applies to the Jacobian and the cross term. Keep normals, contact rows, pose
    measurements, direct joint terms, geometry and all remaining slots unchanged.
    """
    def __init__(self, robot, mapping, weights, *, by_anchor=False, **kwargs):
        super().__init__(robot, mapping, weights, **kwargs)
        weights_all = np.zeros(len(self.body_names))
        weights_all[self.wmask] = self.w_slot
        if by_anchor:
            # One mean per anatomical endpoint. Retain relative motion between roll, pitch and yaw links.
            ids = np.array([segment_id(b) for b in self.body_names])
            select = ids[None] == np.asarray(KEYS)[:, None]
        else:
            select = self.slot_bid[None] == self.end_bodies[:, None]
        self.patch_ids = np.flatnonzero(select.any(0) & self.wmask)
        weighted = (select * weights_all)[:, self.patch_ids]
        mass = weighted.sum(1)
        if np.any(mass <= 0.):
            raise ValueError("empty or unweighted G1 endpoint patch")
        self.reduce = weighted / np.sqrt(mass[:, None])

    def frame(self, t, qt, with_jac, coll_cutoff=collision.DISTMAX):
        fr = super().frame(t, qt, with_jac, coll_cutoff)
        idx = self.patch_ids
        e = (self.reduce @ (fr.p_s[idx] - self.targets[t, idx])).ravel()
        fr.point -= .5 * float(e @ e)
        if with_jac:
            J = (self.reduce @ fr.J_s[idx].reshape(len(idx), -1)).reshape(-1, self.nv)
            fr.g -= J.T @ e
            fr.H -= J.T @ J
        return fr
