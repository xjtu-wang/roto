"""Optional event terms used only after the native, full-trajectory comparison.

One Gauss-Newton model over all movable poses and all contact anchors. No direct modifications of root height.
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .. import kin
from .evidence import derivative, smooth
from .replay import SIDES, sole_samples
from .verify import CHAINS


class Rows:
    """Sparse block rows, column offsets relative to the full window including its frozen halo."""
    def __init__(self, n):
        self.n, self.size = n, 0
        self.ii, self.jj, self.val, self.low, self.high = [], [], [], [], []

    def add(self, blocks, target, upper=np.inf):
        y = np.atleast_1d(np.asarray(target, float))
        for offset, block in blocks:
            matrix = np.atleast_2d(block)
            if len(matrix) != len(y):
                raise ValueError("row and target dimensions differ")
            i, j = np.nonzero(matrix)
            self.ii.append(i + self.size)
            self.jj.append(j + offset)
            self.val.append(matrix[i, j])
        self.low.append(y)
        self.high.append(np.broadcast_to(upper, y.shape))
        self.size += len(y)

    def build(self):
        if not self.size:
            return sparse.csc_matrix((0, self.n)), np.empty(0), np.empty(0)
        a = sparse.csc_matrix((np.concatenate(self.val), (np.concatenate(self.ii), np.concatenate(self.jj))),
                              shape=(self.size, self.n))
        return a, np.concatenate(self.low), np.concatenate(self.high)


@dataclass(frozen=True)
class Modules:
    geometry: bool = False   # V2
    support: bool = False    # V3
    adaptive: bool = False   # V4
    peaks: bool = False      # V5
    relations: bool = False  # V6
    weight: float = 1.
    endpoints: bool = False
    preserve_lift: bool = False


def activity_weights(motion, adaptive):
    """Multipliers of V0's physical second-difference penalty. Keep root rotation weights unchanged."""
    x, t = motion.joints, motion.time
    w = np.ones((len(t), 35))
    if adaptive:
        for ids, source in CHAINS.values():
            speed = np.linalg.norm(derivative(x[:, source], t), axis=-1).max(1)
            w[:, 6 + np.array(ids)] = smooth(.55 + 1.65 / (1. + (speed / .45) ** 2),
                                            motion.source.fps, .1)[:, None]
    return w


class Kinematics:
    """Evaluate points and their tangent-space Jacobians at the current iterate."""
    def __init__(self, solver, q, jac):
        self.sv, self.q, self.jac = solver, q, jac
        self.ids = {solver.model.body(i).name: i for i in range(solver.model.nbody)}
        self.cache = {}

    def pose(self, t):
        if t not in self.cache:
            m, d = self.sv.model, self.sv.data
            kin.forward(m, d, self.q[t])
            bj = kin.body_jacobians(m, d) if self.jac else None
            self.cache[t] = (d.xpos.copy(), d.xmat.reshape(-1, 3, 3).copy(), bj)
        return self.cache[t]

    def point(self, t, body, local=None):
        pos, rot, bj = self.pose(t)
        b = self.ids[body] if isinstance(body, str) else body
        r = rot[b] @ local if local is not None else np.zeros(3)
        if not self.jac:
            return pos[b] + r, None
        j = bj.jacp[b] if local is None else kin.point_jacobians(bj, np.array([b]), r[None])[0]
        return pos[b] + r, j

    def slot(self, t, ix):
        return self.point(t, self.sv.slot_bid[ix], self.sv.slot_local[ix])


class Tasks:
    """Contact anchors, amplitude and torso-relative order on frozen human event windows."""
    def __init__(self, solver, verifier, begin, end, modules, previous):
        self.sv, self.v = solver, verifier
        self.ev = verifier.evidence
        self.m = modules
        self.begin, self.end = begin, end        # global indices, end exclusive
        self.sole = sole_samples(verifier.robot)
        self.feet = verifier.robot.slots["foot_body_names"]
        self.a0 = solver.T * solver.nv
        self.contacts = []
        if modules.support:
            for s in self.ev.contacts:
                if s.start < end and s.stop >= begin:
                    self.contacts.append(s)
        self.n = self.a0 + 2 * len(self.contacts)
        self.previous = previous
        self.weights = activity_weights(verifier.motion, modules.adaptive)[begin:end]
        self.ends = []
        if modules.endpoints:
            for part in ("wrist_yaw", "ankle_roll"):
                for side in SIDES:
                    name = f"{side}_{part}_link"
                    mask = solver.body_names == name
                    self.ends.append((name, solver.slot_local[mask].mean(0), solver.targets[:, mask].mean(1)))

    def eval(self, q, linear):
        """Return nonlinear loss and, on a linearization, residual rows (Jacobian, target, precision).

        For fixed q, a shared planar anchor's minimizer is its weighted mean including the landing prior. The QP
        includes its two free increments. Every trial re-eliminates it analytically, including at a sliding contact.
        """
        self.fk, self.rows, self.value = Kinematics(self.sv, q, linear), Rows(self.n) if linear else None, 0.
        self.anchors = []
        for name, local, target in self.ends:
            for t, goal in enumerate(target):
                p, j = self.fk.point(t, name, local)
                self.ls([(t * self.sv.nv, j)], goal - p, 240.)
        if self.m.support:
            self.support()
        if self.m.peaks:
            self.peaks()
        if self.m.preserve_lift:
            self.preserve_lift()
        if self.m.relations:
            self.relations()
        return self.value, self.rows

    def ls(self, blocks, target, weight):
        self.value += .5 * float(np.sum(weight * np.square(target)))
        if self.rows is not None:
            self.rows.add(blocks, target, weight)

    def support(self):
        for k, s in enumerate(self.contacts):
            f, j = s.foot, s.corner
            ts = np.arange(max(s.start, self.begin), min(s.stop + 1, self.end))
            ref = self.ev.soles[ts, f, j, :2]
            landing = self.ev.soles[s.start, f, j, :2]
            displacement = np.zeros_like(ref) if s.mode == "stance" else ref - landing
            # Weak evidence cannot turn a glide into a planted stance.
            w = self.ev.confidence[ts, f, j] ** 2 * (.07 if s.mode == "uncertain" else 1.)
            p, J = zip(*(self.fk.point(i - self.begin, self.feet[f], self.sole[f, j]) for i in ts))
            p = np.asarray(p)
            prior = 1.5
            anchor = (prior * landing + w @ (p[:, :2] - displacement)) / (prior + w.sum())
            self.anchors.append(anchor)
            col = self.a0 + 2 * k
            xy_weight = self.m.weight * 1600.
            self.ls([(col, np.eye(2))], landing - anchor, xy_weight * prior)
            for i, t in enumerate(ts):
                pos = (t - self.begin) * self.sv.nv
                blocks = [] if self.rows is None else [(pos, J[i][:2]), (col, -np.eye(2))]
                self.ls(blocks, anchor + displacement[i] - p[i, :2], xy_weight * w[i])
                self.ls([] if self.rows is None else [(pos, J[i][2])], .002 - p[i, 2],
                        self.m.weight * 3200. * w[i])

    def height(self, t, name):
        """Match the actual lowest sole corner and/or hip height used by the event measurement."""
        jac = self.rows is not None
        val, row = 0., np.zeros(self.sv.nv) if jac else None
        if name.endswith("_lift"):
            side = int(name.startswith("right"))
            corners = [self.fk.point(t, self.feet[side], pt) for pt in self.sole[side]]
            p, j = min(corners, key=lambda x: x[0][2])
            val, row = p[2], j[2] if jac else None
        if name == "squat" or "relative" in name:
            for s in SIDES:
                x, j = self.fk.point(t, s + "_hip_pitch_link")
                val -= .5 * x[2]
                if jac:
                    row = row - .5 * j[2]
        return val, row

    def preserve_lift(self):
        """After a phase regression, anchor the retained shape of the nearby leg and hip peaks."""
        for ev in self.previous["peaks"]:
            name, frame = ev["kind"], ev["frame"]
            if name != "squat" and not name.endswith("_lift"):
                continue
            for i in range(max(self.begin, frame - 4), min(self.end, frame + 5)):
                t = i - self.begin
                height, row = self.height(t, name)
                self.ls([(t * self.sv.nv, row)], self.references[name][i] - height, 8000.)

    def peaks(self):
        jac = self.rows is not None
        for ev in self.previous["peaks"]:
            name, frame = ev["kind"], ev["frame"]
            if ev["ratio"] >= .94 or not self.begin <= frame < self.end:
                continue
            side = int(name.startswith("right"))
            arm = SIDES[side] + "_"
            # Freeze the desired rise relative to the pre-repair baseline, never relative to the new root.
            shortfall = max(0., .91 * ev["value"] - ev["robot"])
            if shortfall <= 0:
                continue
            for i in range(max(self.begin, frame - 2), min(self.end, frame + 3)):
                t, off = i - self.begin, (i - self.begin) * self.sv.nv
                weight = self.m.weight * 2400. * np.exp(-.5 * ((i - frame) / 1.15) ** 2)
                goal = self.references[name][i] + shortfall
                if name.endswith("_lift") or name == "squat":
                    val, row = self.height(t, name)
                elif name == "turn":
                    a, A = self.fk.point(t, "left_shoulder_roll_link")
                    b, B = self.fk.point(t, "right_shoulder_roll_link")
                    x, y = (a - b)[:2]
                    start = self.references[name][0]
                    direction = np.sign(self.ev.curves[name][frame] - self.ev.curves[name][0])
                    reference = self.references[name][i]
                    val = (np.arctan2(-x, y) - reference + np.pi) % (2 * np.pi) - np.pi + reference
                    goal = direction * (reference - start) + shortfall
                    val = direction * (val - start)
                    row = (direction * (x * (A - B)[1] - y * (A - B)[0]) / max(1e-6, x*x + y*y)) if jac else None
                    weight *= .1
                elif name.endswith("_speed"):
                    if not 0 < t < len(self.fk.q) - 1:
                        continue
                    a, A = self.fk.point(t + 1, arm + "wrist_yaw_link")
                    b, B = self.fk.point(t - 1, arm + "wrist_yaw_link")
                    d = (a - b) * self.sv.fps / 2
                    speed = np.linalg.norm(d)
                    u = d / max(1e-6, speed) * self.sv.fps / 2
                    if goal > speed:
                        blocks = [(off - self.sv.nv, -u @ B), (off + self.sv.nv, u @ A)] if jac else []
                        self.ls(blocks, goal - speed, weight * .008)
                    continue
                else:
                    a, A = self.fk.point(t, arm + "wrist_yaw_link")
                    b, B = self.fk.point(t, arm + "shoulder_roll_link")
                    if name.endswith("_reach"):
                        val = np.linalg.norm(a - b)
                        row = (a - b) @ (A - B) / max(1e-6, val) if jac else None
                    else:
                        val, row = a[2] - b[2], A[2] - B[2] if jac else None
                if goal > val:
                    self.ls([(off, row)], goal - val, weight)

    def relations(self):
        jac = self.rows is not None
        for a, b, part in self.ev.touch:
            d0, ia, ib = self.ev.pairs[part]
            for i in range(max(self.begin, a), min(self.end, b + 1)):
                t = i - self.begin
                x, A = self.fk.slot(t, ia[i])
                y, B = self.fk.slot(t, ib[i])
                gap = np.linalg.norm(x - y)
                if gap > d0[i] + .012:
                    row = (x - y) @ (A - B) / gap if jac else None
                    w = min(1., (i - a + 1) / 3, (b - i + 1) / 3)
                    self.ls([(t * self.sv.nv, row)], d0[i] + .012 - gap, w * 1100. * self.m.weight)
        for a, b, sign in self.ev.order:
            for i in range(max(self.begin, a), min(self.end, b + 1)):
                t = i - self.begin
                parts = []
                for s, frac in zip(SIDES, (self.ev.l_frac[i], self.ev.r_frac[i])):
                    p, P = self.fk.point(t, s + "_elbow_link")
                    q, Q = self.fk.point(t, s + "_wrist_yaw_link")
                    parts.append((p + frac * (q - p), P + frac * (Q - P) if jac else None))
                (x, A), (y, B) = parts
                _, rot, bj = self.fk.pose(t)
                torso = self.fk.ids["torso_link"]
                u = rot[torso, :, 0] * sign
                depth = u @ (x - y)
                goal = min(abs(self.ev.depth[i]), .065)
                if depth < goal:
                    row = u @ (A - B) + np.cross(u, x - y) @ bj.jacr[torso] if jac else None
                    self.ls([(t * self.sv.nv, row)], goal - depth, 1500. * self.m.weight)
