"""Independent export reader and MuJoCo replay. Does not import solver, warm start or solver QA."""
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .. import collision, kin
from .trajectory import canonical, difference, velocities

SIDES = ("left", "right")
CORNERS = ("heel_inner", "heel_outer", "toe_inner", "toe_outer")


def substeps(extent, angle, cfg):
    """Always retain the same midpoints when slot travel or a joint sweep triggers a denser check."""
    required = np.maximum(np.asarray(extent) / cfg.step_m, np.asarray(angle) / cfg.step_rad)
    bounded = np.clip(required, cfg.min_substeps, cfg.max_substeps)
    return (2 ** np.ceil(np.log2(bounded))).astype(int)


def read_export(file, model, motion):
    with np.load(file, allow_pickle=False) as z:
        expected = [model.joint(j).name for j in range(model.njnt)]
        if not np.array_equal(z["joint_names"], expected):
            raise ValueError("export joint order does not match MJCF")
        p, fps = z["qpos"].astype(float), float(z["fps"])
        if p.shape != (len(motion.time), model.nq) or fps != motion.source.fps:
            raise ValueError("export length or fps mismatch")
        if "time" in z and not np.array_equal(z["time"], motion.time):
            raise ValueError("export time mismatch")
        if "source_frame" in z and not np.array_equal(z["source_frame"], motion.source_frame):
            raise ValueError("original time mapping mismatch")
        if str(z["stem"]) != motion.meta["record"]["id"]:
            raise ValueError("export clip id mismatch")
        q = canonical(p)
        v = velocities(q, motion.time)
        if "qvel" in z and (z["qvel"].shape != v.shape or not np.allclose(z["qvel"], v, atol=1e-6, rtol=1e-6)):
            raise ValueError("stored velocities do not match exported poses")
        return q, v


def sole_samples(robot):
    """Four actual sole samples per foot, nearest the corners of its planar contact patch."""
    s = robot.slots
    samples = []
    for side, body in enumerate(s["foot_body_names"]):
        x = s["floor_local_pos"][s["floor_body_names"] == body]
        x = x[x[:, 2] < x[:, 2].min() + .002]
        z = x[:, 2].min()
        goals = np.array([[u, v * (1 - 2 * side), z] for u in (-.05, .12) for v in (-.025, .025)])
        samples.append(x[np.linalg.norm(goals[:, None] - x[None], axis=2).argmin(1)])
    return np.array(samples, float)


def source_soles(motion, robot):
    """Carry four sole points on the source ankle. Fit the rigid part of the source foot slots, once per frame."""
    s = robot.slots
    soles = sole_samples(robot)
    result = []
    for side, name in enumerate(s["foot_body_names"]):
        ix = s["body_names"] == name
        x = s["local_pos"][ix].astype(float)
        y = motion.source.targets[:, ix]
        cross = (x - x.mean(0)).T @ (y - y.mean(1, keepdims=True))
        u, _, vt = np.linalg.svd(cross)
        u[:, :, -1] *= np.linalg.det(u @ vt)[:, None]
        result.append((soles[side] - x.mean(0)) @ (u @ vt) + y.mean(1, keepdims=True))
    return np.stack(result, axis=1)


def visual_vertices(m):
    """Extreme mesh vertices in geom coordinates. These attain the exact min height of each visual mesh."""
    gids, verts = [], []
    for g, v in kin.visual_meshes(m):
        try:
            v = v[ConvexHull(v).vertices]
        except QhullError:
            pass
        gids.extend([g] * len(v))
        verts.append(v)
    return np.asarray(gids, int), np.vstack(verts)


@dataclass
class Replay:
    q: np.ndarray
    v: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray
    slots: np.ndarray
    soles: np.ndarray
    low: np.ndarray
    gap: np.ndarray
    pair: np.ndarray
    witness: np.ndarray
    ground_body: np.ndarray
    samples: np.ndarray
    times: np.ndarray
    ground_point: np.ndarray
    penetrations: dict


class Geometry:
    """Recompute FK, visual floor and pair distances at frames and adaptive subframes."""
    def __init__(self, robot):
        self.robot = robot
        self.model = m = kin.load_model(robot.model_path)
        self.data = mujoco.MjData(m)
        self.gids, self.verts = visual_vertices(m)
        self.sole = sole_samples(robot)
        self.foot = np.array([m.body(n).id for n in robot.slots["foot_body_names"]])
        self.bids = np.array([m.body(n).id for n in robot.slots["body_names"]])
        self.local = robot.slots["local_pos"].astype(float)
        self.pairs = collision.CollisionPairs(m, collision.tree_pairs(m))
        self.names = [m.body(i).name for i in range(m.nbody)]
        self.visual_bodies = m.geom_bodyid[self.gids]

    def limits(self, q, v):
        m = self.model
        _, dof, addr = kin.hinges(m)
        lo, hi = kin.joint_limits(m)
        limit = np.maximum(lo[dof] - q[:, addr], q[:, addr] - hi[dof])
        speed = np.abs(v[:, dof]) - kin.velocity_limits(m)[dof]
        speed[0] = 0.
        a, low, high = kin.tendon_rows(m)
        out = q[:, addr] @ a[:, dof].T
        tendon = np.maximum(low - out, out - high)
        return {key: np.maximum(x, 0.) for key, x in zip(("limit", "velocity", "tendon"), (limit, speed, tendon))}

    def forward(self, q):
        m, d = self.model, self.data
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        rec = self.pairs.query(m, d, cutoff=.03)
        i = int(rec.dist.argmin())
        # Floor height on visual vertices, independent of the solver's floor rows and clearance.
        z = d.geom_xpos[self.gids, 2] + np.einsum("ij,ij->i", d.geom_xmat[self.gids, 6:9], self.verts)
        j = int(z.argmin())
        g = self.gids[j]
        point = d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ self.verts[j]
        # The minimum alone would hide a second simultaneous ankle or body-pair violation.
        hits = {}
        if z[j] < 0:
            below = np.flatnonzero(z < 0)
            ids = self.visual_bodies[below]
            for body in np.unique(ids):
                candidates = below[ids == body]
                k = candidates[z[candidates].argmin()]
                geom = self.gids[k]
                pos = d.geom_xpos[geom] + d.geom_xmat[geom].reshape(3, 3) @ self.verts[k]
                hits["ground", int(body)] = (-1000. * z[k], pos)
        if rec.dist[i] < 0:
            for k in np.flatnonzero(rec.dist < 0):
                hits["self", int(k)] = (-1000. * rec.dist[k], np.stack((rec.p1[k], rec.p2[k])))
        return (z[j], rec.dist[i], i, np.stack((rec.p1[i], rec.p2[i])), m.geom_bodyid[g], point, hits)

    def replay(self, path, motion, cfg):
        m, d = self.model, self.data
        q, v = read_export(path, m, motion)
        n = len(q)
        pos, rot = np.empty((n, m.nbody, 3)), np.empty((n, m.nbody, 3, 3))
        slots = np.empty_like(motion.source.targets, dtype=float)
        soles = np.empty((n, 2, 4, 3))
        checks = []
        for t, pose in enumerate(q):
            checks.append(self.forward(pose))
            pos[t], rot[t] = d.xpos, d.xmat.reshape(-1, 3, 3)
            slots[t] = kin.point_positions(pos[t], rot[t], self.bids, self.local)[0]
            soles[t] = pos[t, self.foot, None] + np.einsum("ijk,ilk->ilj", rot[t, self.foot], self.sole)
        # Include angular sweeps even if a rotating segment's endpoints return close to one another.
        extent = np.linalg.norm(np.diff(slots, axis=0), axis=2).max(1)
        dq = difference(q[:-1], q[1:]) if n > 1 else np.empty((0, m.nv))
        angle = np.abs(dq[:, 3:]).max(1)
        subdiv = substeps(extent, angle, cfg)
        dense, samples = [], []
        for t, count in enumerate(subdiv):
            samples.append(float(t))
            dense.append(checks[t])
            for i in range(1, count):
                pose = q[t].copy()
                mujoco.mj_integratePos(m, pose, dq[t], i / count)
                samples.append(t + i / count)
                dense.append(self.forward(pose))
        dense.append(checks[-1])
        samples.append(float(n - 1))
        low, gap, pair, witness, body, point, hit_rows = zip(*dense)
        penetrations = {}
        for t, hits in enumerate(hit_rows):
            for key, (depth, contact) in hits.items():
                if key not in penetrations:
                    penetrations[key] = (np.zeros(len(samples)), {})
                size, where = penetrations[key]
                size[t], where[t] = depth, contact
        low, gap, pair, witness, body, point = map(np.array, (low, gap, pair, witness, body, point))
        return Replay(q, v, pos, rot, slots, soles, low, gap, pair, witness, body, np.asarray(samples),
                      np.interp(samples, np.arange(n), motion.time), point, penetrations)
