"""Body-local branch evidence in physical time. An alert is a request for review, not a confirmed flip."""
from dataclasses import dataclass

import mujoco
import numpy as np

from .. import kin
from ..quality.evidence import unit
from ..quality.verify import CHAINS, angle
from .targets import BODIES


@dataclass
class Chain:
    xyz: np.ndarray       # (time, 3 joints, xyz) proximal -> distal in the moving parent frame
    rot: np.ndarray       # (time, 3 joints, 3, 3) orientations in the same frame

    @classmethod
    def relative(cls, xyz, rotations, origin, axes):
        return cls((xyz - origin[:, None]) @ axes, axes[:, None].transpose(0, 1, 3, 2) @ rotations)

    def arc(self):
        dist = np.linalg.norm(np.diff(self.xyz, axis=0), axis=-1)
        rad = angle(self.rot[:-1], self.rot[1:])
        return np.vstack([np.zeros(6), np.cumsum(np.column_stack((dist, rad)), axis=0)])

    def bend(self):
        # The elbow/knee plane is unobservable as the two segments become collinear.
        mid = self.xyz[:, 1] - self.xyz[:, 0]
        distal = self.xyz[:, 2] - self.xyz[:, 0]
        axis = unit(distal)
        residual = mid - np.sum(mid * axis, axis=-1, keepdims=True) * axis
        return unit(residual), np.linalg.norm(residual, axis=-1)


def body_poses(robot, q):
    """Small FK for diagnosing initial, refined and reloaded candidates at full rate."""
    m = kin.load_model(robot.model_path)
    d = mujoco.MjData(m)
    pos = np.empty((len(q), len(BODIES), 3))
    rot = np.empty(pos.shape + (3,))
    bodies = [m.body(b).id for b in BODIES]
    for i, pose in enumerate(q):
        kin.forward(m, d, pose)
        pos[i] = d.xpos[bodies]
        rot[i] = d.xmat[bodies].reshape(-1, 3, 3)
    return pos, rot


def source_chain(motion, part):
    # Never define the axes by a shoulder or hip joint that can change IK branch.
    base = 9 if part.endswith("_arm") else 0
    idx = CHAINS[part][1]
    return Chain.relative(motion.joints[:, idx], motion.frames[:, idx], motion.joints[:, base], motion.frames[:, base])


def robot_chain(pos, rot, part):
    arm = part.endswith("_arm")
    base = int(arm)
    ids = np.arange(3) * 2 + (8 if arm else 2) + int(part.startswith("right"))
    return Chain.relative(pos[:, ids], rot[:, ids], pos[:, base], rot[:, base])


def plane_angle(direction, lever, a, b, min_lever=.018):
    dot = np.sum(direction[a] * direction[b], axis=-1)
    reliable = np.minimum(lever[a], lever[b]) >= min_lever
    return np.where(reliable, np.arccos(np.clip(dot, -1., 1.)), np.nan)


def windows(hinge, source, robot, t, *, threshold=1.35):
    """Inspect many fixed-duration windows. Keep angular travel of a moving source even if its endpoint returns."""
    if len(t) < 2:
        return []
    fps = 1. / np.median(np.diff(t))
    x, y = source.arc(), robot.arc()
    direction, lever = robot.bend()
    src_direction, src_lever = source.bend()
    travel = np.vstack([np.zeros(hinge.shape[1]), np.cumsum(np.abs(np.diff(hinge, axis=0)), axis=0)])
    speeds = np.abs(np.diff(hinge, axis=0)) / np.diff(t)[:, None]
    widths = sorted({min(len(t) - 1, max(1, round(s * fps))) for s in
                     (1/30, 1/15, .1, .13333, .16667, .2, .25, 1/3, .4, .5)})
    result = []
    for w in widths:
        dt = t[w:] - t[:-w]
        delta = np.abs(hinge[w:] - hinge[:-w])
        top, second = np.sort(delta, axis=-1)[:, -2:].T[::-1]
        index = np.argmax(delta, axis=1)
        h, r = x[w:] - x[:-w], y[w:] - y[:-w]
        human_path = h[:, :3].max(1)
        human_rad = h[:, 3:].max(1)
        quiet = (human_path < .85 * dt) & (human_rad < 2.8 * dt)
        a, b = np.arange(len(dt)), np.arange(w, len(t))
        plane = plane_angle(direction, lever, a, b)
        human_plane = plane_angle(src_direction, src_lever, a, b)
        plane_flip = (plane > 1.65) & (human_plane < .65) & (r[:, 2] < .10)
        compensating = (second > .40) | (r[:, 1] > h[:, 1] + .025) | (top > 2.)
        # Separately mark rapid motion. A large net hinge excursion or a singular plane alone is not enough.
        rotation = (top >= threshold) & (top >= 5.5 * dt)
        quiet_tip = r[:, 2] < .9 * dt
        suspicious = quiet & quiet_tip & ((rotation & compensating) | (plane_flip & (top > .85)))
        for i in np.flatnonzero(rotation | suspicious):
            j, k = i+w, index[i]
            peak = i + int(speeds[i:j, k].argmax()) + 1
            result.append(dict(start=int(i), stop=int(j), peak=int(peak), joint=int(k), duration_s=dt[i],
                               excursion=top[i], travel=travel[j, k]-travel[i, k], second=second[i],
                               max_speed=speeds[peak-1, k], source_path_m=human_path[i], source_rad=human_rad[i],
                               source_tip_m=h[i, 2], robot_tip_m=r[i, 2], robot_mid_m=r[i, 1],
                               plane=plane[i], source_plane=human_plane[i], min_lever_m=lever[i:j+1].min(),
                               source_min_lever_m=src_lever[i:j+1].min(), plane_flip=bool(plane_flip[i]),
                               reason=("local" if suspicious[i] else "active_source" if not quiet[i] else
                                       "moving_tip" if not quiet_tip[i] else "unconfirmed")))
    return result


def suppress(rows, fps):
    """One representative per temporal cluster and chain, prioritizing locally corroborated windows."""
    chosen = []
    for item in sorted(rows, key=lambda x: (x["reason"] == "local", x["excursion"], x["max_speed"]), reverse=True):
        if not any(min(item["stop"], r["stop"]) - max(item["start"], r["start"]) > 0
                   or abs(r["peak"] - item["peak"]) < .1 * fps for r in chosen):
            chosen.append(item)
    return sorted(chosen, key=lambda x: x["start"])


def inspect(motion, robot, q, *, poses=None):
    pos, rot = body_poses(robot, q) if poses is None else poses
    rows = []
    m = kin.load_model(robot.model_path)
    for part, (joints, _) in CHAINS.items():
        if part == "waist":
            continue
        human = source_chain(motion, part)
        actual = robot_chain(pos, rot, part)
        signals = windows(q[:, np.asarray(joints)+7], human, actual, motion.time)
        for row in suppress(signals, motion.source.fps):
            rows.append(dict(**row, part=part, name=m.joint(joints[row["joint"]]+1).name))
    return sorted(rows, key=lambda x: x["peak"])
