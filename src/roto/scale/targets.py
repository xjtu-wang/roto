"""Three spatial mappings for the same measured motion. No solve, fitted robot pose or error enters the mapping."""
from dataclasses import dataclass, replace

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .. import kin
from ..quality.evidence import unit
from ..quality.replay import SIDES, sole_samples
from ..quality.source import AXES, Motion, _lafan_axes, estimate_support_floor

SCALES = ("native", "team", "r3")
KEYS = (20, 21, 7, 8)  # left and right wrist yaw, left and right ankle roll
BODIES = ("pelvis", "torso_link", *[f"{s}_{b}_link" for b in ("hip_pitch", "knee", "ankle_roll",
                                                             "shoulder_roll", "elbow", "wrist_yaw") for s in SIDES])
JOINT_IDS = (0, 9, 1, 2, 4, 5, 7, 8, 16, 17, 18, 19, 20, 21)
LENGTHS = (.184500, .184281)
REACH = (.125399, .363754)


def segment_id(name):
    if name in ("pelvis", "waist_yaw_link"):
        return 0
    if name == "torso_link":
        return 9
    side, part = name.split("_")[:2]
    return dict(hip=1, knee=4, ankle=7, shoulder=16, elbow=18, wrist=20)[part] + SIDES.index(side)


def project_so3(x):
    u, _, vt = np.linalg.svd(x)
    u[..., :, -1] *= np.linalg.det(u @ vt)[..., None]
    return u @ vt


def retarget_arms(shoulder, human_shoulder, elbow, wrist):
    """Rebuild the two G1 segments and only then clamp the shoulder-to-wrist distance."""
    a, b = elbow - human_shoulder, wrist - elbow
    if np.any(np.minimum(np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)) < 1e-6):
        raise ValueError("degenerate human arm")
    first, second = LENGTHS[0] * unit(a), LENGTHS[1] * unit(b)
    arm = first + second
    radius = np.linalg.norm(arm, axis=-1, keepdims=True)
    return shoulder + first, shoulder + np.clip(radius, *REACH) * unit(arm), radius[..., 0]


def bind_points(robot):
    m = kin.load_model(robot.model_path)
    d = mujoco.MjData(m)
    kin.forward(m, d, robot.bind_qpos)
    return {m.body(i).name: p.copy() for i, p in enumerate(d.xpos)}


def rotation_targets(motion, robot):
    """A proper orthonormal fit of each patch to the G1 local frames, with anatomical pelvis and chest axes."""
    rest = _lafan_axes()[0] if motion.meta["binding"] != "smplx-segments" else AXES
    if motion.meta["binding"] == "world-segments":
        rest = np.eye(3)  # already calibrated on input
    slots, source = robot.slots, motion.source
    result = []
    for key, name in zip(JOINT_IDS, BODIES):
        mask = slots["body_names"] == name
        if key in (0, 9):
            result.append(motion.frames[:, key] @ rest.T)
            continue
        if key in (18, 19):
            # The G1 patch set has no right elbow samples. Use the measured forearm frame on both sides,
            # and track the elbow through its direction and origin, never an uncalibrated elbow rotation.
            result.append(motion.frames[:, key])
            continue
        # Fit both coordinates and normals. Coordinates are centred so translations cannot affect the fit.
        local = slots["local_pos"][mask].astype(float)
        target = source.targets[:, mask]
        cross = (target - target.mean(1, keepdims=True)).transpose(0, 2, 1) @ (local - local.mean(0))
        cross += .0036 * source.normal_targets[:, mask].transpose(0, 2, 1) @ slots["local_normals"][mask]
        result.append(project_so3(cross))
    return np.stack(result, axis=1)


@dataclass
class Mapping:
    name: str
    motion: Motion
    xyz: np.ndarray  # 22 anatomical indices, 0 is the G1 floating base
    rot: np.ndarray  # 14 G1 body rotations
    info: dict

    @property
    def ends(self):
        return self.xyz[:, KEYS]

    def filtered_rotations(self, sigma_s=.05):
        return project_so3(gaussian_filter1d(self.rot, sigma_s * self.motion.source.fps, axis=0, mode="nearest"))


def construct(motion, robot):
    """Keep native skin offsets and normals. Change only the spatial anchors of each patch.

    The recording's first mid-hip XY stays at the same world coordinate for all three mappings. The Z origin is
    the calibrated source floor. An ankle-height correction is one constant per clip shared by feet and base.
    """
    p, scale = motion.joints, motion.meta["scale"]
    human = p / scale
    x = bind_points(robot)
    slots = robot.slots["body_names"]
    parts = np.asarray([segment_id(b) for b in slots])
    rot = rotation_targets(motion, robot)
    pelvis, chest, foot = rot[:, 0], rot[:, 1], rot[:, 6:8]
    hips = np.stack([x[s + "_hip_pitch_link"] for s in SIDES])
    sh = np.stack([x[s + "_shoulder_roll_link"] for s in SIDES])
    waist = x["torso_link"]
    knee = np.stack([x[s + "_knee_link"] for s in SIDES])
    ankle = np.stack([x[s + "_ankle_roll_link"] for s in SIDES])
    sole_offset = np.einsum("tbij,bkj->tbki", foot, sole_samples(robot))
    leg_g1 = np.mean(np.linalg.norm(knee - hips, axis=-1) + np.linalg.norm(ankle - knee, axis=-1))
    leg = np.median(np.linalg.norm(human[:, 4:6] - human[:, 1:3], axis=-1)
                    + np.linalg.norm(human[:, 7:9] - human[:, 4:6], axis=-1))
    if not np.isfinite(leg) or leg < .1:
        raise ValueError("degenerate human leg")
    origin = p[0, 1:3].mean(0)
    origin[2] = 0.
    # For native slots, base and torso are already bound at the mid-hips and shoulders in the segment adapters.
    base = p[:, 1:3].mean(1) - pelvis @ hips.mean(0)
    native_xyz = p.copy()
    native_xyz[:, 0] = base
    common = dict(human_leg_m=leg, g1_leg_m=leg_g1, origin=origin, native_scale=scale)
    result = {"native": Mapping("native", motion, native_xyz, rot, dict(common, scale=scale, ankle_shift_m=0.))}
    for name, ratio in (("team", .77), ("r3", leg_g1 / leg)):
        y = origin + (human - origin / scale) * ratio
        bottom = y[:, 7:9, 2] + sole_offset[..., 2].min(2)
        z0, stance = estimate_support_floor(bottom, motion.source.fps)
        y[..., 2] -= z0
        # Match the anatomical mid-hip to the G1 hip pitch midpoint, including its rotated offset from the base.
        y[:, 0] = y[:, 1:3].mean(1) - pelvis @ hips.mean(0)
        info = dict(common, scale=ratio, ankle_shift_m=-z0, support=stance,
                    base_correction_m=np.median(y[:, 0] - origin - ratio * (human[:, 0] - origin / scale), axis=0))
        hs, he, hw = human[:, 16:18], human[:, 18:20], human[:, 20:22]
        if name == "team":
            y[:, 16:18] = y[:, :1] + .77 * (hs - human[:, :1])
            y[:, 18:20] = y[:, 16:18] + .66 * (he - hs)
            y[:, 20:22] = y[:, 16:18] + .66 * (hw - hs)
        else:
            waist_target = y[:, 0] + pelvis @ waist
            y[:, 16:18] = waist_target[:, None] + np.einsum("tij,kj->tki", chest, sh - waist)
            y[:, 18:20], y[:, 20:22], radius = retarget_arms(y[:, 16:18], hs, he, hw)
            info.update(clamped_low=int((radius < REACH[0]).sum()), clamped_high=int((radius > REACH[1]).sum()))
        # Map the torso from its shoulder centre, avoiding a second application of the G1 waist offset.
        delta = y - p
        delta[:, 0] = y[:, 0] - base
        delta[:, 9] = delta[:, 16:18].mean(1)
        source = replace(motion.source, targets=motion.source.targets + delta[:, parts],
                         toe=motion.source.toe + delta[:, 10:12], heel=motion.source.heel + delta[:, 7:9])
        # The original joints and frames remain available as the common evidence for all three solves.
        result[name] = Mapping(name, replace(motion, source=source), y, rot, info)
    return result


def without_base_offset(motion, robot, team):
    """Counterfactual only. Remove the pelvis-reference correction from the entire upper-body target.

    Preserve the floor term, lower body, pose, normals and the original team arm vectors.
    """
    if team.name != "team":
        raise ValueError("the shoulder ablation starts from the team scale")
    p = motion.joints / motion.meta["scale"]
    y = team.xyz.copy()
    correction = y[:, 0] - (y[:, 7] - .77 * (p[:, 7] - p[:, 0]))
    y[:, 16:22] -= correction[:, None]
    y[:, 9] -= correction
    parts = np.array([segment_id(b) for b in robot.slots["body_names"]])
    source = team.motion.source
    targets = source.targets.copy()
    targets[:, (parts == 9) | (parts >= 16)] -= correction[:, None]
    return Mapping("offset", replace(team.motion, source=replace(source, targets=targets)), y, team.rot,
                   dict(team.info, removed=np.median(correction, axis=0)))
