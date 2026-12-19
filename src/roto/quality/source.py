"""Time-aligned human evidence and frozen G1 slot targets for flat-floor comparisons.

BVH uses local intrinsic rotations in channel order, cm, Y up. AMASS stage II uses the SMPL-X joint regressor,
axis angles in radians and world translations in m, Z up. No mesh reconstruction or pickle loading is required.
"""
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .. import kin
from ..datasets import soma, timing
from ..retarget import Robot, Source
from ..retarget.clip import write_npz

# 22 body joints, SMPL-X order. Same indices for the two BVH skeletons after remapping.
JOINTS = ("pelvis", "L_hip", "R_hip", "spine1", "L_knee", "R_knee", "spine2", "L_ankle", "R_ankle",
          "chest", "L_toe", "R_toe", "neck", "L_collar", "R_collar", "head", "L_shoulder", "R_shoulder",
          "L_elbow", "R_elbow", "L_wrist", "R_wrist")
PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
LAFAN = ("Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1", "LeftFoot", "RightFoot",
         "Spine2", "LeftToe", "RightToe", "Neck", "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
         "LeftForeArm", "RightForeArm", "LeftHand", "RightHand")
BONES = ("Hips", "LeftLeg", "RightLeg", "Spine1", "LeftShin", "RightShin", "Spine2", "LeftFoot", "RightFoot",
         "Chest", "LeftToeBase", "RightToeBase", "Neck1", *LAFAN[13:])
AXES = np.eye(3)[[2, 0, 1]]
FPS = timing.OUTPUT_FPS


@dataclass
class Motion:
    """Human evidence in metres at robot scale, with the exact source clock of every sample."""
    source: Source
    joints: np.ndarray             # (T,22,3), human, scaled
    frames: np.ndarray             # (T,22,3,3), human FK, bone-local to world
    source_frame: np.ndarray       # fractional frame in original recording
    meta: dict

    @property
    def time(self):
        return np.arange(len(self.joints)) / self.source.fps

    @property
    def source_time(self):
        """Absolute original timestamps, also when the source cadence is nonuniform."""
        if "timestamps_s" in self.meta:
            from ..inputs.geometry import timestamps

            return timestamps(self.meta["timestamps_s"], self.source.fps)[1]
        return self.source_frame / self.meta["raw_fps"]

    def save(self, path):
        write_npz(path, meta=json.dumps(self.meta), joints=self.joints, frames=self.frames, time=self.time,
                  source_frame=self.source_frame, source_time=self.source_time,
                  targets=self.source.targets, normals=self.source.normal_targets,
                  toe=self.source.toe, heel=self.source.heel, fps=self.source.fps,
                  joint_names=JOINTS, parents=PARENTS)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            s = Source(float(z["fps"]), z["targets"], z["normals"], z["toe"], z["heel"])
            m = cls(s, z["joints"], z["frames"], z["source_frame"], json.loads(str(z["meta"])))
            meta = m.meta
            if "timestamps_s" in meta:
                from ..inputs.geometry import timestamps

                if len(meta["timestamps_s"]) != meta["stop"] - meta["start"]:
                    raise ValueError("source clock length mismatch")
                raw, original_time = timestamps(meta["timestamps_s"], s.fps)
                raw += meta["start"]
            else:
                raw = _samples(meta["stop"] - meta["start"], meta["raw_fps"], meta["scale"],
                               meta.get("realtime_fps")) + meta["start"]
                original_time = raw / meta["raw_fps"]
            if s.fps != meta.get("realtime_fps", FPS):
                raise ValueError("invalid playback clock")
            if (not np.array_equal(z["time"], m.time) or not np.array_equal(z["joint_names"], JOINTS)
                    or not np.array_equal(z["parents"], PARENTS) or not np.array_equal(z["source_frame"], raw)
                    or not np.array_equal(z["source_time"], original_time)):
                raise ValueError("source clock or skeleton mismatch")
            if (m.joints.shape != (len(raw), len(JOINTS), 3) or m.frames.shape != (*m.joints.shape, 3)
                    or s.targets.ndim != 3 or s.targets.shape[0] != len(raw) or s.targets.shape[2] != 3
                    or s.normal_targets.shape != s.targets.shape or s.toe.shape != (len(raw), 2, 3)
                    or s.heel.shape != s.toe.shape or not all(np.isfinite(x).all() for x in
                        (m.joints, m.frames, s.targets, s.normal_targets, s.toe, s.heel))):
                raise ValueError("invalid human evidence or target shape")
            return m


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _fk(r, pos, parents):
    """Broadcast static offsets before composing transforms, in parent-before-child order."""
    rot = r.copy()
    p = np.broadcast_to(pos, r.shape[:2] + (3,)).copy()
    for i, parent in enumerate(parents):
        if parent < 0:
            continue
        p[:, i] = p[:, parent] + np.einsum("tij,tj->ti", rot[:, parent], p[:, i])
        rot[:, i] = rot[:, parent] @ rot[:, i]
    return p, rot


def _range(n, row):
    start, count = row.get("start", 0), row.get("count")
    end = n if count is None else start + count
    if not 0 <= start < end <= n:
        raise ValueError(f"invalid source interval [{start},{end}) of {n}")
    return slice(start, end)


def _samples(n, fps, scale, realtime_fps):
    if realtime_fps is None:
        return timing.source_frames(n, fps, scale)
    return timing.realtime_frames(n, fps, realtime_fps)


def _bvh(path, row, robot, rig, realtime_fps=None):
    names, parents, offsets, channels, data, step = soma.read_bvh(path)
    frame = _range(len(data), row)
    data = data[frame]
    is_soma = row["dataset"] == "boneseed"
    fps = soma.frame_rate(step) if is_soma else 1 / step
    if not is_soma and abs(fps - 30.) < .002:
        fps = 30.
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("invalid BVH sampling rate")
    indices = [names.index(n) for n in (BONES if is_soma else LAFAN)]
    # LAFAN's T pose has a hip-to-head length plus the leg, foot and crown offsets. BONES uses the rig's height.
    if is_soma:
        if frame.start != 0 or frame.stop != len(data):
            raise ValueError("the native SOMA reader takes whole BVH clips")
        if not rig:
            raise ValueError("provide the uniform BONES rig or specify an explicit alternative rig")
        clip = soma.load_clip(path, robot, rig, realtime_fps=realtime_fps)
        scale = clip.info["scale"]
    else:
        height = .01 * sum(np.linalg.norm(offsets[indices[j]]) for j in (4, 7, 3, 6, 9, 12, 15)) + .225
        scale = float(robot.soma["robot_height"]) / height
    tau = _samples(len(data), fps, scale, realtime_fps)
    pos = np.broadcast_to(.01 * offsets, (len(data), *offsets.shape)).copy()
    r = np.tile(np.eye(3), (len(data), len(names), 1, 1))
    col = 0
    for j, ch in enumerate(channels):
        a = data[:, col:col + len(ch)].astype(float)
        col += len(ch)
        rot = [i for i, c in enumerate(ch) if c.endswith("rotation")]
        if rot:
            order = "".join(ch[i][0].upper() for i in rot)
            r[:, j] = Rotation.from_euler(order, a[:, rot], degrees=True).as_matrix()
        for i, c in enumerate(ch):
            if c.endswith("position"):
                pos[:, j, "XYZ".index(c[0].upper())] = a[:, i] * .01  # position channels replace root offset
    r, pos = timing.resample(r, pos, tau)
    joints, frames = _fk(r, pos, parents)
    joints = (joints[:, indices] @ AXES.T) * scale
    frames = AXES @ frames[:, indices]
    meta = dict(raw_fps=fps, frame_time=step, raw_offsets_cm=offsets.tolist(), raw_names=names,
                raw_parents=parents, channels=channels, scale=scale, start=frame.start, stop=frame.stop)
    if realtime_fps is not None:
        meta.update(realtime_fps=realtime_fps)
    if is_soma:
        z0 = clip.info["source_floor"]["z0"] * scale
        joints[..., 2] -= z0
        meta.update(binding="soma-skin", rig_sha256=file_hash(rig), floor=clip.info["source_floor"],
                    rig_name=Path(rig).name, base_floor_m=z0)
        return Motion(clip.source, joints, frames, tau, meta)
    meta["binding"] = "lafan-segments"
    return _segments(joints, frames, tau + frame.start, meta, robot)


@lru_cache(maxsize=3)
def _regression(path):
    with np.load(path, allow_pickle=False) as z:
        if tuple(z["kintree_table"][0, 1:22]) != PARENTS[1:]:
            raise ValueError("unexpected SMPL-X kinematic tree")
        weights, verts = z["J_regressor"][:22].astype(float), z["v_template"].astype(float)
        modes = z["shapedirs"][..., :16].astype(float)
    # Regress once in rest space. Shape-specific FK then needs only 22 joints, even for long clips.
    regression = (weights @ modes.reshape(len(verts), -1)).reshape(22, 3, -1)
    return weights @ verts, regression, verts, modes, file_hash(path)


def _amass(path, row, robot, model_dir, realtime_fps=None):
    with np.load(path, allow_pickle=False) as z:
        if str(z["surface_model_type"]).lower() != "smplx":
            raise ValueError("expected an AMASS SMPL-X stageii clip")
        gender = str(z["gender"]).upper()
        if gender not in ("MALE", "FEMALE", "NEUTRAL"):
            raise ValueError("unexpected SMPL-X identity")
        fps = float(z["mocap_frame_rate"])
        betas = z["betas"].astype(float).ravel()[:16]
        frame = _range(len(z["trans"]), row)
        trans = z["trans"][frame].astype(float)
        pose = np.column_stack([z["root_orient"][frame], z["pose_body"][frame]])
    if not np.isfinite(fps) or fps <= 0 or pose.shape[1] != 66:
        raise ValueError("invalid AMASS clock or body pose")
    rest, directions, verts, modes, sha = _regression(Path(model_dir) / f"SMPLX_{gender}.npz")
    rest = rest + directions[..., :len(betas)] @ betas
    height = np.ptp(verts[:, 1] + modes[:, 1, :len(betas)] @ betas)
    scale = float(robot.soma["robot_height"] / height)
    tau = _samples(len(pose), fps, scale, realtime_fps)
    rot = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(-1, 22, 3, 3)
    rot, trans = timing.resample(rot, trans, tau)
    pos = np.tile(rest - rest[list(PARENTS)], (len(tau), 1, 1))
    pos[:, 0] = trans + rest[0]
    p, r = _fk(rot, pos, PARENTS)
    meta = dict(binding="smplx-segments", raw_fps=fps, scale=scale, identity=gender,
                model_sha256=sha, start=frame.start, stop=frame.stop)
    if realtime_fps is not None:
        meta.update(realtime_fps=realtime_fps)
    return _segments(p * scale, r, tau + frame.start, meta, robot)


def _lafan_axes():
    # Columns of the BVH joint frame at neutral, expressed in G1 axes. The ankle aims down towards the toe.
    x, y, z = np.eye(3)
    axes = np.tile(np.column_stack((z, x, y)), (22, 1, 1))
    axes[[1, 2, 4, 5]] = np.column_stack((-z, x, -y))
    a = np.arcsin(.072 / .173)
    axes[[7, 8]] = np.column_stack((np.cos(a) * x - np.sin(a) * z, np.sin(a) * x + np.cos(a) * z, -y))
    axes[[16, 18, 20]] = np.column_stack((y, -x, z))
    axes[[17, 19, 21]] = np.column_stack((-y, -x, -z))
    return axes


def _segments(p, r, tau, meta, robot):
    """Attach the G1 bind surface to the source bones. Keep all slot offsets fixed across candidates and time."""
    if meta["binding"] == "world-segments":
        relative = r
    else:
        relative = r @ (_lafan_axes().transpose(0, 2, 1) if meta["binding"] == "lafan-segments" else AXES.T)
    m = kin.load_model(robot.model_path)
    d = mujoco.MjData(m)
    kin.forward(m, d, robot.bind_qpos)
    s = robot.slots
    slots = s["body_names"]
    target = np.zeros((len(p), len(slots), 3))
    normal = np.zeros_like(target)
    # Use the midpoint of the two hip joints as the anatomical anchor on both skeletons.
    hips = np.mean([d.xpos[m.body(side + "_hip_pitch_link").id] for side in ("left", "right")], 0)
    pelvis = p[:, 1:3].mean(1) - relative[:, 0] @ hips
    shoulder = np.mean([d.xpos[m.body(side + "_shoulder_roll_link").id] for side in ("left", "right")], 0)
    for name in np.unique(slots):
        if name in ("pelvis", "waist_yaw_link"):
            center, joint, anchor = pelvis, 0, np.zeros(3)
        elif name == "torso_link":
            center, joint, anchor = p[:, 16:18].mean(1), 9, shoulder
        else:
            side, part, *_ = name.split("_")
            lr = int(side == "right")
            base, link = {"hip": (1, "hip_pitch"), "knee": (4, "knee"), "ankle": (7, "ankle_roll"),
                          "shoulder": (16, "shoulder_roll"), "elbow": (18, "elbow"), "wrist": (20, "wrist_yaw")}[part]
            joint = base + lr
            center, anchor = p[:, joint], d.xpos[m.body(f"{side}_{link}_link").id]
        sel = slots == name
        rot = relative[:, joint]
        target[:, sel] = center[:, None] + np.einsum("tij,nj->tni", rot, s["bind_world_pos"][sel] - anchor)
        normal[:, sel] = np.einsum("tij,nj->tni", rot, s["bind_world_normals"][sel])
    low = np.stack([target[:, slots == foot, 2].min(1) for foot in s["foot_body_names"]], axis=1)
    fps = meta.get("realtime_fps", FPS)
    z0, evidence = estimate_support_floor(low, fps)
    p[..., 2] -= z0
    target[..., 2] -= z0
    meta.update(base_floor_m=z0, floor=evidence)
    source = Source(fps, target, normal, p[:, 10:12].copy(), p[:, 7:9].copy())
    return Motion(source, p, r, tau, meta)


def estimate_support_floor(low, fps):
    """One constant calibration, plus a recorded drift estimate. A moving lower envelope is never subtracted."""
    speed = np.gradient(low, axis=0) * fps if len(low) > 1 else np.full_like(low, np.inf)
    level = np.percentile(low.min(1), 8)
    likely = (np.abs(speed) < .12) & (np.abs(low - level) < .025)
    t, j = np.nonzero(likely)
    if len(np.unique(t)) < max(4, round(.24 * fps)):
        return 0., dict(n_stance_frames=0, note="unknown", drift_m=None)
    z = low[t, j]
    fifth = max(1, len(z) // 5)
    drift = float(np.median(z[-fifth:]) - np.median(z[:fifth]))
    return float(np.median(z)), dict(n_stance_frames=len(np.unique(t)), note="ok", drift_m=drift)


def read(record, folder, robot: Robot, *, rig=None, smplx=None, realtime_fps=None):
    """Read a manifest entry and check original bytes before constructing any targets."""
    path = Path(folder) / record["path"]
    if file_hash(path) != record["sha256"]:
        raise ValueError("recording digest mismatch")
    if record["dataset"] in {"custom", "motion"}:
        from ..inputs.reader import read_adapter

        motion = read_adapter(record, folder, robot, realtime_fps)
    elif record["dataset"] == "amass":
        motion = _amass(path, record, robot, smplx, realtime_fps)
    elif record["dataset"] in {"boneseed", "lafan"}:
        motion = _bvh(path, record, robot, rig, realtime_fps)
    else:
        raise ValueError("unsupported source")
    motion.meta.update(record=record)
    if len(motion.source.targets) != len(motion.joints) or not np.isfinite(motion.joints).all():
        raise ValueError("invalid or mismatched human FK")
    return motion
