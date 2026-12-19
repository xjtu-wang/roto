"""Conversions at the input boundary. All solver-facing timestamps are in original seconds."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ..datasets import timing
from ..quality.source import JOINTS, PARENTS, _range
from .config import positive


def numeric(x, name):
    a = np.asarray(x)
    if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return a.astype(float, copy=False)


def matrices(x, name):
    a = numeric(x, name)
    if (a.shape[-2:] != (3, 3) or not np.allclose(a.swapaxes(-1, -2) @ a, np.eye(3), atol=2.e-4, rtol=0)
            or np.any(np.linalg.det(a) <= 0)):
        raise ValueError(f"{name} must contain proper orthonormal 3x3 rotations")
    return a


def rotations(x, spec):
    a = numeric(x, "rotations")
    fmt = spec["format"]
    if fmt == "matrix":
        if a.ndim != 4:
            raise ValueError("expected rotations with shape (frames, joints, 3, 3)")
        return matrices(a, "rotations")
    width = 4 if fmt.startswith("quat_") else 3
    if a.ndim != 3 or a.shape[-1] != width:
        raise ValueError(f"expected {fmt} rotations with shape (frames, joints, {width})")
    v = a.reshape(-1, width)
    if fmt.startswith("quat_"):
        if not np.allclose(np.linalg.norm(v, axis=1), 1., atol=.01, rtol=0):
            raise ValueError("expected unit quaternions (within 1%)")
        rot = Rotation.from_quat(v, scalar_first=fmt == "quat_wxyz")
    elif fmt == "rotvec":
        rot = Rotation.from_rotvec(v, degrees=spec["degrees"])
    else:
        rot = Rotation.from_euler(spec["order"], v, degrees=spec["degrees"])
    return rot.as_matrix().reshape(*a.shape[:2], 3, 3)


def joint_indices(names, size, mapping):
    if names is not None:
        a = np.asarray(names)
        if a.shape != (size,) or a.dtype.kind not in "US":
            raise ValueError("joint_names must be a one-dimensional string array in source column order")
        names = [k.decode("utf-8") if isinstance(k, bytes) else str(k) for k in a]
    else:
        names = []
    selected = []
    for key in JOINTS:
        ref = mapping.get(key, key)
        if isinstance(ref, str):
            if names.count(ref) != 1:
                raise ValueError(f"joints.{key}: expected exactly one {ref!r}, check joint_names or give an index")
            ref = names.index(ref)
        if not 0 <= ref < size:
            raise ValueError(f"joints.{key} index outside source skeleton")
        selected.append(ref)
    if len(set(selected)) != len(selected):
        raise ValueError("each of the 22 joints must map to a distinct source joint")
    return selected


def topology(parents, size, selected):
    """Validate an arbitrary array order. Intervening twists and unselected ancestors stay in the chain."""
    a = np.asarray(parents)
    if a.shape != (size,) or a.dtype.kind not in "iu" or np.any(a < -1) or np.any(a >= size):
        raise ValueError("parents must be one valid integer parent index per joint, with -1 for the root")
    p = a.tolist()
    if p.count(-1) != 1:
        raise ValueError("expected one skeleton root with parent -1")
    order, known = [], set()
    for j in range(size):
        path = []
        while j != -1 and j not in known:
            if j in path:
                raise ValueError("cycle in parents")
            path.append(j)
            j = p[j]
        order.extend(reversed(path))
        known.update(path)
    for i, j in enumerate(selected):
        parent = p[j]
        while parent != -1 and parent not in selected:
            parent = p[parent]
        found = -1 if parent == -1 else selected.index(parent)
        if found != PARENTS[i]:
            raise ValueError(f"unexpected mapped parent of {JOINTS[i]}, check hierarchy and left/right labels")
    return order


def timestamps(times, output_fps):
    """Physical time of an irregularly sampled slice, without extending past its last observation."""
    t = numeric(times, "time")
    if t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("time must be strictly increasing with at least two samples")
    rel = t - t[0]
    duration = rel[-1]
    if (not np.isfinite(duration) or duration > (len(t)-1)
            or duration * 10000 < (len(t)-1) or np.max(np.diff(t)) > 10.):
        raise ValueError("unexpected timestamp spacing, check time_unit")
    steps = int(np.floor(duration * output_fps + 1e-9))
    seconds = np.minimum(np.arange(steps+1) / output_fps, duration)
    return np.interp(seconds, rel, np.arange(len(t))), seconds + t[0]


def clock(n, record, fps, times, output_fps):
    """Return source slice, interpolation coordinates within the slice and a replayable clock."""
    span = _range(n, record)
    meta = dict(start=span.start, stop=span.stop, realtime_fps=output_fps)
    if times is not None:
        t = numeric(times, "time")
        if t.shape != (n,) or n < 2 or np.any(np.diff(t) <= 0):
            raise ValueError("time must have one strictly increasing timestamp per source frame")
        nominal = (n - 1)/(t[-1]-t[0])
        if fps is not None and not np.allclose(np.diff(t)*fps, 1., atol=2e-3, rtol=0):
            raise ValueError("timestamps disagree with fps, supply only time for a variable clock")
        tau, _ = timestamps(t[span], output_fps)
        meta.update(raw_fps=float(nominal), timestamps_s=t[span].tolist())
    else:
        fps = positive(fps, "fps")
        if not .1 <= fps <= 10000:
            raise ValueError("implausible fps, check time units")
        tau = timing.realtime_frames(span.stop - span.start, fps, output_fps)
        meta.update(raw_fps=fps)
    if len(tau) < 4:
        raise ValueError("need at least four output samples at the playback rate")
    return span, tau, meta


@dataclass
class Capture:
    """Full source column order before mapping. Positions are already in metres."""
    points: np.ndarray
    frames: np.ndarray
    clock: dict
    tau: np.ndarray
    indices: list
    parents: list | None
    local_points: bool
    local_frames: bool
    height: float | None = None
    bind: np.ndarray | None = None
    names: list | None = None

    def world(self, offsets):
        """Interpolate the supplied representation first, then compose every source joint in tree order."""
        n, j = self.frames.shape[:2]
        if self.points.shape != (n, j, 3) or self.frames.shape != (n, j, 3, 3):
            raise ValueError("position and rotation arrays must agree on frame and joint counts")
        if self.parents is None and (self.local_points or self.local_frames):
            raise ValueError("local rotations and FK require parents")
        order = topology(self.parents, j, self.indices) if self.parents is not None else []
        points = self.points
        if offsets and not self.local_points:
            # Remove a world marker's lever arm at the measured instants. Interpolating marker
            # positions first would add a spurious displacement as the segment rotates.
            raw = self.frames
            if self.local_frames:
                raw = raw.copy()
                for k in order:
                    if self.parents[k] != -1:
                        raw[:, k] = raw[:, self.parents[k]] @ raw[:, k]
            points = points.copy()
            for k, delta in offsets.items():
                points[:, k] += raw[:, k] @ delta
        r, p = timing.resample(self.frames, points, self.tau)
        if self.local_points or self.local_frames:
            for k in order:
                parent = self.parents[k]
                if parent == -1:
                    continue
                if self.local_points:
                    p[:, k] = p[:, parent] + np.einsum("tij,tj->ti", r[:, parent], p[:, k])
                if self.local_frames:
                    r[:, k] = r[:, parent] @ r[:, k]
        if self.local_points:
            # FK offsets belong to the skeleton. A landmark shift must not move descendants.
            for k, delta in offsets.items():
                p[:, k] += r[:, k] @ delta
        return p[:, self.indices], r[:, self.indices]
