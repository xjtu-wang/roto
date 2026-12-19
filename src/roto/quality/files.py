"""Strict JSON and replay-compatible files written by the study."""
import json
import os
from pathlib import Path

import numpy as np

from .. import kin
from ..retarget.clip import write_npz
from .trajectory import canonical, velocities


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".tmp{os.getpid()}")
    temp.write_text(json.dumps(clean(value), ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def load(path):
    return json.loads(Path(path).read_text())


def export(path, q, motion, robot, info, *, frozen=None):
    """Recompute velocity after quantization, keeping the original five ROTO fields."""
    m = kin.load_model(robot.model_path)
    name = motion.meta["record"]["id"]
    p = canonical(q).astype(np.float32)
    if frozen is not None:
        old, left, right = frozen
        with np.load(old, allow_pickle=False) as archive:
            previous = archive["qpos"]
        p[:left] = previous[:left]
        p[right + 1:] = previous[right + 1:]
    write_npz(path, qpos=p, fps=np.float64(motion.source.fps), stem=name, time=motion.time,
              qvel=velocities(p.astype(float), motion.time), source_frame=motion.source_frame,
              joint_names=np.asarray([m.joint(j).name for j in range(m.njnt)]),
              info=json.dumps(clean(info), allow_nan=False))
