"""BVH with file-defined channel order and configurable world axes, scale and rest binding."""
import re

import numpy as np
from scipy.spatial.transform import Rotation

from .. import _core
from ..quality.source import JOINTS
from .arrays import arrays, calibration
from .config import UNITS, positive
from .geometry import Capture, clock, joint_indices, numeric


def header(f):
    """Handle extra joints, namespaces and braces on either line. Preserve full joint names."""
    lines = []
    for line in f:
        if line.strip() == "MOTION":
            break
        lines.append(line)
    else:
        raise ValueError("missing BVH MOTION section")
    tokens = iter(re.findall(r"[{}]|[^{}\s]+", "\n".join(lines)))
    names, parents, offsets, channels = [], [], [], []

    def expect(word):
        if next(tokens, None) != word:
            raise ValueError(f"invalid BVH hierarchy, expected {word}")

    def node(parent):
        name = next(tokens)
        idx = len(names)
        names.append(name)
        parents.append(parent)
        expect("{")
        expect("OFFSET")
        offsets.append([float(next(tokens)) for _ in range(3)])
        expect("CHANNELS")
        count = int(next(tokens))
        if not 0 <= count <= 6:
            raise ValueError(f"invalid channel count for {name}")
        ch = [next(tokens) for _ in range(count)]
        valid = {k+s for k in "XYZ" for s in ("position", "rotation")}
        if set(ch)-valid or len(set(ch)) != len(ch):
            raise ValueError(f"invalid or duplicate channels on {name}")
        if any(v.endswith("position") and any(u.endswith("rotation") for u in ch[:i]) for i, v in enumerate(ch)):
            raise ValueError("BVH local translations must precede rotations")
        channels.append(ch)
        while True:
            token = next(tokens)
            if token == "}":
                return
            if token == "JOINT":
                node(idx)
            elif token == "End":
                expect("Site")
                expect("{")
                expect("OFFSET")
                for _ in range(3):
                    float(next(tokens))
                expect("}")
            else:
                raise ValueError(f"unexpected BVH token {token!r} in {name}")

    expect("HIERARCHY")
    expect("ROOT")
    try:
        node(-1)
        if next(tokens, None) is not None:
            raise ValueError("expected one BVH root")
        lines = (line.strip() for line in f if line.strip())
        count = re.fullmatch(r"Frames\s*:\s*(\d+)", next(lines))
        step = re.fullmatch(r"Frame\s+Time\s*:\s*(\S+)", next(lines))
    except (StopIteration, RecursionError):
        raise ValueError("incomplete or excessively nested BVH hierarchy or clock") from None
    if not count or not step:
        raise ValueError("expected BVH Frames and Frame Time")
    return (names, parents, numeric(offsets, "offsets"), channels, int(count[1]),
            positive(float(step[1]), "BVH Frame Time"))


def load_bvh(adapter, record, output_fps):
    c = adapter.config
    with adapter.path.open(encoding="utf-8-sig") as f:
        names, parents, offsets, channels, n, step = header(f)
        width = sum(map(len, channels))
        data = _core.bvh_rows(f.read(), width, False)
    if data is None or len(data) != n or not np.isfinite(data).all():
        raise ValueError(f"invalid BVH motion rows, expected {n} frames of {width} finite channels")
    measured = 1. / step
    fps = c.get("fps", measured)
    if not np.isclose(fps, measured, atol=0., rtol=1.e-4):
        raise ValueError("configured fps conflicts with BVH Frame Time")
    span, tau, meta = clock(n, record, fps, None, output_fps)
    mapped = joint_indices(names, len(names), c.get("joints", {}))
    meta.update(frame_time=step, channels=channels)
    unit = UNITS[c["units"]]
    data = data[span]
    pos = np.broadcast_to(offsets * unit, (len(data), *offsets.shape)).copy()
    rot = np.tile(np.eye(3), (len(data), len(names), 1, 1))
    col = 0
    for j, ch in enumerate(channels):
        a = data[:, col:col+len(ch)].astype(float)
        col += len(ch)
        directions = [i for i, key in enumerate(ch) if key.endswith("rotation")]
        if directions:
            order = "".join(ch[i][0] for i in directions)
            if not c.get("intrinsic", True):
                order = order.lower()
            angles = a[:, directions]
            rot[:, j] = Rotation.from_euler(order, angles, degrees=c.get("degrees", True)).as_matrix()
        elif j in mapped and mapped.index(j) not in (10, 11, 15):
            raise ValueError(f"missing BVH rotations for {JOINTS[mapped.index(j)]}")
        for i, key in enumerate(ch):
            if key.endswith("position"):
                k = "XYZ".index(key[0])
                offset = 0. if c.get("translation", "replace") == "replace" else unit * offsets[j, k]
                pos[:, j, k] = a[:, i]*unit + offset
    with arrays(adapter) as fields:
        rot, bind = calibration(fields, rot, True)
    height = c.get("height_m")
    if height is None and c["binding"] == "lafan":
        height = unit * sum(np.linalg.norm(offsets[mapped[i]]) for i in (4, 7, 3, 6, 9, 12, 15)) + .225
    return Capture(pos, rot, meta, tau, mapped, parents, True, True, height, bind, names)
