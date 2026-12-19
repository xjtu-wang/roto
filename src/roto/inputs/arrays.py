"""Numeric NPZ arrays, field aliases, and optional static skeletons."""
from contextlib import ExitStack, contextmanager

import numpy as np

from ..quality.source import JOINTS
from .config import SKELETON, UNITS, VERSION, positive, scalar
from .geometry import Capture, clock, joint_indices, matrices, numeric, rotations


class Fields:
    def __init__(self, config, motion, skeleton):
        self.motion = motion
        self.skeleton = skeleton
        self.config = config
        self.aliases = config.get("fields", {})
        self.inline = config.get("skeleton", {})
        self.used = set()
        self.sources = {}

    def get(self, name, default=None, *, required=False):
        key = self.aliases.get(name, name if default is None else default)
        self.used.add(name)
        containers = [self.motion] if self.motion is not None else []
        if name in SKELETON:
            if self.skeleton is not None:
                containers.append(self.skeleton)
            if name in self.inline:
                if name in self.aliases or any(key in z for z in containers):
                    raise ValueError(f"ambiguous {name}: configure one source for the static array")
                return self.inline[name]
        locations = [z for z in containers if key in z]
        if len(locations) > 1:
            raise ValueError(f"duplicate {key!r} in motion and skeleton")
        if locations:
            if key in self.sources and self.sources[key] != name:
                raise ValueError(f"{key!r} is already used by {self.sources[key]}")
            self.sources[key] = name
            return locations[0][key]
        if required or name in self.aliases:
            hint = " — positions alone do not specify limb twist and wrist orientation" if name == "rotations" else ""
            raise ValueError(f"missing {name} (expected NPZ field {key!r}){hint}")
        return None

    def check(self):
        unused = (self.aliases.keys() | (self.inline.keys() - {"file"})) - self.used
        if unused:
            raise ValueError("unused input fields: "+", ".join(sorted(unused)))

    def clock(self, n, record, output_fps):
        rate = self.get("fps", "mocap_frame_rate" if self.config["format"] != "npz" else "fps")
        fps = self.config.get("fps")
        if rate is not None:
            value = positive(scalar(rate, "fps"), "fps")
            if fps is not None and not np.isclose(fps, value, atol=0, rtol=1.e-4):
                raise ValueError("configured fps conflicts with the recording")
            if fps is None:
                fps = value
        t = self.get("time")
        if t is not None:
            t = numeric(t, "time") * {"s": 1., "ms": .001}[self.config.get("time_unit", "s")]
        elif "time_unit" in self.config:
            raise ValueError("time_unit requires a timestamp field")
        return clock(n, record, fps, t, output_fps)


@contextmanager
def arrays(adapter):
    with ExitStack() as stack:
        def open_npz(path):
            a = np.load(path, allow_pickle=False)
            if not isinstance(a, np.lib.npyio.NpzFile):
                raise ValueError(f"{path.name} must be a numeric NPZ archive")
            z = stack.enter_context(a)
            if len(z.files) != len(set(z.files)):
                raise ValueError(f"{path.name} contains duplicate array names")
            return z
        motion = open_npz(adapter.path) if adapter.config["format"] != "bvh" else None
        skeleton = open_npz(adapter.skeleton) if adapter.skeleton else None
        fields = Fields(adapter.config, motion, skeleton)
        yield fields
        fields.check()


def calibration(fields, frames, local):
    """Static local joint pre-rotations precede FK. Neutral world orientations are removed after FK."""
    j = frames.shape[1]
    pre = fields.get("pre_rotations")
    if pre is not None:
        if not local or np.shape(pre) != (j, 3, 3):
            raise ValueError("pre_rotations require local angles and shape (joints,3,3)")
        frames = matrices(pre, "pre_rotations") @ frames
    rest = fields.config["binding"] == "rest"
    bind = fields.get("bind_rotations", required=rest)
    if bind is not None:
        if not rest or np.shape(bind) != (j, 3, 3):
            raise ValueError("bind_rotations require binding=rest and shape (joints,3,3)")
        bind = matrices(bind, "bind_rotations")
    return frames, bind


def load_npz(adapter, record, output_fps):
    c = adapter.config
    unit = UNITS[c["units"]]
    with arrays(adapter) as fields:
        if adapter.standard:
            version = scalar(fields.get("motion_version", required=True), "motion_version")
            if type(version) is not int or version != VERSION:
                raise ValueError("expected motion_version=1")
        raw = fields.get("rotations", required=True)
        if raw.ndim < 3:
            raise ValueError("expected rotations with frame and joint dimensions")
        n, j = raw.shape[:2]
        span, tau, meta = fields.clock(n, record, output_fps)
        names = fields.get("joint_names", required=adapter.standard)
        indices = joint_indices(names, j, c.get("joints", {}))
        local = c["rotation"]["space"] == "local"
        r = rotations(raw[span], c["rotation"])
        r, bind = calibration(fields, r, local)
        parents = fields.get("parents")
        # Some archives contain both FK inputs and precomputed positions. An explicit
        # translation mapping selects FK, even when an unrelated "positions" key exists.
        positions = None if "translation" in fields.aliases else fields.get("positions", required=adapter.standard)
        if positions is not None:
            if positions.shape != (n, j, 3):
                raise ValueError("positions must contain world xyz of shape (frames,joints,3)")
            p = numeric(positions[span], "positions") * unit
        else:
            trans = fields.get("translation", required=True)
            offsets = numeric(fields.get("offsets", required=True), "offsets")
            if offsets.shape != (j, 3) or trans.shape != (n, 3):
                raise ValueError("FK expects offsets (joints,3) and translation (frames,3) at the root")
            if parents is None or np.shape(parents) != (j,) or list(parents).count(-1) != 1:
                raise ValueError("FK requires parents with a single root at -1")
            p = np.broadcast_to(offsets * unit, (len(r), j, 3)).copy()
            p[:, list(parents).index(-1)] = numeric(trans[span], "translation") * unit
        h = fields.get("height_m")
        height = c.get("height_m")
        if h is not None:
            value = positive(scalar(h, "height_m"), "height_m")
            if height and not np.isclose(height, value):
                raise ValueError("configured height_m conflicts with recording")
            height = value
        return Capture(p, r, meta, tau, indices, None if parents is None else np.asarray(parents).tolist(),
                       positions is None, local, height, bind, None if names is None else np.asarray(names).tolist())


def save_motion(path, positions, rotations_world, *, fps=None, time=None, height_m=None, joint_names=JOINTS):
    """Write a portable, unscaled human clip for `roto --dataset motion`, including for new binary readers.

    Metres, world positions, +X forward, +Y left, +Z up. At a neutral facing-forward T-pose the
    world rotations of all segments are identity. Supply fps or absolute timestamps in seconds.
    """
    p = numeric(positions, "positions")
    r = matrices(rotations_world, "rotations")
    if p.ndim != 3 or p.shape[-1] != 3 or r.shape != (*p.shape, 3):
        raise ValueError("expected world positions (T,J,3) and rotations (T,J,3,3)")
    names = np.asarray(joint_names)
    joint_indices(names, p.shape[1], {})
    clock(len(p), {}, fps, time, 120)
    extra = {}
    if height_m is not None:
        extra["height_m"] = positive(height_m, "height_m")
    if fps is not None:
        extra["fps"] = positive(fps, "fps")
    if time is not None:
        extra["time"] = numeric(time, "time")
    with open(path, "xb") as f:
        np.savez_compressed(f, motion_version=VERSION, positions=p, rotations=r, joint_names=names, **extra)
