"""Rules fixed on human evidence before comparing candidates. All times use the playback clock."""
import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .replay import CORNERS, SIDES, source_soles


@dataclass(frozen=True)
class Policy:
    version: str = "g1-flat-2"
    step_m: float = .045
    step_rad: float = .20
    min_substeps: int = 4
    max_substeps: int = 8
    ground_mm: float = 1.
    collision_mm: float = 2.
    limit_rad: float = 2e-6
    speed_tol: float = 8e-5
    branch_rad: float = 1.5
    branch_rate: float = 7.
    source_rate: float = 2.8
    quiet_m_s: float = .18
    endpoint_mm: float = 175.
    endpoint_seconds: float = .15
    jitter_rad_s2: float = 38.
    support_enter: float = .016
    support_exit: float = .030
    support_s: float = .13
    stationary_speed: float = .09
    slide_speed: float = .18
    float_mm: float = 36.
    slide_cm: float = 4.
    peak_min: float = .115
    peak_ratio: float = .70
    peak_s: float = .17
    order_m: float = .035
    touch_m: float = .065
    lost_m: float = .07

    def __post_init__(self):
        if not (0 < self.min_substeps <= self.max_substeps and self.step_m > 0 and self.step_rad > 0):
            raise ValueError("invalid replay resolution")
        if any(n & (n - 1) for n in (self.min_substeps, self.max_substeps)):
            raise ValueError("substep counts must be powers of two so earlier samples cannot vanish")

    @property
    def fingerprint(self):
        raw = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()


def spans(mask, gap=0, min_len=1):
    """Inclusive intervals, merging alarms with at most gap intervening frames."""
    ids = np.flatnonzero(mask)
    if len(ids):
        for part in np.split(ids, np.flatnonzero(np.diff(ids) > 1 + gap) + 1):
            if len(part) >= min_len:
                yield int(part[0]), int(part[-1])


def derivative(x, time):
    return np.gradient(x, time, axis=0) if len(time) > 1 else np.zeros_like(x)


def smooth(x, fps, seconds=.04):
    return gaussian_filter1d(x, seconds * fps, axis=0, mode="nearest")


def confidence(on, off):
    """Hysteresis with separate entry and exit conditions."""
    state = False
    out = []
    for start, stop in zip(on, off):
        state = bool((state or start) and not stop)
        out.append(state)
    return np.asarray(out, bool)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def chest_axes(shoulders, hip):
    y = unit(shoulders[:, 0] - shoulders[:, 1])
    x = unit(np.cross(y, shoulders.mean(1) - hip))
    return np.stack([x, y, np.cross(x, y)], axis=-1)


@dataclass(frozen=True)
class Support:
    foot: int
    corner: int
    start: int
    stop: int
    mode: str
    confidence: float

    @property
    def part(self):
        return f"{SIDES[self.foot]}_{CORNERS[self.corner]}"


def support_events(points, stamps, cfg):
    """Use the human only. A pivot can support one corner while the others leave or slide."""
    if len(stamps) < 2:
        return [], np.zeros(points.shape[:-1])
    fps = 1 / np.median(np.diff(stamps))
    v = derivative(smooth(points, fps), stamps)
    speed = np.linalg.norm(v[..., :2], axis=-1)
    strength = np.zeros_like(speed)
    contacts = []
    for f, j in np.ndindex(points.shape[1:3]):
        h = points[:, f, j, 2]
        vz = np.abs(v[:, f, j, 2])
        active = confidence((h < cfg.support_enter) & (h > -.03) & (vz < .16),
                            (h > cfg.support_exit) | (h < -.045) | (vz > .34))
        for a, b in spans(active, min_len=max(2, round(cfg.support_s * fps))):
            xy = points[a:b + 1, f, j, :2]
            net = np.linalg.norm(xy[-1] - xy[0])
            s = np.median(speed[a:b + 1, f, j])
            if s < cfg.stationary_speed and net < .04:
                mode, w = "stance", .95
            elif s > cfg.slide_speed and net > .035:
                mode, w = "slide", .8
            else:
                mode, w = "uncertain", .45
            contacts.append(Support(f, j, a, b, mode, w))
            ramp = np.minimum(np.arange(b - a + 1) + 1, np.arange(b - a, -1, -1))
            strength[a:b + 1, f, j] = w * np.clip(ramp / max(1., fps * .08), 0., 1.)
    return contacts, strength


@dataclass(frozen=True)
class Peak:
    kind: str
    frame: int
    start: int
    stop: int
    value: float


def phase_curves(sole, pelvis, shoulders, wrists, time):
    """Measures from calibrated points. Foot lift relative to both ground and pelvis exposes root-only fixes."""
    bottom = sole[..., 2].min(2)
    curves = {}
    for i, side in enumerate(SIDES):
        curves[side + "_lift"] = bottom[:, i]
        curves[side + "_relative_lift"] = bottom[:, i] - pelvis[:, 2]
        curves[side + "_hand"] = wrists[:, i, 2] - shoulders[:, i, 2]
        curves[side + "_reach"] = np.linalg.norm(wrists[:, i] - shoulders[:, i], axis=1)
        curves[side + "_hand_speed"] = np.linalg.norm(derivative(wrists[:, i], time), axis=1)
    curves["squat"] = -pelvis[:, 2]
    y = shoulders[:, 0] - shoulders[:, 1]
    curves["turn"] = np.unwrap(np.arctan2(-y[:, 0], y[:, 1]))
    return curves


def extract_peaks(curves, fps, cfg):
    events = []
    for name, values in curves.items():
        x = smooth(values, fps)
        if name == "turn":
            excursion = np.abs(x - x[0])
            k = int(excursion.argmax())
            if excursion[k] > np.pi / 2:
                events.append(Peak(name, k, 0, k, float(excursion[k])))
            continue
        floor = 1.2 if name.endswith("speed") else cfg.peak_min
        idx, props = find_peaks(x, distance=max(1, int(.30 * fps)), prominence=floor, width=max(1, .065 * fps))
        for j, k in enumerate(idx):
            a, b = int(props["left_bases"][j]), int(props["right_bases"][j])
            events.append(Peak(name, int(k), a, b, float(props["prominences"][j])))
    return events


def forearm_depth(shoulders, elbows, wrists, hip):
    """Signed left minus right depth at the closest projected crossing in the chest plane."""
    axes = chest_axes(shoulders, hip)
    # Project forearm centre lines onto the chest YZ plane and find their closest interior points.
    fractions = np.linspace(.12, .95, 11)
    lines = elbows[:, :, None] + (wrists - elbows)[:, :, None] * fractions[None, None, :, None]
    local = (lines - shoulders.mean(1)[:, None, None]) @ axes[:, None]
    delta = local[:, 0, :, None] - local[:, 1, None]
    gap = np.linalg.norm(delta[..., 1:], axis=-1)
    a, b = np.unravel_index(gap.reshape(len(gap), -1).argmin(1), gap.shape[1:])
    t = np.arange(len(gap))
    return delta[t, a, b, 0], gap[t, a, b], fractions[a], fractions[b]


def pair_distances(slots, robot):
    """Distances between named, non-adjacent surface patches. Slot IDs stay fixed across frames and methods."""
    names = robot.slots["body_names"]
    parts = robot.slots["part_names"][robot.slots["part_ids"]]
    hands = [np.flatnonzero(names == side + "_wrist_yaw_link") for side in SIDES]
    pairs = {"hands": hands}
    for i, side in enumerate(SIDES):
        for name in ("head", "torso"):
            other = np.flatnonzero((parts == name) & (names == "torso_link"))
            if len(other):
                pairs[f"{side}_{name}"] = [hands[i], other]
        other = np.flatnonzero(parts == SIDES[1 - i] + "ForeArm")
        pairs[side + "_opposite_arm"] = [hands[i], other]
    result = {}
    for part, (a, b) in pairs.items():
        d = np.linalg.norm(slots[:, a, None] - slots[:, None, b], axis=-1)
        i, j = np.unravel_index(d.reshape(len(d), -1).argmin(1), (len(a), len(b)))
        result[part] = (d[np.arange(len(d)), i, j], a[i], b[j])
    return result


class Evidence:
    def __init__(self, motion, robot, cfg):
        self.motion, self.cfg = motion, cfg
        x, fps = motion.joints, motion.source.fps
        self.soles = source_soles(motion, robot)
        meta = motion.meta
        self.flat = meta["record"].get("scene") == "flat"
        self.known = self.flat and bool(meta["floor"]["n_stance_frames"])
        self.contacts, self.confidence = support_events(self.soles, motion.time, cfg)
        if not self.known:
            self.contacts, self.confidence = [], np.zeros_like(self.confidence)
        self.curves = phase_curves(self.soles, x[:, 1:3].mean(1), x[:, 16:18], x[:, 20:22], motion.time)
        self.peaks = [p for p in extract_peaks(self.curves, fps, cfg)
                      if self.known or not p.kind.endswith(("_lift", "squat"))]
        self.depth, near, self.l_frac, self.r_frac = forearm_depth(x[:, 16:18], x[:, 18:20], x[:, 20:22],
                                                                  x[:, 1:3].mean(1))
        self.order = []
        for sign in (-1, 1):
            confident = (near < .065) & (sign * self.depth > cfg.order_m) & (sign * self.depth < .24)
            # Exclude sign changes and swaps near the boundaries.
            self.order.extend((a + 1, b - 1, sign) for a, b in spans(confident, min_len=max(5, round(.20 * fps))))
        self.pairs = pair_distances(motion.source.targets, robot)
        self.touch = []
        for part, (dist, _, _) in self.pairs.items():
            on = confidence(dist < cfg.touch_m, dist > cfg.touch_m + .025)
            self.touch.extend((a, b, part) for a, b in spans(on, min_len=max(3, round(.13 * fps))))
