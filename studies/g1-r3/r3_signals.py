"""Independent evidence from the canonical G1 export and time-aligned human frames.

Orientation rates are spatial vectors in chest coordinates. Angular excursions of
the actual hinges have a different meaning and are reported separately.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from roto.quality.verify import CHAINS, angle
from roto.scale import local, long_arc, swivel
from roto.scale.targets import JOINT_IDS, project_so3

FPS = 120
MIN_HORIZON = 30
MAX_HORIZON = 240


def relative(rot):
    return rot[:, 1:2].swapaxes(-2, -1) @ rot[:, 12:14]


def change(x, n):
    return x[n:] @ x[:-n].swapaxes(-2, -1)


def velocity(x, sigma=0.):
    if sigma:
        x = project_so3(gaussian_filter1d(x, sigma * FPS, axis=0, mode="nearest"))
    delta = change(x, 1)
    return FPS * Rotation.from_matrix(delta.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 2, 3)


def fast(source, raw):
    """At least 4 rad/s at the center of a seven-step neighborhood with at least 80% net progress."""
    speed = np.linalg.norm(raw, axis=-1)
    mask = np.zeros_like(speed, dtype=bool)
    if len(raw) >= 7:
        c = np.vstack([np.zeros(2), np.cumsum(speed / FPS, axis=0)])
        path = c[7:] - c[:-7]
        mask[3:-3] = (speed[3:-3] >= 4.) & (angle(source[7:], source[:-7]) >= .8 * path)
    return mask


def event(mask, speed):
    candidates = []
    for h in range(2):
        for a, b in np.flatnonzero(np.diff(np.r_[False, mask[:, h], False])).reshape(-1, 2):
            if b - a >= 12:
                candidates.append((speed[a:b, h].sum(), a, b, h))
    return max(candidates, default=None, key=lambda item: item[0])


def hand(source_rot, actual_rot):
    """40 ms from matrix smoothing, plus a direct, unfiltered 100 ms SO(3) comparison."""
    source, actual = map(relative, (source_rot, actual_rot))
    a, b = velocity(source), velocity(actual)
    slow_a, slow_b = velocity(source, .04), velocity(actual, .04)
    speed, observed = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    h = fast(source, a)
    delta = np.rad2deg(angle(change(source, 12), change(actual, 12))) if len(a) >= 12 else np.empty(0)
    raw, smooth = np.linalg.norm(a-b, axis=-1), np.linalg.norm(slow_a-slow_b, axis=-1)
    slow = speed <= 1.
    result = dict(handRaw=raw.mean(), handRate=smooth.mean(), handIncrement=delta.mean() if delta.size else None,
                  slowRate=smooth[slow].mean() if slow.any() else None, fastCount=int(h.sum()),
                  fastMAE=raw[h].mean() if h.any() else None, fastBias=(observed-speed)[h].mean() if h.any() else None,
                  peakRatio=None, peakMs=None, peakStart=None, peakStop=None, peakHand=None)
    burst = event(h, speed)
    if burst is not None:
        _, i, j, side = burst
        ref, out = speed[i:j, side], observed[i:j, side]
        result.update(peakRatio=out.max()/ref.max(), peakMs=abs(out.argmax()-ref.argmax())*1000/FPS,
                      peakStart=i, peakStop=j, peakHand=side)
    result.update(fastAbsBias=abs(result["fastBias"]) if h.any() else None,
                  peakAbsErr=abs(1.-result["peakRatio"]) if burst is not None else None)
    rates = np.stack([np.linalg.norm(k, axis=-1) for k in (a, b, slow_a, slow_b)], axis=-1)
    arc = np.concatenate([np.zeros((1, 2, 4)), np.cumsum(rates/FPS, axis=0)])
    width = min(MAX_HORIZON, len(a))
    # Keep signed excess, negative means that even the largest excess is below the reference.
    arcs = arc[width:]-arc[:-width]
    worst = []
    for k, name in ((0, "rawHandExtra"), (2, "handExtra")):
        diff = arcs[..., k+1] - arcs[..., k]
        at, side = np.unravel_index(diff.argmax(), diff.shape)
        result[name] = diff[at, side]
        worst.append(dict(channel=name, start=at, stop=at+width, side=side, reference=arcs[at, side, k],
                          actual=arcs[at, side, k+1], extra=diff[at, side], full=width == MAX_HORIZON))
    return result, worst, dict(arc=arc, rate_mae=smooth, increment=delta, fast=h, raw_mae=raw)


def budget(motion):
    """Joint-local human travel allowances, including counter-rotating neighboring links."""
    result = np.empty((len(motion.time), 29))
    for part, (hinges, _) in CHAINS.items():
        if part == "waist":
            torso = motion.frames[:, 0].swapaxes(-1, -2) @ motion.frames[:, 9]
            result[:, hinges] = np.r_[0., np.cumsum(angle(torso[:-1], torso[1:]))][:, None]
        else:
            links = (0, 0, 1, 1, 2, 2, 2) if part.endswith("_arm") else (0, 1, 1, 1, 2, 2)
            _, result[:, hinges] = long_arc._source(local.source_chain(motion, part), links)
    if not np.isfinite(result).all() or np.any(np.diff(result, axis=0) < -1.e-10):
        raise ValueError("inconsistent cumulative angular budget")
    return result


def turns(q, allowance):
    """Maximize arc - |net| - human travel over every 250 ms to 2 s interval, without angle wrapping."""
    x = q[:, 7:]
    if x.shape != allowance.shape or not np.isfinite(x).all():
        raise ValueError("check G1 coordinates and clock")
    path = np.vstack([np.zeros(x.shape[1]), np.cumsum(np.abs(np.diff(x, axis=0)), axis=0)])
    maximum = np.full(x.shape[1], -np.inf)
    frames = np.zeros((2, x.shape[1]), int)
    columns = np.arange(x.shape[1])
    for width in range(MIN_HORIZON, min(MAX_HORIZON+1, len(x))):
        raw = path[width:] - path[:-width] - np.abs(x[width:]-x[:-width])
        extra = np.maximum(0., raw) - (allowance[width:]-allowance[:-width])
        start = extra.argmax(axis=0)
        value = extra[start, columns]
        update = value > maximum
        maximum[update] = value[update]
        frames[0, update], frames[1, update] = start[update], start[update]+width
    details = []
    for j, (a, b) in enumerate(frames.T):
        if a == b:
            continue
        details.append(dict(hinge=j, start=a, stop=b, extra=maximum[j], travel=path[b, j]-path[a, j],
                            net=x[b, j]-x[a, j], source=allowance[b, j]-allowance[a, j]))
    return details


def elbows(m, p):
    """Lateral mismatch of transported elbow offsets, defined even at a vanishing elbow lever."""
    actual = np.zeros_like(m.joints)
    actual[:, JOINT_IDS] = p
    sides = []
    for part in ("left_arm", "right_arm"):
        idx = CHAINS[part][1]
        a, la, u, lu = swivel._plane(m.joints[:, idx])
        b, lb, v, lv = swivel._plane(actual[:, idx])
        c = np.sum(a*b, axis=-1)
        valid = (np.minimum(la, lb) > .120) & (c > np.cos(np.deg2rad(30.))+1.e-12)
        carried = u - (np.sum(u*b, axis=1)/np.maximum(1.+c, 1.e-12))[:, None]*(a+b)
        d = np.linalg.norm(carried*lu[:, None]-v*lv[:, None], axis=-1)
        sides.append(np.stack([1000.*lu, 1000.*lv, np.where(valid, 1000.*d, np.nan)], axis=1))
    return np.stack(sides, axis=1)
