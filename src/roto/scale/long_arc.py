"""Long, coherent G1 hinge excursions with little corresponding source travel. Review evidence only."""
from functools import lru_cache

import numpy as np

from .. import kin, load_robot
from ..quality.evidence import unit
from ..quality.verify import CHAINS, angle, validate_g1
from .local import source_chain

# Independent of the fast 0.03–0.5 s channel. Seconds, radians and dimensionless travel fractions.
WINDOWS_S = (.6, .75, .9, 1.1, 1.35, 1.6, 2.)
MIN_NET = 1.75
MIN_EXTRA = .95
MIN_COHERENCE = .80
MIN_EFFECTIVE_S = .35


@lru_cache(maxsize=1)
def _names():
    m = kin.load_model(load_robot("unitree_g1").model_path)
    validate_g1(m)
    return tuple(m.joint(j).name for j in range(1, m.njnt))


def _sum(x):
    return np.vstack([np.zeros(x.shape[1]), np.cumsum(x, axis=0)])


def _source(chain, segments):
    """Cumulative local arc, including out-and-back turns and directions visible in positions alone.

    A wrist turn can explain a wrist hinge excursion but cannot explain a shoulder pitch. For proximal
    G1 markers that omit a subsequent yaw/roll, also consider the next measured link for that hinge.
    Take the maximum across relevant segments on each interval before integrating their activity.
    """
    arc = chain.arc()
    d = unit(np.diff(chain.xyz, axis=1))
    directions = np.arctan2(np.linalg.norm(np.cross(d[:-1], d[1:]), axis=2),
                            np.sum(d[:-1]*d[1:], axis=2))
    angles = np.diff(arc[:, 3:], axis=0)
    angles[:, :2] = np.maximum(angles[:, :2], directions)
    budget = np.maximum.accumulate(angles, axis=1)[:, segments]
    # Opposing segment turns can add at a joint. A thigh swinging back 1.15 rad while the shank
    # turns forward 1.15 rad can explain a full 2.3 rad knee bend. Only the matching articulation
    # gets this extra allowance: a rotating hand must not hide an unsupported shoulder excursion.
    relative = chain.rot[:, :-1].transpose(0, 1, 3, 2) @ chain.rot[:, 1:]
    rel_angle = angle(relative[:-1], relative[1:])
    bend = np.arctan2(np.linalg.norm(np.cross(d[:, 0], d[:, 1]), axis=1), (d[:, 0]*d[:, 1]).sum(1))
    budget[:, 3] = np.maximum.reduce([budget[:, 3], rel_angle[:, 0], np.abs(np.diff(bend))])
    budget[:, 4:] = np.maximum(budget[:, 4:], rel_angle[:, 1:])
    return arc, _sum(budget)


def _windows(hinges, source, part, t, widths):
    joints = CHAINS[part][0]
    # Shoulder roll is the arm's first marker, hip pitch the leg's. A shoulder yaw is visible at the elbow.
    segments = (0, 0, 1, 1, 2, 2, 2) if part.endswith("_arm") else (0, 1, 1, 1, 2, 2)
    arc, budget = _source(source, segments)
    dx = np.abs(np.diff(hinges, axis=0))
    speed = dx/np.diff(t)[:, None]
    travel, energy = _sum(dx), _sum(dx*speed)
    candidates = []
    for w in widths:
        net = np.abs(hinges[w:]-hinges[:-w])
        walked = travel[w:]-travel[:-w]
        spent = budget[w:]-budget[:-w]
        extra = net-spent
        # Effective duration = net² / integral(speed²). A short burst plus a long hold remains a short burst.
        effective = net**2 / np.maximum(energy[w:]-energy[:-w], 1.e-15)
        hit = ((net >= MIN_NET) & (extra >= MIN_EXTRA) & (net >= MIN_COHERENCE * walked))
        for i, k in zip(*np.nonzero(hit)):
            # Two coherent sub-threshold steps separated by a hold have a short energy duration but a
            # long moving span. Only count this extra channel on a quiet source. Padding a single brief
            # step with a long hold cannot increase the 10–90% span of the observed hinge travel.
            a, b = np.searchsorted(travel[:, k], travel[i, k]+walked[i, k]*np.array([.1, .9]))
            span = t[b] - t[a]
            if effective[i, k] < MIN_EFFECTIVE_S and (span < .5 or spent[i, k] > .65):
                continue
            candidates.append((extra[i, k], net[i, k], w, int(i), int(k), spent[i, k], effective[i, k], span))

    # Suppress nested views of the same movement on one chain. Compare the moving cores, not static padding:
    # an outward and a return crossing can have separate peaks even when their observation windows overlap.
    used = np.zeros(len(t)-1, dtype=bool)
    result = []
    def priority(row):
        # Do not let tiny differences from the moving reference frame favour a long, padded interval.
        extra, net, width = row[:3]
        return round(float(extra), 7), round(float(net), 7), -width
    for extra, net, w, i, k, spent, effective, span in sorted(candidates, key=priority, reverse=True):
        j = i+w
        distance = travel[j, k]-travel[i, k]
        core = np.searchsorted(travel[:, k], travel[i, k]+distance*np.array([.05, .95]))
        a, b = max(i, core[0]-1), min(j, core[1])
        if np.count_nonzero(used[a:b]) >= .5*(b-a):
            continue
        used[a:b] = True
        top = speed[i:j, k].max()
        peaks = np.flatnonzero(np.isclose(speed[i:j, k], top, rtol=1.e-5, atol=1.e-8))+i+1
        peak = peaks[np.argmin(np.abs(peaks-.5*(a+b+1)))]
        human = arc[j]-arc[i]
        result.append(dict(part=part, reason="long_arc", start=i, stop=j, peak=int(peak),
                           joint=k, name=_names()[joints[k]], qpos_index=joints[k]+7,
                           duration_s=float(t[j]-t[i]), effective_s=float(effective),
                           span_s=float(span), spread_only=bool(effective < MIN_EFFECTIVE_S),
                           excursion=float(net), travel=float(distance), coherence=float(net/distance),
                           second=float(np.max(np.delete(np.abs(hinges[j]-hinges[i]), k))),
                           max_speed=float(top), source_path_m=float(human[:3].max()), source_tip_m=float(human[2]),
                           source_rad=float(human[3:].max()), source_budget_rad=float(spent), extra_rad=float(extra)))
    return result


def inspect_long(human, q):
    """Inspect full-rate G1 qpos and return one lead per limb and movement, with inclusive frame indices.

    'extra_rad' is the net limited-hinge turn minus the local source angular budget for that hinge.
    'source_rad' reports the largest of all three accumulated segment rotations for context. The torso
    (arms) and pelvis (legs) are removed separately on every sample. No limited joint is unwrapped.
    """
    t = human.time
    q = np.asarray(q, dtype=float)
    fps = human.source.fps
    if (q.shape != (len(t), 36) or not np.isfinite(q).all() or not np.isfinite(fps) or fps <= 0.
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0.)):
        raise ValueError("expected a finite G1 trajectory on the source clock")
    if len(t) <= max(1, round(WINDOWS_S[0]*fps)):
        return []
    widths = sorted({min(len(t)-1, max(1, round(s*fps))) for s in WINDOWS_S})
    rows = []
    for part, (joints, _) in CHAINS.items():
        if part == "waist":
            continue
        hinges = q[:, np.asarray(joints)+7]
        if np.ptp(hinges, axis=0).max() < MIN_NET:
            continue
        rows.extend(_windows(hinges, source_chain(human, part), part, t, widths))
    return sorted(rows, key=lambda x: (x["peak"], x["part"]))
