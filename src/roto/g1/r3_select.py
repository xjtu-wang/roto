"""Pairwise, same-target whole-export rollback. Any unresolved signal stays visible after selection."""
import math

import numpy as np
from scipy.ndimage import maximum_filter1d

from roto.g1.r3_signals import FPS, MAX_HORIZON, MIN_HORIZON
from roto.g1.r3_solver import trigger
from roto.quality.evidence import spans
from roto.scale import decision

# Pseudo-Huber scales are denominators in the score. They are never per-frame acceptance tests.
EXTRA = {"handRate": (.7, .45), "handIncrement": (6., .4), "elbowOffset95": (50., .4),
         "returnRad": (1.5, .45), "handExtra": (1.5, .65), "relativeA95": (25., .25)}
SIGNALS = ("returnRad", "handExtra", "twistSigned")
RADIUS = round(.075*FPS)


def score(row):
    parts = decision.loss(row)
    for key, (scale, weight) in EXTRA.items():
        value = row.get(key)
        if value is not None:
            parts[key] = weight*(math.hypot(1., max(0., value)/scale)-1.)
    if not np.isfinite(list(parts.values())).all():
        raise ValueError("non-finite selection loss")
    return parts


def moved(a, b):
    """Large local excess on another side or at another time cannot be paid for by fixing the first one."""
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("different angular observations")
    if b.max(initial=0.) <= 1.5:
        return False
    old = maximum_filter1d(a, 2*RADIUS+1, axis=0, mode="nearest")
    return bool(np.any((b > 1.5) & (b > old+.25)))


def travel_migration(before, after, allowance):
    """Check 40 ms smoothed hand rotations and every integer-length joint return window above threshold."""
    out = []
    hand = [s.traces["arc"][..., 3]-s.traces["arc"][..., 2] for s in (before, after)]
    lengths = {min(len(hand[0])-1, k) for k in (60, 120, 180, 240)}
    for n in sorted(lengths):
        if moved(*(x[n:]-x[:-n] for x in hand)):
            out.append("new_hand_excursion")
            break
    if (after.row["returnRad"] or 0.) <= 1.5:
        return out
    h = [s.traces["q"] for s in (before, after)]
    if any(x.shape != allowance.shape for x in h):
        raise ValueError("unexpected hinge traces")
    paths = [np.vstack([np.zeros(z.shape[1]), np.cumsum(abs(np.diff(z, axis=0)), axis=0)]) for z in h]
    for n in range(MIN_HORIZON, min(MAX_HORIZON+1, len(h[0]))):
        budget = allowance[n:]-allowance[:-n]
        if moved(*(path[n:]-path[:-n]-abs(q[n:]-q[:-n])-budget for path, q in zip(paths, h))):
            out.append("new_hinge_return")
            break
    return out


def elbow_migration(before, after):
    """Protect against a shifted opposite elbow and against hiding a deviation by losing the lever."""
    a, b = [s.traces for s in (before, after)]
    x, y = [s["elbowVectors"][..., 2] for s in (a, b)]
    angles, candidate = [s["swivel"][:, :2] for s in (a, b)]
    old, new = [s["observable"][:, :2] for s in (a, b)]
    against = (angles > 90.) & (x > 60.)
    now = (candidate > 90.) & (y > 60.)
    near = maximum_filter1d(against.astype(float), 2*RADIUS+1, axis=0) > 0
    reasons = []
    for side in (0, 1):
        fresh = now[:, side] & ~near[:, side] & (~np.isfinite(x[:, side]) | (y[:, side] > x[:, side]+15.))
        if any(True for _ in spans(fresh, min_len=round(.1*FPS))):
            reasons.append("new_opposite_"+("left" if side == 0 else "right"))
        # A shorter observed window is not proof of a repair. Require geometric progress on lost frames.
        for lo, hi in spans(old[:, side] & (angles[:, side] > 90.), min_len=round(.15*FPS)):
            view = slice(lo, hi+1)
            lost = ~new[view, side]
            if lost.mean() <= .2:
                continue
            residual = y[view, side][lost]
            if (not np.isfinite(residual).all() or np.median(residual-x[view, side][lost]) > -10.
                    or now[view, side][lost].mean() > .5):
                reasons.append("unverified_elbow_"+("left" if side == 0 else "right"))
                break
    return reasons


def reasons(before, after, allowance):
    a, b = before.row, after.row
    if a["goal_hash"] != b["goal_hash"] or a["scale"] != "r3" or b["scale"] != "r3":
        raise ValueError("rollback is local to the identical R3 mapping")
    for key in ("ownW95", "ownA95", "ownBase95", "ownRelW95", "ownRelA95"):
        stat = {"ownW95": "wrist95", "ownA95": "ankle95", "ownBase95": "base95",
                "ownRelW95": "relativeW95", "ownRelA95": "relativeA95"}[key]
        if any(abs(r[key]-r[stat]) > 1.e-6 for r in (a, b)):
            raise ValueError("mixed own and external references")
    failures = decision.reasons(a, b)
    failures.extend(travel_migration(before, after, allowance))
    failures.extend(elbow_migration(before, after))
    if b["screened"] < a["screened"]:
        failures.append("lost_screen")
    if not trigger(a):
        failures.append("not_triggered")
    for k in SIGNALS:
        x, y = a[k], b[k]
        if x is not None and y > 1.5 and (x <= 1.5 or y > x+.15):
            failures.append("new_or_larger_"+k)
    if not a["flagged"] and not any((a[k] or 0.) > 1.5 and b[k] < a[k]-.15 for k in SIGNALS):
        failures.append("no_angular_reduction")
    for k, slack in (("handRate", .08), ("handIncrement", .8), ("elbowOffset95", 8.), ("ankleDeg95", 2.)):
        if a[k] is not None and (b[k] is None or b[k] > 1.15*a[k]+slack):
            failures.append(k)
    return list(dict.fromkeys(failures))


def decide(primary, candidates, allowance):
    base = sum(score(primary.row).values())
    entries, choices = [], []
    for other in [primary, *candidates]:
        reasons_ = [] if other is primary else reasons(primary, other, allowance)
        parts = score(other.row)
        loss = sum(parts.values())
        if other is not primary and loss >= base-1.e-5:
            reasons_.append("no_improvement")
        if not reasons_:
            choices.append((len(trigger(other.row)) > 0, loss, len(entries), other))
        entries.append(dict(method=other.row["method"], sha256=other.row["exported"], terms=parts, loss=loss,
                            alerts=trigger(other.row), reasons=reasons_))
    chosen = min(choices, key=lambda x: x[:3])[-1]
    result = dict(clip=primary.row["clip"], triggered=trigger(primary.row), primary=primary.row["method"],
                  selected=chosen.row["method"], changed=chosen is not primary,
                  remaining=trigger(chosen.row), sha256=chosen.row["exported"], scores=entries)
    return chosen, result
