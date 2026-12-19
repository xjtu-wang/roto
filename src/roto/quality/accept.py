"""Whole-clip comparison rules. Costs used for optimization are deliberately absent."""
from collections import defaultdict

import numpy as np

# Resolution for the event value in its native units, separate from the acceptance threshold.
RESOLUTION = dict(ground=.15, self=.25, branch=.15, slip=.3, slide_direction=.4, float=2., endpoint=3.,
                  peak=.035, touch=4., order=3., cross_lost=3., jitter=4., velocity=1e-5, limit=1e-6, tendon=1e-6)
GUARDS = dict(end_p50_mm=2., end_p95_mm=4., float_p95_mm=3., added_cm=.30, quiet_rms_rad_s=.025,
              phase_ms=34., ground_max_mm=.15, self_max_mm=.25)
HARD = {"limit", "velocity", "tendon", "ground", "self"}
SUPPORT = {"float", "slip", "slide_direction"}
RELATION = {"touch", "order", "cross_lost"}


def matches(a, b, pad=1):
    return (a["kind"] == b["kind"] and a["part"] == b["part"] and
            a["start"] <= b["stop"] + pad and b["start"] <= a["stop"] + pad)


def active(events, reference):
    return [e for e in events if any(matches(e, other) for other in reference)]


def guard(base, candidate):
    reasons = []
    if base["policy"] != candidate["policy"] or base["clip"] != candidate["clip"]:
        raise ValueError("must compare a matched pair under a single frozen policy")
    for event in candidate["events"]:
        kind = event["kind"]
        similar = active(base["events"], [event])
        if not similar:
            reasons.append("new_or_moved:" + kind + ":" + event["part"])
        elif event["value"] > max(x["value"] for x in similar) + RESOLUTION[kind]:
            reasons.append("worse:" + kind + ":" + event["part"])
        elif kind in ("ground", "self") and "duration_s" in event.get("evidence", {}):
            prior = sum(x["evidence"]["duration_s"] for x in similar)
            if event["evidence"]["duration_s"] > prior + 1.e-8:
                reasons.append("longer:" + kind + ":" + event["part"])
    for metric, budget in GUARDS.items():
        old, new = base["metrics"][metric], candidate["metrics"][metric]
        if old is None:
            continue
        if new is None or new > old + budget:
            reasons.append("guard:" + metric)
    a, b = base["peaks"], candidate["peaks"]
    if len(a) != len(b):
        reasons.append("missing_source_peak")
    for p, q in zip(a, b):
        if p["kind"] != q["kind"] or p["frame"] != q["frame"]:
            raise ValueError("different source peaks")
        if min(1., p["ratio"]) - q["ratio"] > .09:
            reasons.append("attenuation:" + p["kind"])
        if abs(q["delay_ms"]) > abs(p["delay_ms"]) + 68.:
            reasons.append("phase:" + p["kind"])
    for p, q in zip(base["supports"], candidate["supports"], strict=True):
        if p["confidence"] < .7:
            continue
        if q["added_cm"] > p["added_cm"] + 1. or q["float_p95_mm"] > p["float_p95_mm"] + 7.:
            reasons.append("support:" + p["part"])
    return sorted(set(reasons))


def residual_depth(replay, event):
    """A threshold crossing of a few microns is insufficient evidence of a geometric improvement."""
    r, g = replay.r, replay.g
    interval = (r.samples >= event["start"]) & (r.samples <= event["stop"])
    for (kind, idx), (depth, _) in r.penetrations.items():
        if kind != event["kind"]:
            continue
        part = g.names[idx] if kind == "ground" else "/".join(g.names[b] for b in g.pairs.body_pairs[idx])
        if part == event["part"]:
            return float(depth[interval].max(initial=0.))
    return 0.


def compare(original, best, candidate, targets, *, replay=None):
    """No new or migrated errors, no regression relative to either reference, then a measurable targeted gain."""
    reasons = sorted(set(guard(original, candidate) + guard(best, candidate)))
    fixed, improved, marginal = [], [], []
    for e in targets:
        remaining = active(candidate["events"], [e])
        if not remaining:
            if replay is not None and e["kind"] in ("ground", "self"):
                if e["value"] - residual_depth(replay, e) <= RESOLUTION[e["kind"]]:
                    marginal.append(e["id"])
                    continue
            fixed.append(e["id"])
            continue
        before = e["stop"] - e["start"] + 1
        after = sum(x["stop"] - x["start"] + 1 for x in remaining)
        gain = e["value"] - max(x["value"] for x in remaining)
        if after > before + 1 and e["kind"] in HARD:
            reasons.append("longer:" + e["kind"])
        elif gain > RESOLUTION[e["kind"]] and after <= before and e["kind"] != "branch":
            improved.append(e["id"])
    if not fixed and not improved:
        reasons.append("no_measurable_gain")
    return dict(accepted=not reasons, reasons=reasons, cleared=fixed, improved=improved, marginal=marginal)


def family(e):
    kind = e["kind"]
    if kind in ("ground", "self"):
        return "geometry"
    if kind in SUPPORT:
        return "support"
    if kind in RELATION:
        return "relations"
    return kind


def windows(report, fps, radius=.25):
    """Combine neighbouring failures of one kind, extend over complete contacts, include both side transitions."""
    groups = defaultdict(list)
    for e in report["events"]:
        if e["confidence"] < .7 or e["kind"] in ("limit", "velocity", "tendon"):
            continue
        a, b = e["start"], e["stop"]
        if e["kind"] in SUPPORT:
            a, b = e["evidence"]["start"], e["evidence"]["stop"]
        if e["kind"] in RELATION:
            for i, j, part in report["source_contacts"]:
                if e["part"] == part and a <= j and b >= i:
                    a, b = min(a, i), max(b, j)
            if e["part"] == "forearms":
                for i, j, _ in report["source_orders"]:
                    if a <= j and b >= i:
                        a, b = min(a, i), max(b, j)
        groups[family(e)].append((a, b, e))
    margin = max(2, int(np.ceil(radius * fps)))
    output = []
    for category in ("geometry", "branch", "support", "relations", "peak", "jitter", "endpoint"):
        block = None
        for a, b, e in sorted(groups[category], key=lambda x: (x[0], x[1])):
            left, right = max(0, a - margin), min(report["frames"] - 1, b + margin)
            if block is None or left > block["last"] + 1:
                block = dict(family=category, first=left, last=right, events=[])
                output.append(block)
            block["last"] = max(block["last"], right)
            block["events"].append(e)
    return output
