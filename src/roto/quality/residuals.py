"""Measure how much of each original event remains, even when it no longer meets a duration threshold."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from .accept import SUPPORT, active, residual_depth
from .audit import geometry
from .evidence import pair_distances, spans
from .files import dump, load
from .library import check_record, checked, lock_policy
from .report import table
from .source import Motion
from .verify import Verifier


def support_values(v, event):
    """Measure from the original contact anchor, even when the alarm starts much later."""
    detail, kind = event["evidence"], event["kind"]
    i, j = detail["foot"], detail["corner"]
    sole = v.r.soles[:, i, j]
    if kind == "float":
        return np.maximum(sole[:, 2], 0.) * 1000., v.cfg.float_mm, "mm"
    anchor = detail["start"]
    human = v.evidence.soles[:, i, j]
    a = human[:, :2] - human[anchor, :2]
    b = sole[:, :2] - sole[anchor, :2]
    if kind == "slide_direction":
        return np.linalg.norm(a - b, axis=1) * 100., 1.5 * v.cfg.slide_cm, "cm"
    extra = np.linalg.norm(b, axis=1) - np.linalg.norm(a, axis=1)
    return np.maximum(0., extra) * 100., v.cfg.slide_cm, "cm"


def measure(v, e, pairs):
    """Use the frozen peak window or the original inclusive alarm interval on the denser replay."""
    kind, part = e["kind"], e["part"]
    if kind in ("ground", "self"):
        return dict(unit="mm", threshold=e["evidence"]["tolerance_mm"], after_max=residual_depth(v, e))
    if kind == "peak":
        p, = [p for p in v.peaks if p["kind"] == part and p["frame"] == e["peak"]]
        return dict(unit="1-ratio", threshold=1. - v.cfg.peak_ratio, after_max=1. - p["ratio"],
                    after_frame=p["robot_frame"])
    if kind in SUPPORT:
        values, threshold, unit = support_values(v, e)
    elif kind == "touch":
        values = (pairs[part][0] - v.evidence.pairs[part][0]) * 1000.
        threshold, unit = v.cfg.lost_m * 1000., "mm"
    elif kind == "endpoint":
        side, distal = part.split("_", 1)
        j = 2 * int(distal.startswith("ankle")) + int(side == "right")
        values, threshold, unit = v.traces["end_mm"][:, j], v.cfg.endpoint_mm, "mm"
    elif kind in ("order", "cross_lost"):
        gap = v.traces["robot_cross_gap"]
        if kind == "order":
            values = np.where(gap < .085, -e["evidence"]["sign"] * v.traces["robot_depth"], 0.)
            threshold = v.cfg.order_m
        else:
            values, threshold = gap, .13
        values, threshold, unit = values * 1000., threshold * 1000., "mm"
    else:
        return {}
    segment = values[e["start"]:e["stop"] + 1]
    above = segment > threshold
    return dict(unit=unit, threshold=threshold, after_max=segment.max(), after_at_old_peak=values[e["peak"]],
                after_frame=e["start"] + int(np.argmax(segment)), frames_above=int(above.sum()),
                longest_run=max((j - i + 1 for i, j in spans(above)), default=0))


def classify(event, regular, dense, measurements):
    if active(regular, [event]):
        return "remaining"
    if active(dense, [event]):
        return "dense_only"
    if not measurements:
        return "unmeasured"
    if measurements["after_max"] > measurements["threshold"]:
        return "short_residual"
    return "within_threshold"


def inspect(job):
    args, entry, cfg, initial = job
    name = entry["id"]
    original = load(args.audit / name / (initial + ".json"))
    checked(args.runs / name / (initial + ".npz"), original["export_sha256"])
    if original["fallback"]:
        return [], [], "fallback"
    checks = args.release / "checks" / name
    if entry["selected"] == "targeted":
        path = args.repairs / name / "targeted" / "best.npz"
        regular = load(checks / "targeted.json")
    else:
        path, regular = args.runs / name / (initial + ".npz"), original
    if entry["selected_sha256"] != regular["export_sha256"] or regular["input_sha256"] != entry["input_sha256"]:
        raise ValueError(f"changed selection for {name}")
    geo = geometry()
    motion = Motion.load(checked(args.inputs / name / "human.npz", entry["input_sha256"]))
    v = Verifier(geo.robot, motion, cfg, geo)
    dense = check_record(v, checked(path, entry["selected_sha256"]), load(checks / "dense.json"))
    pairs = pair_distances(v.r.slots, geo.robot) if any(e["kind"] == "touch" for e in original["events"]) else {}
    rows = []
    for e in original["events"]:
        values = measure(v, e, pairs)
        decision = classify(e, regular["events"], dense["events"], values)
        rows.append(dict(id=name, event=e["id"], kind=e["kind"], part=e["part"], start=e["start"], stop=e["stop"],
                         peak=e["peak"], before=e["value"], outcome=decision, admitted=entry["admitted"], **values))
    extra = [e for e in dense["events"] if not active(regular["events"], [e])]
    return rows, extra, "ok"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("inputs", "runs", "audit", "repairs", "release", "freeze"):
        p.add_argument(field, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    freeze, index = load(args.freeze), load(args.release / "index.json")
    checked(args.freeze, index["freeze"])
    cfg = lock_policy(args.audit, freeze)
    count = freeze["promotion_substeps"]
    dense = replace(cfg, min_substeps=count, max_substeps=count)
    if index["policy"] != cfg.fingerprint or index["promotion_substeps"] != count:
        p.error("mismatched evaluation policy")
    jobs = [(args, entry, dense, freeze["start"]) for entry in index["clips"]]
    rows, extra, skipped = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for entry, (cases, more, status) in zip(index["clips"], pool.map(inspect, jobs), strict=True):
            rows.extend(cases)
            extra.extend(more)
            if status != "ok":
                skipped.append(entry["id"])
    totals = Counter(r["outcome"] for r in rows)
    kinds = {k: Counter(r["outcome"] for r in rows if r["kind"] == k) for k in sorted({r["kind"] for r in rows})}
    result = dict(split=index["split"], clips=len(jobs), skipped=skipped, alarms=len(rows), outcomes=totals,
                  kinds=kinds, additional_dense_alarms=extra, policy=cfg.fingerprint, dense=dense.fingerprint)
    dump(args.out / "residuals.json", result)
    table(args.out / "residuals.csv", rows)
    print(index["split"], len(rows), dict(totals), "additional dense alarms", len(extra))


if __name__ == "__main__":
    main()
