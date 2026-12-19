"""Sensitivity of local short-window review to the choice of proximal G1 orientation.

python -m roto.scale.linkcheck RUN DEST --methods team/selected team/hierarchy [--ids clip1 clip2]
Only the four proximal rotations change. Existing evidence and acceptance decisions are read-only.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import linear_sum_assignment

from .. import kin
from ..quality.files import clean, dump, load
from ..quality.replay import read_export
from ..quality.source import file_hash
from ..quality.verify import CHAINS
from . import local, study
from .tables import csv_file
from .targets import BODIES, SCALES

LINKS = {f"{side}_{old}_link": f"{side}_{joint}_yaw_link"
         for old, joint in (("hip_pitch", "hip"), ("shoulder_roll", "shoulder")) for side in ("left", "right")}
PEAK_RADIUS_S = .075


def yaw_frames(model, q, rotations):
    """Retain pelvis, chest, elbow, knee, wrist and ankle orientations from the original FK."""
    if rotations.shape != (len(q), len(BODIES), 3, 3):
        raise ValueError("expected G1 body rotations for every frame")
    slots = [BODIES.index(name) for name in LINKS]
    bodies = [model.body(name).id for name in LINKS.values()]
    data = mujoco.MjData(model)
    result = rotations.copy()
    for t, pose in enumerate(q):
        kin.forward(model, data, pose)
        result[t, slots] = data.xmat[bodies].reshape(-1, 3, 3)
    return result


def _raw(motion, q, pos, before, after):
    transitions, changes = Counter(), []
    for part, (joints, _) in CHAINS.items():
        if part == "waist":
            continue
        source = local.source_chain(motion, part)
        hinge = q[:, np.asarray(joints)+7]
        a, b = (local.windows(hinge, source, local.robot_chain(pos, R, part), motion.time) for R in (before, after))
        for old, new in zip(a, b, strict=True):
            if any(old[k] != new[k] for k in ("start", "stop", "peak", "joint", "detour", "plane_flip")):
                raise ValueError("candidate window changed outside the proximal orientation comparison")
            transitions[old["reason"]+"->"+new["reason"]] += 1
            if old["reason"] != new["reason"] or old["excess"] != new["excess"]:
                changes.append(dict(part=part, start=old["start"], stop=old["stop"], peak=old["peak"],
                                    joint=old["joint"], excursion=old["excursion"], original=old["reason"],
                                    yaw=new["reason"], original_excess=old["excess"], yaw_excess=new["excess"],
                                    original_extra_rad=old["extra_rad"], yaw_extra_rad=new["extra_rad"],
                                    original_extra_joint=old["extra_joint"], yaw_extra_joint=new["extra_joint"]))
    return dict(n=sum(transitions.values()), transitions=dict(transitions), changes=changes,
                changed_reasons=sum(e["original"] != e["yaw"] for e in changes))


def _compare(before, after, fps):
    """One-to-one overlap on the same limb and nearby peak, independent of the label or winner frame."""
    a, b = ([event for event in group if event["reason"] in local.REVIEW] for group in (before, after))
    radius = round(PEAK_RADIUS_S*fps)
    cost = np.full((len(a), len(b)), np.inf)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            gap = abs(x["peak"]-y["peak"])
            overlap = max(x["start"], y["start"]) <= min(x["stop"], y["stop"])
            if x["part"] == y["part"] and gap <= radius and overlap:
                cost[i, j] = gap
    # An invalid edge costs more than the entire valid matching, so maximize cardinality first.
    indices = linear_sum_assignment(np.where(np.isfinite(cost), cost, (1+radius)*(1+len(a))))
    links = {int(i): int(j) for i, j in zip(*indices) if np.isfinite(cost[i, j])}
    changed = [dict(original=a[i], yaw=b[j]) for i, j in links.items()
               if any(a[i][k] != b[j][k] for k in ("start", "stop", "peak", "joint", "reason"))]
    return dict(matched=len(links), changed=changed, added=[e for j, e in enumerate(b) if j not in links.values()],
                lost=[e for i, e in enumerate(a) if i not in links])


def measure(motion, robot, q, *, poses=None):
    """Compare unmerged reasons and the exact local.inspect representatives after suppression."""
    model = kin.load_model(robot.model_path)
    q = np.asarray(q, dtype=float)
    if q.shape != (len(motion.time), model.nq) or not np.isfinite(q).all() or len(q) < 2:
        raise ValueError("expected at least two finite clock-aligned G1 poses")
    pos, rot = local.body_poses(robot, q) if poses is None else poses
    yaw = yaw_frames(model, q, rot)
    raw = _raw(motion, q, pos, rot, yaw)
    original, alternative = (local.inspect(motion, robot, q, poses=(pos, R)) for R in (rot, yaw))

    def summarize(events):
        review = [e for e in events if e["reason"] in local.REVIEW]
        return dict(events=events, counts=dict(Counter(e["reason"] for e in events)), candidates=len(review),
                    excursion=max([0., *[e["excursion"] for e in review]]))

    return clean(dict(frames=len(q), fps=motion.source.fps, raw=raw, original=summarize(original),
                      yaw=summarize(alternative), comparison=_compare(original, alternative, motion.source.fps)))


def _detail(run, clip, method, robot, model, motion, spec):
    scale, tag = method.split("/")
    folder = run/clip/scale
    path = folder/(tag+".npz")
    meta = load(folder/(tag+".json"))
    if (meta["input_record"] != spec["input_record"] or meta["source_hash"] != spec["human_sha256"]
            or meta["output_sha256"] != file_hash(path) or meta["scale"] != scale or meta["method"] != tag):
        raise ValueError(f"different motion or export for {clip} {method}")
    q, _ = read_export(path, model, motion)
    report = measure(motion, robot, q)
    report.update(clip=clip, method=method, source_sha256=spec["human_sha256"], export_sha256=meta["output_sha256"])
    return report


def _counts(report):
    row = dict(clip=report["clip"], method=report["method"], raw=report["raw"]["n"],
               changed_reasons=report["raw"]["changed_reasons"], matched=report["comparison"]["matched"])
    for key in ("added", "lost", "changed"):
        row[key] = len(report["comparison"][key])
    for key in ("original", "yaw"):
        group = report[key]
        row[key] = group["candidates"]
        row[key+"_clips"] = int(row[key] > 0)
        for name in local.REVIEW:
            row[key+"_"+name] = group["counts"].get(name, 0)
    return row


def _csv(path, rows, fields):
    if rows:
        csv_file(path, rows)
    else:
        path.write_text(fields+"\n", encoding="utf-8-sig")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--methods", nargs="+", required=True, help="one or more scale/method pairs")
    p.add_argument("--ids", nargs="+")
    args = p.parse_args(argv)
    if args.dest.exists():
        p.error("use a fresh destination outside the existing evidence")
    for name in args.methods:
        scale, _, tag = name.partition("/")
        if scale not in SCALES or not tag or Path(tag).name != tag or tag in (".", ".."):
            p.error("expected scale/method")
    ids = args.ids or sorted(f.parent.name for f in args.run.glob("*/input.json"))
    if (not ids or any(Path(i).name != i or i in ("", ".", "..") for i in ids)
            or len(set(ids)) != len(ids) or len(set(args.methods)) != len(args.methods)):
        p.error("expected distinct recording identifiers and methods")
    r = study.robot()
    model = kin.load_model(r.model_path)
    reports, rows, events, changes = [], [], [], []
    for clip in ids:
        spec = load(args.run/clip/"input.json")
        motion = study.input_motion(args.run/clip)
        if spec["input_record"] != motion.meta["record"] or motion.meta["record"]["id"] != clip:
            raise ValueError("different source recording")
        for name in args.methods:
            report = _detail(args.run, clip, name, r, model, motion, spec)
            reports.append(report)
            rows.append(_counts(report))
            changes.extend(dict(clip=clip, method=name, **e) for e in report["raw"]["changes"])
            for which in ("original", "yaw"):
                events.extend(dict(clip=clip, method=name, variant=which, **e) for e in report[which]["events"])
    totals = {name: {k: sum(row[k] for row in rows if row["method"] == name)
                     for k in rows[0] if k not in ("clip", "method")} for name in args.methods}
    args.dest.mkdir(parents=True, exist_ok=False)
    csv_file(args.dest/"recordings.csv", rows)
    _csv(args.dest/"events.csv", events, "clip,method,variant,part,start,stop,peak,joint,reason")
    _csv(args.dest/"changes.csv", changes, "clip,method,part,start,stop,peak,joint,original,yaw")
    dump(args.dest/"summary.json", dict(orientation=LINKS, peak_radius_s=PEAK_RADIUS_S, recordings=len(ids),
                                        totals=totals, results=reports))
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
