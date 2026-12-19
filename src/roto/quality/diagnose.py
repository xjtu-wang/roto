"""Render a matched event, its measured curve, source and robot coordinates, and the nearby selection history."""
import argparse
import json
from pathlib import Path

import numpy as np

from .audit import geometry
from .evidence import pair_distances, phase_curves
from .files import dump, load
from .library import check_record, checked, lock_policy
from .render import VIEWS, render
from .replay import CORNERS, SIDES
from .report import native_source, table
from .source import Motion
from .verify import CHAINS, Verifier


def signal_data(motion, before, after, measure, anchor):
    """Use the exact replay and the frozen human evidence. Curves show raw values before peak prominence filtering."""
    evidence = before.evidence
    pair = (before, after)
    result = dict(unit="mm", title=measure.replace("_", " ").upper())
    if measure.endswith("_bend"):
        # The same three landmarks on each skeleton. Zero means geometrically straight.
        f = SIDES.index(measure.split("_", 1)[0])
        points = [motion.joints[:, [16 + f, 18 + f, 20 + f]]]
        points.extend(np.stack([p[:, f] for p in v.body_points()[3:]], axis=1) for v in pair)
        u, w = np.diff(np.stack(points), axis=2).transpose(2, 0, 1, 3)
        angles = np.arctan2(np.linalg.norm(np.cross(u, w), axis=-1), (u * w).sum(-1))
        result.update(values=np.rad2deg(angles), unit="deg", title=SIDES[f].upper() + " ELBOW BEND")
    elif measure == "hands":
        human = evidence.pairs["hands"][0]
        gaps = [pair_distances(v.r.slots, v.robot)["hands"][0] for v in pair]
        result.update(values=1000. * np.stack([human, *gaps]), title="HAND PATCH GAP")
    elif measure.endswith(("_height", "_drift")):
        side, name = measure.split("_", 1)
        j = CORNERS.index(name.rsplit("_", 1)[0])
        f = SIDES.index(side)
        points = np.stack([s[:, f, j] for s in (evidence.soles, before.r.soles, after.r.soles)])
        if measure.endswith("_height"):
            values = points[..., 2]
        else:
            values = np.linalg.norm(points[..., :2] - points[:, anchor:anchor + 1, :2], axis=-1)
            result["title"] += f"  /  F{anchor}"
        result.update(values=1000. * values, markers=points, foot=f, corner=j)
    else:
        series = [evidence.curves[measure]]
        for v in pair:
            hips, _, _, shoulders, _, wrists = v.body_points()
            series.append(phase_curves(v.r.soles, hips.mean(1), shoulders, wrists, v.t)[measure])
        data = np.stack(series)
        if measure.endswith("_speed"):
            result.update(values=data, unit="m/s")
        elif measure == "turn":
            result.update(values=np.rad2deg(data - data[:, :1]), unit="deg")
        else:
            result["values"] = data * 1000.
    return result


def trace_rows(v, w, signal, key, run, label, chain):
    picks = {k: run[k] for k in run.files if k == "labels" or k.endswith("_pick")}
    pose = {m: run[m + "_initial"] for m in {"v0", label}}
    joints, human_joints = CHAINS[chain]
    source_time = v.motion.source_time
    for t in range(key["first"], key["stop"]):
        row = dict(frame=t, source_frame=v.motion.source_frame[t], playback_s=v.t[t],
                   source_s=source_time[t], human=signal["values"][0, t],
                   human_speed=v.traces[chain + "_source_speed"][t],
                   human_angular=v.traces[chain + "_source_angular"][t])
        for i, xyz in enumerate("xyz"):
            row["human_tip_" + xyz] = v.motion.joints[t, human_joints[-1], i]
        if "foot" in signal:
            row["support_weight"] = v.evidence.confidence[t, signal["foot"], signal["corner"]]
        for tag, ver, method, i in (("v0", v, "v0", 1), ("candidate", w, label, 2)):
            r = ver.r
            idx = np.flatnonzero((r.samples >= t) & (r.samples < t + 1))
            k = idx[r.low[idx].argmin()]
            row.update({tag: signal["values"][i, t], tag + "_selected": native_source(picks, method, t),
                        tag + "_min_ground_mm": 1.e3 * r.low[k], tag + "_min_ground_at": r.samples[k],
                        tag + "_min_pair_mm": 1.e3 * r.gap[idx].min(),
                        tag + "_branch": ver.traces[chain + "_branch"][t]})
            if "markers" in signal:
                for axis, xyz in enumerate("xyz"):
                    row[tag + "_marker_" + xyz] = signal["markers"][i, t, axis]
                    row["source_marker_" + xyz] = signal["markers"][0, t, axis]
            for j in joints:
                name = ver.g.model.joint(j + 1).name.removesuffix("_joint")
                row[tag + "_" + name + "_initial_rad"] = pose[method][t, 7 + j]
                row[tag + "_" + name + "_rad"] = r.q[t, 7 + j]
                row[tag + "_" + name + "_rad_s"] = r.v[t, 6 + j]
        yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("inputs", "runs", "audit", "clip", "out"):
        p.add_argument(field, type=str if field == "clip" else Path)
    p.add_argument("--repairs", type=Path)
    p.add_argument("--after", choices=("v1a", "v1b", "targeted", "continue", "trial"), default="targeted")
    p.add_argument("--trial", type=Path, help="isolated V0 ablation with a matching replay JSON")
    p.add_argument("--peak", required=True, type=int)
    p.add_argument("--anchor", type=int, default=0, help="first frame of the contact for a drift curve")
    p.add_argument("--seconds", type=float, default=1.)
    p.add_argument("--view", choices=VIEWS, default="front")
    p.add_argument("--measure", required=True)
    p.add_argument("--chain", choices=tuple(CHAINS), required=True)
    p.add_argument("--blind", action="store_true")
    p.add_argument("--still", action="store_true")
    args = p.parse_args()
    folder, inputs = args.runs / args.clip, args.inputs / args.clip / "human.npz"
    cfg, geo = lock_policy(args.audit), geometry()
    run = load(folder / "solve.json")
    motion = Motion.load(checked(inputs, run["input_sha256"]))
    if not 0 <= args.anchor < len(motion.time):
        p.error("anchor outside the recording")
    audit = args.audit / args.clip
    first = folder / "v0.npz"
    v, w = [Verifier(geo.robot, motion, cfg, geo) for _ in range(2)]
    before = check_record(v, first, load(audit / "v0.json"))
    log = None
    if args.after == "trial":
        if args.trial is None:
            p.error("--trial is required for a diagnostic export")
        label, last = "v0", args.trial
        doc = load(last.with_suffix(".json"))
        expected = doc.get("record", doc)
        with np.load(last, allow_pickle=False) as z:
            info = json.loads(str(z["info"]))
        if info.get("parent_sha256") != before["export_sha256"]:
            p.error("the diagnostic must start from the same V0 export")
        log = dict(attempts=[dict(first=info["window"][0], last=info["window"][1], config=info,
                                  result=doc.get("result"), history=doc.get("history"))])
    elif args.after in ("v1a", "v1b"):
        label = args.after
        last = folder / (label + ".npz")
        expected = load(audit / (label + ".json"))
    else:
        if not args.repairs:
            p.error("--repairs is required for a repair arm")
        repair = args.repairs / args.clip
        label = load(repair / "config.json")["start"]
        log = load(repair / args.after / "attempts.json")
        last = checked(repair / args.after / "best.npz", log["final_hash"])
        expected = load(last.with_suffix(".json"))
    after = check_record(w, last, expected)
    signal = signal_data(motion, v, w, args.measure, args.anchor)
    render(inputs, first, last, args.out, peak=args.peak, seconds=args.seconds, signal=signal,
           labels=["V0", args.after.upper()], blind=args.blind, view=args.view, still=args.still)
    key = load(args.out / "key.json")
    with np.load(checked(folder / "trace.npz", run["files"]["trace.npz"]), allow_pickle=False) as z:
        table(args.out / "trace.csv", list(trace_rows(v, w, signal, key, z, label, args.chain)))

    def near(items, first_key="start", last_key="stop"):
        return [x for x in items if x[first_key] < key["stop"] and x[last_key] >= key["first"]]

    attempts = near(log["attempts"], "first", "last") if log else []
    dump(args.out / "event.json", dict(id=args.clip, policy=cfg.fingerprint, model=before["model_sha256"],
         source=run["input_sha256"], baseline=before["export_sha256"], candidate=after["export_sha256"],
         before=near(before["events"]), after=near(after["events"]), stages=run["methods"],
         peak=args.peak, measure=args.measure, unit=signal["unit"], anchor=args.anchor, attempts=attempts,
         chain=args.chain, before_state=before["status"], after_state=after["status"]))


if __name__ == "__main__":
    main()
