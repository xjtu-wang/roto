"""Make offline, lazy-loaded 120 Hz landmarks for reviewing EVERY export and rejection.

python archive/studies/g1-r3/r3_viewdata.py RUN DEST --workers 4

Coordinates are millimetre-rounded display data. Read the original evidence tables for statistics.
Serve locally or open the reader via file://. Keep the derived human visualizations with the private report.
"""
import argparse
import base64
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import protocol
from r3_analysis import collect_events, verify_header

from roto.g1.r3_metrics import Context
from roto.g1.r3_release import validate
from roto.g1.r3_solver import PROFILES
from roto.quality.files import clean, dump, load
from roto.quality.replay import read_export
from roto.quality.source import file_hash
from roto.scale import local, study
from roto.scale.targets import JOINT_IDS, KEYS

CLIP_FIELDS = ("code", "method", "scale", "wrist95", "ankle95", "wristMax", "ankleMax", "upper95", "forearm95",
               "leg95", "elbowStrictValid", "elbowWindows", "elbowOffset95", "handRate", "handIncrement", "jerk",
               "twistSigned", "returnRad", "handExtra", "alerts", "float95", "planted95", "slide95",
               "peakErrMean", "phase95", "released", "screened", "seconds", "measuredSeconds", "exported")


def pack(points, scale=1000., dtype="<i2"):
    x = np.rint(np.asarray(points)*scale)
    lo, hi = np.iinfo(dtype).min, np.iinfo(dtype).max
    if not np.isfinite(x).all() or np.any(x < lo) or np.any(x > hi):
        raise ValueError("landmarks out of bounds")
    raw = x.astype(dtype)
    if not np.allclose(raw/scale, points, rtol=0., atol=.500001/scale):
        raise ValueError("display precision mismatch")
    return base64.b64encode(raw.tobytes()).decode("ascii")


def landmarks(p, rot, sole, origin):
    feet = sole.reshape(len(p), 2, 2, 2, 3).mean(3).reshape(len(p), 4, 3)
    fingers = p[:, 12:14]+.08*rot[:, 12:14, :, 0]
    front = p[:, 8:10].mean(1)+.128*rot[:, 1, :, 0]
    return pack(np.concatenate([p, feet, fingers, front[:, None]], axis=1)-origin)


def windows(report, twists):
    """Separate signals and measurement channels, without treating all leads as independent flips."""
    out = [dict(kind=e["kind"], part=e["part"], start=e["start"], stop=e["stop"], peak=e["peak"],
                value=e["magnitude"], unit=e["unit"] if "unit" in e else
                ("deg" if e["kind"] in ("elbow", "knee") else "rad")) for e in collect_events(report)]
    seen = set()
    for source in ("events", "dense_events"):
        for e in report[source]:
            if e["kind"] in ("endpoint", "branch") or e["severity"] != "defect":
                continue
            key = tuple(e[k] for k in ("kind", "part", "start", "stop", "peak"))
            if key not in seen:
                out.append({k: e[k] for k in ("kind", "part", "start", "stop", "peak", "value")})
                seen.add(key)
    for e in report["hand"]:
        if e["channel"] == "handExtra" and e["extra"] > 1.5:
            out.append(dict(kind="handExtra", part=["left_arm", "right_arm"][e["side"]], start=e["start"],
                            stop=e["stop"], peak=e["stop"], value=e["extra"], unit="rad"))
    for e in report["returns"]:
        if e["extra"] > 1.5:
            out.append(dict(kind="returnRad", part="q"+str(e["hinge"]+7), start=e["start"], stop=e["stop"],
                            peak=e["stop"], value=e["extra"], unit="rad"))
    for e in twists["peaks"]:
        if e.get("kind") == "signed" and e["extra_rad"] > 1.5:
            out.append(dict(kind="twistSigned", part=e["part"], start=e["start"], stop=e["stop"],
                            peak=e["stop"], value=e["extra_rad"], unit="rad"))
    return sorted(out, key=lambda e: e["start"])


def one(run, clip, signature, dest):
    entry = validate(run, clip, signature)
    sub = run/"results"/clip
    ctx = Context.read(run/clip)
    m = ctx.motion
    origin = np.r_[m.joints[0, 0, :2], 0.]
    record = ctx.spec["input_record"]
    raw = landmarks(m.joints[:, JOINT_IDS], ctx.goals["rotations"], ctx.evidence.soles, origin)
    goals = {s: pack(ctx.goals[s][:, KEYS]-origin) for s in ("team", "r3")}
    aliases = {k: load(sub/(k+".json"))["row"]["trace_key"] for k in entry["codes"]}
    methods = {}
    decisions = {k: load(sub/(k+"-decision.json")) for k in PROFILES}
    for key in (p.stem for p in sorted(sub.glob("*.npz"))):
        report = load(sub/(key+".json"))
        row = report["row"]
        scale, name = row["method"].split("/")
        path = ctx.root/scale
        q, _ = read_export(path/(name+".npz"), ctx.model, m)
        p, rot = local.body_poses(study.robot(), q)
        with np.load(path/"review"/(name+".npz"), allow_pickle=False) as z:
            body = landmarks(p, rot, z["sole"], origin)
        with np.load(sub/(key+".npz"), allow_pickle=False) as z:
            err = np.column_stack((z["wrist"], z["ankle"]))
            if err.shape != (len(q), 4):
                raise ValueError("incorrect four-end trace")
            ang, mask = z["swivel"][:, :2], z["observable"][:, :2]
            valid = np.isfinite(ang)
            disp = np.where(valid, np.where(mask, ang, -ang-.1), -999.)
            offset = np.nan_to_num(z["elbowVectors"][..., 2], nan=-1.)
        # 0.1 mm display resolution in the endpoint plot. -999 means unavailable and -angle-0.1 means non-strict.
        measurements = pack(np.column_stack((err, disp, offset)), 10.)
        methods[key] = dict(row={k: row[k] for k in CLIP_FIELDS}, body=body, chart=measurements,
                            alerts=windows(report, load(path/"audit"/(name+".json"))["twist"]))
    if set(aliases) != set(protocol.CODES) or not set(aliases.values()) <= methods.keys():
        raise ValueError("missing comparison trace")
    for k, decision in decisions.items():
        for trial, score in decision["scores"].items():
            j = k if trial == "base" else k+"_try_"+trial
            if methods[j]["row"]["exported"] != score["sha256"]:
                raise ValueError("unpaired retry visualization")
    data = dict(id=clip, source=record["dataset"], group=record["group"],
                count=len(m.time), start=float(m.time[0]), origin=origin, clock=np.round(m.source_frame, 4),
                fps=120, mapping=goals, human=raw, methods=methods, alias=aliases, decisions=decisions)
    file = dest/(clip+".js")
    text = json.dumps(clean(data), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with file.open("x", encoding="utf-8") as f:
        f.write("window.ROTO_TRACE("+text+");\n")
    return dict(id=clip, methods=len(methods), frames=len(m.time), sha256=file_hash(file), bytes=file.stat().st_size)


def export(run, dest, workers=1, *, preregistered=True):
    ids, sig = verify_header(run, preregistered=preregistered)
    dest.mkdir(exist_ok=False, parents=True)
    pool = ThreadPoolExecutor if workers == 1 else ProcessPoolExecutor
    with pool(max_workers=workers) as ex:
        jobs = [ex.submit(one, run, i, sig, dest) for i in ids]
        records = [j.result() for j in jobs]
    dump(dest/"index.json", dict(records=records, settings=sig, frames=sum(r["frames"] for r in records)))
    print(len(records), sum(r["bytes"] for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    export(args.run, args.dest, args.workers)
