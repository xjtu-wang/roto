"""Reconstruct the decisions and read back the paired outputs independently. Never re-run the optimizer.

python archive/studies/g1-r3/r3_certify.py RUN DEST --workers 4
"""
import argparse
import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import mujoco
import numpy as np
import protocol
from r3_analysis import verify_header

from roto.g1 import shoulder_trial
from roto.g1.r3_gate import AXIS, panels
from roto.g1.r3_metrics import Context, checked
from roto.g1.r3_release import validate
from roto.g1.r3_repair import opportunities
from roto.g1.r3_solver import PROFILES, digest, identify, trigger
from roto.quality.files import clean, dump, load
from roto.quality.replay import read_export
from roto.quality.source import file_hash
from roto.scale import package, tables

PRODUCTS = ("B40_full", "Q40_full", "T", "H", "B40", "Q40")
SCORES = ("wrist95", "ankle95", "base95", "relativeW95", "relativeA95", "jerk", "upper95", "forearm95",
          "leg95", "wristDeg95", "handRate", "handIncrement", "twistSigned", "elbowOffset95", "float95",
          "slide95", "planted95", "handExtra", "returnRad", "peakErrMean", "phase95")


def equivalent(a, b):
    if type(a) is dict and type(b) is dict:
        return a.keys() == b.keys() and all(equivalent(v, b[k]) for k, v in a.items())
    if type(a) is list and type(b) is list:
        return len(a) == len(b) and all(equivalent(s, t) for s, t in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a-b) <= 1.e-7
    return a == b


def check_pose(ctx, path, row):
    """Compare against MuJoCo FK without surface samples or the saved measurement arrays."""
    q, _ = read_export(path, ctx.model, ctx.motion)
    ids = [ctx.model.body(s+"_"+body+"_link").id for body in ("wrist_yaw", "ankle_roll") for s in ("left", "right")]
    torso = ctx.model.body("torso_link").id
    d = mujoco.MjData(ctx.model)
    xyz = np.empty((len(q), 4, 3))
    orientation = np.empty((len(q), 2, 3, 3))
    for i, pose in enumerate(q):
        d.qpos[:] = pose
        mujoco.mj_kinematics(ctx.model, d)
        xyz[i] = d.xpos[ids]
        orientation[i] = d.xmat[torso].reshape(3, 3).T @ d.xmat[ids[:2]].reshape(2, 3, 3)
    goal = ctx.goals[row["scale"]]
    absolute = xyz-goal[:, [20, 21, 7, 8]]
    relative = absolute-(q[:, None, :3]-goal[:, :1])
    errors = {}
    for arr, prefix in ((absolute, ("wrist", "ankle")), (relative, ("relativeW", "relativeA"))):
        x = np.sqrt(np.sum(arr**2, axis=2))*1000.
        for side, name in enumerate(prefix):
            for p in (50, 95, 99, 100):
                k = name+("Max" if p == 100 else str(p))
                if k in row:
                    errors[k] = abs(np.percentile(x[:, side*2:side*2+2], p)-row[k])

    def delta(r):
        return r[12:] @ np.swapaxes(r[:-12], -1, -2)

    if len(q) > 12:
        r = ctx.goals["rotations"]
        e = delta(orientation) @ delta(r[:, 1:2].transpose(0, 1, 3, 2) @ r[:, 12:14]).transpose(0, 1, 3, 2)
        c = np.trace(e, axis1=2, axis2=3)-1.
        s = np.linalg.norm((e-e.transpose(0, 1, 3, 2))[..., [2, 0, 1], [1, 2, 0]], axis=-1)
        errors["hand_increment"] = abs(np.rad2deg(np.arctan2(s, c)).mean()-row["handIncrement"])
    if not np.isfinite(list(errors.values())).all() or max(errors.values()) > 1.e-5:
        raise ValueError(f"independent joint or orientation mismatch at {path} {errors}")
    return q, errors


def recheck(ctx, code, run):
    folder = run/"results"/ctx.root.name
    row = load(folder/(code+".json"))["row"]
    feedback = checked(ctx, *row["method"].split("/"))
    path = ctx.root/(row["method"]+".npz")
    if (file_hash(path) != row["exported"] or row["alerts"] != trigger(feedback.row)
            or row["screened"] != feedback.row["screened"] or bool(row["released"]) == bool(row["alerts"])
            or not all(equivalent(row[k], feedback.row[k]) for k in SCORES)):
        raise ValueError(f"candidate verdict changed: {ctx.root.name} {code}")
    q, errors = check_pose(ctx, path, row)
    meta = load(path.with_suffix(".json"))
    start = None
    if code not in ("T", "H"):
        source = load(run/"settings.json")
        if (meta["config"] != source["profiles"][code.removeprefix("T")[:3]]
                or meta["wrist_rate"] != source["wrist_rate"] or meta["reference_sigma_s"] != source["wrist_sigma_s"]
                or not meta["track"] or meta["max_iter"] != (1000 if code.endswith("_more") else 16)):
            raise ValueError(f"objective or budget changed for {code}")
        with np.load(path.with_name(path.stem+"-stages.npz"), allow_pickle=False) as z:
            start = digest(z["initial"])
            np.testing.assert_array_equal(z["refined"][:, 7:].astype(np.float32), q[:, 7:].astype(np.float32))
        if code in PROFILES and start != digest(identify(ctx, code)):
            raise ValueError("wrong projected hierarchy")
        if start != meta.get("projected", start):
            raise ValueError(f"start changed in {code}")
    record = dict(clip=ctx.root.name, code=code, method=row["method"], frames=len(q), start=start,
                  sha256=row["exported"], replay=int(row["denseChecks"]), released=row["released"],
                  solver=meta.get("solver", {}).get("reason"), steps=meta.get("solver", {}).get("iterations"),
                  position_mm=max(v for k, v in errors.items() if k != "hand_increment"),
                  increment_deg=errors.get("hand_increment"), solve_s=meta.get("solve_s"))
    return feedback, record, q


def check_decision(ctx, primary, data, code, run, ledger):
    root = run/"results"/ctx.root.name
    history = load(root/(code+"-decision.json"))
    alerts = trigger(primary.row)
    active = opportunities(ctx, primary) if alerts else {}
    events = shoulder_trial.windows(primary) if alerts else []
    expected = ({"firm", "arms", "more"} | ({"cue"} if any(active.values()) else set())
                | ({"axis"} if events else set())) if alerts else set()
    if set(history["trials"]) != expected or history["triggered"] != alerts:
        raise ValueError("missing or unexpected attempt")
    starts = {ledger[code]["start"]}
    trials = {}
    axis = None
    for key, saved in history["trials"].items():
        if saved.get("skipped"):
            if saved["projected"] not in starts:
                raise ValueError("skipped independent seed")
            continue
        name = code+"_try_"+key
        trial, record, q = recheck(ctx, name, run)
        trials[key] = trial
        ledger[name] = record
        path = ctx.root/(record["method"]+".json")
        meta = load(path)
        if file_hash(path) != saved["receipt"] or saved["initial"] != record["start"]:
            raise ValueError("trial receipt changed")
        if key in ("arms", "firm"):
            if record["start"] in starts:
                raise ValueError("duplicate seed")
            starts.add(record["start"])
        else:
            if record["start"] != digest(data):
                raise ValueError("extra refinement did not use the primary export")
        if key == "axis":
            axis = dict(pre=shoulder_trial.measure(ctx.model, data, events),
                        post=shoulder_trial.measure(ctx.model, q, events))
            if meta["weak_axis"] != AXIS or not all(equivalent(v, meta[k]) for k, v in clean(axis).items()):
                raise ValueError("weak-axis measurements changed")
        elif key == "cue":
            if meta["active"] != clean(active):
                raise ValueError("different guidance")
        elif key == "more":
            allowance = sum(history["work_s"][k] for k in history["included"]["full"])
            if meta["budget_s"] != allowance:
                raise ValueError("unmatched continuation allowance")
    new = panels(primary, trials, ctx.allowance, compare=True, axis=axis)
    if (new["selected"] != history["selected"] or set(history["scores"]) != {"base", *trials}
            or not equivalent(clean(new["scores"]), history["scores"])):
        raise ValueError("decision cannot be reproduced")
    for tag, key in new["selected"].items():
        chosen = primary if key == "base" else trials[key]
        stored = load(root/(code+"_"+tag+".json"))["row"]
        if (stored["exported"] != chosen.row["exported"] or stored["method"] != chosen.row["method"]
                or stored["alerts"] != trigger(chosen.row) or stored["changed"] != (key != "base")):
            raise ValueError("selected record is inconsistent")


def certify_clip(run, clip, sig):
    entry = validate(run, clip, sig)
    ctx = Context.read(run/clip)
    read, ledgers, qs = {}, {}, {}
    for code in ("T", "H", "B40", "Q40", "TB40", "TQ40"):
        read[code], ledgers[code], qs[code] = recheck(ctx, code, run)
    for scale in ("", "T"):
        if ledgers[scale+"B40"]["start"] != ledgers[scale+"Q40"]["start"]:
            raise ValueError("unpaired primary seeds")
    for key in PROFILES:
        check_decision(ctx, read[key], qs[key], key, run, ledgers)
    work = {k: entry[k] for k in ("clip", "frames", "ingest_s", "primary_s", "retry_publish_s", "total_s", "resumed")}
    return clean(list(ledgers.values())), work


def products(run, dest, ids, code):
    """Publish exactly one of the verified exports per recording with no human or optimizer data."""
    profile = code.removesuffix("_full")
    published = {v["clip"]: v for v in load(run/"robot/index.json") if v["profile"] == profile}
    result = []
    for group, ok in (("screened", True), ("pending", False)):
        folder = dest/code
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/(group+".zip")
        rows = []
        with ZipFile(path, "x") as archive:
            for clip in ids:
                row = load(run/"results"/clip/(code+".json"))["row"]
                if bool(row["released"]) != ok:
                    continue
                source = run/clip/(row["method"]+".npz")
                scale, method = row["method"].split("/")
                meta = dict(clip=clip, scale=scale, method=method,
                            retry=bool(row["retry"]), changed=bool(row["changed"]))
                blob = package._robot(dict(**meta, sha256=row["exported"]), source.read_bytes())
                if code.endswith("_full"):
                    item = published[clip]
                    if item["group"] != group or blob != (run/item["file"]).read_bytes():
                        raise ValueError("published result mismatch")
                name = clip+".npz"
                archive.writestr(ZipInfo(name), blob, compress_type=ZIP_STORED)
                rows.append(dict(**meta, code=code, file=name, group=group, sha256=hashlib.sha256(blob).hexdigest(),
                                 original=row["exported"], frames=row["frames"], wrist95=row["wrist95"],
                                 ankle95=row["ankle95"], alerts=" ".join(row["alerts"])))
        with ZipFile(path) as archive:
            if archive.namelist() != [r["file"] for r in rows]:
                raise ValueError("package members changed")
            for r in rows:
                blob = archive.read(r["file"])
                if hashlib.sha256(blob).hexdigest() != r["sha256"]:
                    raise ValueError("package readback failed")
                source = run/r["clip"]/r["scale"]/(r["method"]+".npz")
                meta = {k: r[k] for k in ("clip", "scale", "method", "retry", "changed")}
                with (np.load(source, allow_pickle=False) as original,
                      np.load(io.BytesIO(blob), allow_pickle=False) as f):
                    if (set(f.files) != {*package.ARRAYS, "info"} or
                            json.loads(str(f["info"])) != meta):
                        raise ValueError("unexpected archive content")
                    for k in package.ARRAYS:
                        if f[k].dtype != original[k].dtype or not np.array_equal(f[k], original[k]):
                            raise ValueError("changed trajectory values")
        result.extend(rows)
    if len(result) != len(ids) or set(ids) != {r["clip"] for r in result}:
        raise ValueError("incomplete products")
    tables.csv_file(dest/code/"index.csv", result)
    return result


def certify(run, dest, workers=2, *, preregistered=True):
    start = perf_counter()
    ids, signature = verify_header(run, preregistered=preregistered)
    ledgers, times = [], []
    pool = ThreadPoolExecutor if workers == 1 else ProcessPoolExecutor
    with pool(max_workers=workers) as ex:
        jobs = [ex.submit(certify_clip, run, clip, signature) for clip in ids]
        for n, job in enumerate(jobs, 1):
            records, timing = job.result()
            ledgers.extend(records)
            times.append(timing)
            if n % 8 == 0:
                print("verified", n, "work", len(ledgers), "elapsed", round(perf_counter()-start, 1), flush=True)
    dest.mkdir(parents=True, exist_ok=False)
    tables.csv_file(dest/"verified.csv", ledgers)
    tables.csv_file(dest/"elapsed.csv", times)
    files = [r for code in PRODUCTS for r in products(run, dest, ids, code)]
    tables.csv_file(dest/"products.csv", files)
    timing = load(run/"timing.json")
    if timing["signature"] != signature or timing["completed"] != file_hash(run/"complete.json"):
        raise ValueError("mismatched timing source")
    manifest = dict(signature=signature, n=len(ids), work=timing, codes=protocol.CODES, products=PRODUCTS,
                    candidates=len(ledgers), dense=sum(r["replay"] for r in ledgers),
                    position_mm=max(r["position_mm"] for r in ledgers),
                    increment_deg=max(r["increment_deg"] or 0. for r in ledgers),
                    exported=len(files), wall_s=perf_counter()-start,
                    hashes={k.relative_to(dest).as_posix(): file_hash(k) for k in sorted(dest.rglob("*"))
                            if k.is_file()})
    dump(dest/"verified.json", manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != "hashes"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    certify(args.run, args.dest, args.workers)
