"""Test local re-seeding on development branch hypotheses before repairing unrelated geometry.

This is a diagnostic control. Re-run whole exports, inspect the rapidity inside each span, and keep
the trial evidence separate from admission. A disappearing hypothesis is not a confirmed repair.
"""
import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from roto.quality.accept import active, compare, windows
from roto.quality.audit import geometry
from roto.quality.constraints import Modules
from roto.quality.files import dump, export, load
from roto.quality.library import check_record, checked, lock_policy
from roto.quality.refine import Refiner
from roto.quality.repair import local_path
from roto.quality.report import table
from roto.quality.source import Motion
from roto.quality.verify import CHAINS, Verifier, angle
from roto.retarget.clip import versions


def interval(event, time_s):
    end = event["peak"]
    length = event["value"] / event["evidence"]["rate"]
    t = time_s[end] - length
    start = int(np.argmin(np.abs(time_s - t)))
    if start >= end or abs(time_s[start] - t) > 1.e-6:
        raise ValueError("inconsistent branch interval")
    return start, end


def motion_evidence(v, e):
    """Report actual per-frame travel inside the interval, including out-and-back motion."""
    i, j = interval(e, v.t)
    part = e["part"]
    _, source = CHAINS[part]
    points = v.motion.joints[i:j + 1, source]
    frames = v.motion.frames[i:j + 1, source]
    dt = np.diff(v.t[i:j + 1])
    path = np.linalg.norm(np.diff(points, axis=0), axis=2)
    angular = angle(frames[:-1], frames[1:])
    return dict(first=i, last=j, part=part, joint=e["evidence"]["joint"],
                source_tip_travel_m=path[:, -1].sum(), source_max_m_s=(path / dt[:, None]).max(),
                source_max_rad_s=(angular / dt[:, None]).max(), source_angular_path=angular.sum(0).max(),
                source_net_m_s=e["evidence"]["human_speed"], source_net_rad_s=e["evidence"]["human_angular_speed"])


def travel(v, e, q):
    """Track the same hinge, plus the worst equal-duration excursion nearby, to catch displaced peaks."""
    i, j = interval(e, v.t)
    column = v.g.model.joint(e["evidence"]["joint"]).qposadr[0]
    x = q[:, column]
    radius = round(.4 * v.fps)
    left, right = max(0, i - radius), min(len(x), j + radius + 1)
    d = np.abs(x[left + j - i:right] - x[left:right - (j - i)])
    return dict(excursion_rad=abs(x[j] - x[i]), nearby_rad=d.max(), nearby_start=left + int(d.argmax()),
                rate_rad_s=np.max(np.abs(np.diff(x[i:j + 1])) / np.diff(v.t[i:j + 1])))


def diagnose(job):
    name, args, cfg = job
    origin = args.runs / name
    audit = args.audit / name
    out = args.out / name
    r = load(audit / "v0.json")
    raw = checked(args.inputs / name / "human.npz", r["input_sha256"])
    motion = Motion.load(raw)
    if motion.meta["record"]["split"] not in ("dev", "probe"):
        raise ValueError("this probe uses development recordings only")
    geo = geometry()
    v = Verifier(geo.robot, motion, cfg, geo)
    first = origin / "v0.npz"
    original = check_record(v, first, r)
    groups = [b for b in windows(original, v.fps) if b["family"] == "branch"]
    out.mkdir(parents=True, exist_ok=False)
    provenance, rows, trials = versions(v.robot), [], []
    control = args.control / name / "continue"
    log = load(control / "attempts.json")
    if log["budget_s"] != args.seconds or log["mode"] != "continue":
        raise ValueError("unmatched control budget")
    baseline = load(args.control / name / "config.json")
    if baseline["original"] != original["export_sha256"] or baseline["policy"] != cfg.fingerprint:
        raise ValueError("different continuation input")

    def record(e, tag, q, report=None, **extra):
        present = bool(active(report["events"], [e])) if report else None
        rows.append(dict(id=name, event=e["id"], stage=tag, flagged=present, **motion_evidence(v, e),
                         **travel(v, e, q), **extra))

    targets = [e for block in groups for e in block["events"]]
    for method in ("v0", "v1a", "v1b"):
        for suffix in ("_initial", ""):
            tag = method + suffix
            report = load(audit / (tag + ".json"))
            with np.load(checked(origin / (tag + ".npz"), report["export_sha256"])) as z:
                q = z["qpos"].astype(float)
            for e in targets:
                record(e, tag, q, report)
    path = checked(control / "best.npz", log["final_hash"])
    continued = copy.copy(v)
    before = check_record(continued, path, load(control / "best.json"))
    for e in targets:
        record(e, "continue", continued.r.q, before, seconds=log["seconds"], retained=log["retained"])
    begin = time.perf_counter()
    deadline = begin + args.seconds
    for number, block in enumerate(groups):
        for expand in (0., .32):
            if time.perf_counter() >= deadline:
                break
            pad = int(round(expand * v.fps))
            a, b = max(0, block["first"] - pad), min(len(v.t) - 1, block["last"] + pad)
            events = block["events"]
            name_local = f"local-{number:02d}-{pad:02d}"
            ref = Refiner(v, original, a, b, Modules(geometry=True))
            seed, route = local_path(ref, events[0]["part"])
            log = dict(name=name_local, start=a, stop=b, targets=[e["id"] for e in events], route=route)
            trials.append(log)
            if seed is None:
                log.update(accepted=False, reasons=["disconnected"])
                continue
            for e in events:
                record(e, name_local + "_seed", seed)
            q, history = ref.solve(initial=seed, max_iter=7, deadline=deadline)
            log.update(history=history)
            if time.perf_counter() >= deadline:
                log.update(accepted=False, reasons=["time_limit"])
                break
            dest = out / (name_local + ".npz")
            export(dest, q, motion, v.robot, dict(window=[a, b], versions=provenance, mode="diagnostic",
                   parent_sha256=original["export_sha256"]), frozen=(first, a, b))
            trial = copy.copy(v)
            report = trial.check(dest)
            dump(dest.with_suffix(".json"), report)
            verdict = compare(original, original, report, events, replay=trial)
            if time.perf_counter() >= deadline:
                verdict["accepted"] = False
                verdict["reasons"].append("time_limit")
            log.update(verdict)
            for e in events:
                record(e, name_local, trial.r.q, report, guard_accepted=verdict["accepted"],
                       reasons=verdict["reasons"], seconds=time.perf_counter() - begin)
            if verdict["accepted"]:
                break
    dump(out / "trials.json", dict(clip=name, versions=provenance, budget=args.seconds,
         elapsed=time.perf_counter() - begin, policy=cfg.fingerprint, trials=trials, events=targets, admitted=False))
    table(out / "evidence.csv", rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("inputs", "runs", "audit", "control", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--seconds", type=float, default=120.)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    cfg = lock_policy(args.audit)
    names = [f.parent.name for f in sorted(args.audit.glob("*/v0.json"))
             if any(e["kind"] == "branch" for e in load(f)["events"])]
    if not names or args.out.exists() or not 0 < args.seconds < np.inf:
        p.error("need development hypotheses, a positive time budget and a fresh output folder")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(diagnose, [(n, args, cfg) for n in names]):
            rows.extend(result)
            print(json.dumps(dict(id=result[0]["id"], rows=len(result))), flush=True)
    table(args.out / "evidence.csv", rows)


if __name__ == "__main__":
    main()
