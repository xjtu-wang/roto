"""A development-only arm velocity ablation on exported branch hypotheses. Never writes the accepted library."""
import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from roto.quality.accept import compare
from roto.quality.audit import geometry
from roto.quality.compensation import ArmTasks, arm_metrics, cautions, slow_arm
from roto.quality.constraints import Modules
from roto.quality.files import dump, export, load
from roto.quality.library import check_record, checked, lock_policy
from roto.quality.refine import Refiner
from roto.quality.report import table
from roto.quality.source import Motion
from roto.quality.verify import Verifier
from roto.retarget.clip import versions


def job(params):
    args, cfg, event = params
    name, part = event["clip"], event["part"]
    d = args.out / name / event["id"]
    baseline = load(args.audit / name / "v0.json")
    geo = geometry()
    motion = Motion.load(checked(args.inputs / name / "human.npz", baseline["input_sha256"]))
    if motion.meta["record"]["split"] not in ("dev", "probe"):
        raise ValueError("this ablation uses development recordings only")
    v = Verifier(geo.robot, motion, cfg, geo)
    source = args.runs / name / "v0.npz"
    original = check_record(v, source, baseline)
    pad = round(.57 * v.fps)
    a, b = max(0, event["start"] - pad), min(len(v.t) - 1, event["stop"] + pad)
    base = dict(id=name, event=event["id"], part=part, peak=event["peak"], first=a, last=b, protect=args.protect)
    before = arm_metrics(v, event, a, b)
    screened = slow_arm(v, event)
    records = [dict(**base, method="v0", screened=screened, **before)]
    if not screened:
        return records
    meta = dict(versions=versions(v.robot), mode="diagnostic", parent_sha256=original["export_sha256"],
                policy=cfg.fingerprint, window=[a, b], target=event["id"], protect=args.protect)
    t0 = time.perf_counter()
    for weight in args.weights:
        start = time.perf_counter()
        file = d / f"weight-{weight:g}.npz"
        ref = Refiner(v, original, a, b, Modules(geometry=True, endpoints=args.protect, relations=args.protect))
        ref.tasks = ArmTasks(ref, original, part, weight)
        q, history = ref.solve(max_iter=10, deadline=t0 + args.seconds)
        if time.perf_counter() >= t0 + args.seconds:
            records.append(dict(**base, method=file.stem, screened=True, accepted=False, reasons=["time_limit"]))
            break
        export(file, q, motion, v.robot, dict(**meta, weight=weight), frozen=(source, a, b))
        trial = copy.copy(v)
        report = trial.check(file)
        check = compare(original, original, report, [event], replay=trial)
        after = arm_metrics(trial, event, a, b)
        reasons = check["reasons"] + cautions(before, after)
        if time.perf_counter() >= t0 + args.seconds:
            reasons.append("time_limit")
        row = dict(**base, method=file.stem, screened=True, **after, accepted=not reasons, reasons=reasons,
                   seconds=time.perf_counter() - start, cleared=check["cleared"])
        dump(file.with_suffix(".json"), dict(record=report, result=row, history=history, admitted=False))
        records.append(row)
        if "time_limit" in reasons:
            break
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("inputs", "runs", "audit", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--seconds", type=float, default=120., help="per isolated event, all three candidates")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--weights", type=float, nargs="+", default=[0., 12., 24.])
    parser.add_argument("--protect", action="store_true", help="add the existing endpoint and relation terms")
    args = parser.parse_args()
    cfg = lock_policy(args.audit)
    events = [e for f in sorted(args.audit.glob("*/v0.json")) for e in load(f)["events"] if e["kind"] == "branch"]
    if (not events or args.out.exists() or not 0 < args.seconds < np.inf or len(args.weights) > 3
            or any(not 0 <= w < np.inf for w in args.weights)
            or len({f"{w:g}" for w in args.weights}) < len(args.weights)):
        parser.error("need a fresh output folder, branch hypotheses and up to three distinct nonnegative weights")
    args.out.mkdir(parents=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(job, [(args, cfg, e) for e in events]):
            rows.extend(result)
            print(json.dumps({k: result[0][k] for k in ("id", "peak", "screened")}), flush=True)
    table(args.out / "results.csv", rows)
    dump(args.out / "results.json", rows)


if __name__ == "__main__":
    main()
