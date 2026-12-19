"""Development-only, full-clip post-SQP controls. Report raw candidates even when a guard would reject them."""
import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from roto.quality.accept import guard
from roto.quality.audit import geometry
from roto.quality.constraints import Modules
from roto.quality.files import dump, export, load
from roto.quality.library import check_record, checked, lock_policy
from roto.quality.metrics import samples, summarize
from roto.quality.refine import Refiner
from roto.quality.report import table
from roto.quality.source import Motion, file_hash
from roto.quality.verify import Verifier
from roto.retarget.clip import versions, write_npz

MODES = {
    "fixed": Modules(),
    "geometry": Modules(geometry=True),
    "support": Modules(support=True),
    "adaptive": Modules(adaptive=True),
    "peaks": Modules(peaks=True),
    "relations": Modules(relations=True),
    "combined": Modules(geometry=True, support=True, adaptive=True, peaks=True, relations=True),
}


def candidate(job):
    args, cfg, key, name, human_hash, start = job
    out = args.out / name / key
    module = MODES[key]
    try:
        g = geometry()
        motion = Motion.load(checked(args.inputs / name / "human.npz", human_hash))
        v = Verifier(g.robot, motion, cfg, g)
        original = load(args.audit / name / (start + ".json"))
        if original["fallback"] or original["input_sha256"] != human_hash:
            raise ValueError("invalid control input")
        first = args.runs / name / (start + ".npz")
        check_record(v, first, original)
        provenance = versions(g.robot)
        stamp = dict(mode=key, modules=asdict(module), versions=provenance, original=file_hash(first),
                     policy=cfg.fingerprint, seconds=args.seconds, max_iter=args.iterations)
        if (out / "control.json").exists():
            rec = load(out / "control.json")
            if rec["config"] != stamp:
                raise FileExistsError("control configuration changed")
            checked(out / "candidate.npz", rec["report"]["export_sha256"])
            checked(out / "trace.npz", rec["trace_sha256"])
            return rec["row"]
        tic = time.perf_counter()
        refiner = Refiner(v, original, 0, len(v.t) - 1, module)
        q, history = refiner.solve(max_iter=args.iterations, deadline=tic + args.seconds)
        elapsed = time.perf_counter() - tic
        path = out / "candidate.npz"
        export(path, q, motion, g.robot, stamp)
        record = v.check(path)
        write_npz(out / "trace.npz", **v.traces)
        reasons = guard(original, record)
        row = dict(id=name, method=key, status=record["status"], seconds=elapsed, steps=len(history),
                   late=elapsed >= args.seconds, accepted_steps=sum(h["accepted"] for h in history),
                   final_step=history[-1]["status"] if history else "none", guards=reasons,
                   alarms=len(record["events"]), **record["metrics"])
        dump(out / "control.json", dict(config=stamp, history=history, report=record, row=row,
                                         trace_sha256=file_hash(out / "trace.npz")))
        return row
    except Exception:
        row = dict(id=name, method=key, status="error", error=traceback.format_exc())
        dump(out / "failure.json", row)
        return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "runs", "audit", "freeze"):
        p.add_argument(name, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--iterations", type=int, default=7)
    p.add_argument("--seconds", type=float, default=90.)
    p.add_argument("--modes", choices=tuple(MODES), nargs="+", default=list(MODES))
    args = p.parse_args()
    freeze = load(args.freeze)
    cfg = lock_policy(args.audit, freeze)
    dev = [(n, r["human"]) for n, r in freeze["records"].items() if r["split"] == "dev"]
    if not dev or args.workers <= 0 or args.seconds <= 0 or args.iterations <= 0:
        p.error("need development clips and positive budgets")
    jobs = [(args, cfg, key, n, h, freeze["start"]) for n, h in dev for key in args.modes]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(candidate, jobs):
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("id", "method", "status")}), flush=True)
    table(args.out / "controls.csv", rows)
    summary = {}
    for key in args.modes:
        results = []
        subset = [r for r in rows if r["method"] == key]
        for row in subset:
            entry = dict(id=row["id"], seconds=row.get("seconds", 0.))
            if row["status"] != "error":
                path = args.out / row["id"] / key
                record = load(path / "control.json")["report"]
                entry.update(record=record, samples=samples(path / "trace.npz", record))
            results.append(entry)
        group = summarize(results, cfg.peak_ratio, set())
        group["late"] = sum(r.get("late", False) for r in subset)
        group["guard_failures"] = sum(bool(r.get("guards")) for r in subset)
        group["stationary"] = sum(r.get("accepted_steps") == 0 for r in subset)
        delays = [abs(p["delay_ms"]) for r in results if "record" in r for p in r["record"]["peaks"]
                  if p["kind"].endswith("_speed")]
        group["phase_p95_ms"] = float(np.percentile(delays, 95)) if delays else None
        summary[key] = group
    dump(args.out / "summary.json", summary)
    if any(r["status"] == "error" for r in rows):
        raise SystemExit("incomplete panel, inspect controls.csv")


if __name__ == "__main__":
    main()
