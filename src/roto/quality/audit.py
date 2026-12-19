"""Batch replay of frozen exported clips. Output directories are bound to a policy and verifier implementation."""
import argparse
import hashlib
import json
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..retarget import load_robot
from ..retarget.clip import write_npz
from .evidence import Policy
from .files import dump, load
from .replay import Geometry
from .source import Motion, file_hash
from .verify import CHAINS, Verifier


def fingerprint(cfg):
    files = ["audit", "verify", "evidence", "replay", "trajectory", "source"]
    return dict(policy=asdict(cfg), sha256=cfg.fingerprint,
                implementation={name: file_hash(Path(__file__).with_name(name + ".py")) for name in files})


def freeze(out, policy):
    lock = out / "policy.json"
    current = fingerprint(policy)
    if lock.is_file():
        if load(lock) != current:
            raise FileExistsError("verifier changed, preserve previous reports and choose a new directory")
    else:
        dump(lock, current)


@lru_cache(maxsize=1)
def geometry():
    return Geometry(load_robot("unitree_g1"))


def verify_one(args):
    human, runs, out, methods, cfg = args
    name = human.parent.name
    folder = runs / name
    target = out / name
    try:
        motion = Motion.load(human)
        geo = geometry()
        verifier = Verifier(geo.robot, motion, cfg, geo)
        solved = load(folder / "solve.json")
        if file_hash(human) != solved["input_sha256"]:
            raise ValueError("human target file changed since solve")
        result = {}
        for method in methods:
            path = folder / (method + ".npz")
            report = target / (method + ".json")
            data = target / (method + ".npz")
            sha = file_hash(path)
            if solved["files"][path.name] != sha:
                raise ValueError(f"export file modified after solve {path}")
            if report.exists() and data.exists():
                record = load(report)
                if (record["export_sha256"] != sha or record["policy"] != cfg.fingerprint
                        or record["model_sha256"] != verifier.model_hash or record["input_sha256"] != file_hash(human)
                        or record["trace_sha256"] != file_hash(data)):
                    raise FileExistsError("changed evidence in existing audit")
            else:
                record = verifier.check(path)
                write_npz(data, **verifier.traces)
                record.update(input_sha256=solved["input_sha256"], trace_sha256=file_hash(data))
                # Solver provenance is attached *after* the independent checks. A fallback can never be promoted.
                key = method.removesuffix("_initial")
                record["fallback"] = solved["methods"][key]["fallback"]
                if record["fallback"]:
                    record["status"] = "unresolved"
                dump(report, record)
            result[method] = [record["status"], len(record["events"])]
        return dict(id=name, status="ok", methods=result)
    except Exception:
        error = dict(id=name, status="failed", error=traceback.format_exc())
        dump(target / "failure.json", error)
        return error


def calibrate(out, names):
    """Candidate thresholds only, never feed these percentiles back to a scored clip."""
    if any(not p.parent.name.startswith("dev-") for p in names):
        raise ValueError("calibration requires the development split")
    values = {key: {k: [] for k in ("velocity", "acceleration", "source_speed", "quiet_acceleration")}
              for key in CHAINS}
    errors = []
    for human in names:
        with np.load(out / human.parent.name / "v0.npz") as z:
            errors.extend(z["end_mm"].ravel())
            for key, (ids, _) in CHAINS.items():
                acc = np.abs(z["joint_acc"][:, ids]).max(1)
                values[key]["velocity"].extend(np.abs(z["qvel"][:, 6:][:, ids]).max(1))
                values[key]["acceleration"].extend(acc)
                values[key]["quiet_acceleration"].extend(acc[z[key + "_quiet"]])
                values[key]["source_speed"].extend(z[key + "_source_speed"])
    quantiles = [50, 90, 95, 99, 99.9, 100]

    def stats(v):
        return np.percentile(v, quantiles) if len(v) else []

    dump(out / "calibration.json", dict(quantiles=quantiles, end_mm=stats(errors),
         chains={k: {x: stats(v) for x, v in entries.items()} for k, entries in values.items()}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=("dev", "probe", "blind"), required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--stages", action="store_true", help="also verify warm exports")
    p.add_argument("--policy", type=Path)
    args = p.parse_args()
    if args.calibrate and args.split != "dev":
        p.error("only development clips may be used to calibrate")
    cfg = Policy(**load(args.policy)) if args.policy else Policy()
    freeze(args.out, cfg)
    names = sorted(args.inputs.glob(f"{args.split}-*/human.npz"))
    if not names:
        p.error("no matching source files")
    methods = ["v0"] if args.calibrate else ["v0", "v1a", "v1b"]
    if args.stages:
        methods += [m + "_initial" for m in methods]
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(verify_one, [(x, args.runs, args.out, methods, cfg) for x in names]):
            print(json.dumps(result), flush=True)
            failed += result["status"] != "ok"
    if failed:
        raise SystemExit(f"{failed}/{len(names)} replay failures")
    if args.calibrate:
        calibrate(args.out, names)
    print(hashlib.sha256((args.out / "policy.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
