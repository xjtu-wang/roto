"""Resumable, recording-paired G1 scale study. Separate the common initialization from the compared objectives."""
import argparse
import hashlib
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..quality.files import dump, export, load
from ..quality.source import Motion, file_hash, read
from ..retarget import Solver, SqpConfig, load_robot, problem_from_source, warm
from ..retarget.clip import versions, write_npz
from .soft import CenteredSolver, SoftSolver, Weights
from .targets import SCALES, construct

PRESETS = {
    "plain": Weights(),
    "moderate": Weights(3000., 6000.),
    "firm": Weights(12000., 24000.),
    "center": Weights(12000., 24000.),
    "anchor-center": Weights(12000., 24000.),
    "quadratic": Weights(12000., 24000., floor=1.),
    "strong": Weights(40000., 80000.),
    "stance": Weights(12000., 24000., stance_xy=3200., stance_z=16000., smoothness=2.),
}


def fingerprint(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=1)
def robot():
    return load_robot("unitree_g1")


def source_job(folder, record, args):
    m = read(record, args.manifest.parent, robot(), rig=args.rig, smplx=args.smplx, realtime_fps=args.fps)
    extra = {}
    if "adapter" in m.meta:
        details = m.meta["adapter"]
        expected = args.protocol.get("adapters", {}).get(record["id"])
        if expected and any(details.get(k) != v for k, v in expected.items()):
            raise ValueError("input adapter or model changed during ingestion")
        extra["adapter"] = details
    mappings = construct(m, robot())
    m.save(folder / "human.npz")
    write_npz(folder / "targets.npz", time=m.time, source_frame=m.source_frame, rotations=mappings["native"].rot,
              **{k: v.xyz for k, v in mappings.items()})
    return dict(frames=len(m.time), duration_s=m.time[-1], raw_fps=m.meta["raw_fps"], floor=m.meta["floor"],
                maps={k: v.info for k, v in mappings.items()}, human_sha256=file_hash(folder / "human.npz"),
                targets_sha256=file_hash(folder / "targets.npz"), rig_sha256=m.meta.get("rig_sha256"),
                model_sha256=m.meta.get("model_sha256"), **extra)


def input_motion(root):
    path = root / "human.npz"
    if file_hash(path) != load(root / "input.json")["human_sha256"]:
        raise ValueError("changed human evidence")
    return Motion.load(path)


def run_job(root, record, scale, mode, args):
    m = input_motion(root)
    r = robot()
    goals = construct(m, r)
    plan = goals[scale]
    folder = root / scale
    raw = folder / "initial.npz"
    if mode == "warm":
        sv = Solver(problem_from_source(plan.motion.source, r), SqpConfig())
        q, extra = warm.sequential_warm_start(sv)
        write_npz(raw, qpos=q)
        return dict(warm=extra, initial_sha256=file_hash(raw))
    w = PRESETS[mode]
    if file_hash(raw) != load(folder / "warm.json")["initial_sha256"]:
        raise ValueError("initialization digest mismatch")
    with np.load(raw, allow_pickle=False) as z:
        q0 = z["qpos"]
    start = time.perf_counter()
    if mode == "plain":
        sv = Solver(problem_from_source(plan.motion.source, r), SqpConfig(max_iter=args.iterations))
    elif mode in ("center", "anchor-center"):
        sv = CenteredSolver(r, plan, w, human=m, max_iter=args.iterations, by_anchor=mode == "anchor-center")
    else:
        sv = SoftSolver(r, plan, w, human=m, max_iter=args.iterations)
    q, info = sv.refine(q0)
    seconds = time.perf_counter() - start
    stamp = dict(id=record["id"], method=mode, scale=scale, weights=asdict(w), config=info["config"],
                 version=args.version, human_sha256=load(root / "input.json")["human_sha256"])
    file = folder / (mode + ".npz")
    export(file, q, m, r, stamp)
    return dict(**stamp, solver=info, solve_s=seconds, output_sha256=file_hash(file))


def task(record, scale, mode, args):
    start = time.perf_counter()
    tag = record["id"]
    root = args.out / tag
    folder = root if mode == "input" else root / scale
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (mode + ".json")
    protocol = args.protocol
    if "adapters" in protocol:
        # The complete batch is fingerprinted in settings.json. Keep per-clip receipts linear in
        # the number of recordings instead of copying every recording's hashes to every other clip.
        adapters = protocol["adapters"]
        protocol = dict(protocol, adapters={tag: adapters[tag]} if tag in adapters else {})
    key = dict(input_record=record, stage=mode, mapping=scale, protocol=protocol)
    if mode != "input":
        spec = load(root / "input.json")
        if spec["input_record"] != record or spec["protocol"]["fps"] != args.fps:
            raise ValueError("motion and manifest differ")
        key["source_hash"] = spec["human_sha256"]
    if path.exists():
        cached = load(path)
        if any(cached.get(k) != v for k, v in key.items()):
            raise FileExistsError(f"incompatible job: {path}")
        dependencies = ({"human": "human_sha256", "targets": "targets_sha256"} if mode == "input" else
                        {"initial": "initial_sha256"} if mode == "warm" else {mode: "output_sha256"})
        for name, field in dependencies.items():
            if file_hash(folder / (name + ".npz")) != cached[field]:
                raise ValueError(f"damaged product: {path}")
        return dict(clip=tag, scale=scale, stage=mode, reused=True)
    result = source_job(folder, record, args) if mode == "input" else run_job(root, record, scale, mode, args)
    wall = time.perf_counter() - start
    dump(path, dict(**key, **result, elapsed_s=wall))
    return dict(clip=tag, scale=scale, stage=mode, seconds=round(wall, 3),
                iters=result.get("solver", {}).get("iterations"), frames=result.get("frames"))


def records(args):
    rows = load(args.manifest)
    if not isinstance(rows, list) or any(not isinstance(r, dict) or "split" not in r
                                         or not isinstance(r.get("id"), str) for r in rows):
        raise ValueError("expected a JSON array of recording objects with id and split")
    selected = [r for r in rows if r["split"] == args.split and (not args.ids or r["id"] in args.ids)]
    if not selected or len({r["id"] for r in selected}) != len(selected):
        raise ValueError("missing or duplicate clip IDs")
    if args.ids and {r["id"] for r in selected} != set(args.ids):
        raise ValueError("unknown clip ID")
    if any(Path(r["id"]).name != r["id"] or r["id"] in ("", ".", "..") for r in selected):
        raise ValueError("invalid clip ID")
    default = getattr(args, "config", None)
    applied = False
    for r in selected:
        if "config" in r or default and "dataset" not in r:
            r.setdefault("dataset", "custom")
        if r.get("dataset") == "custom":
            if default and "config" not in r:
                r["config"] = os.path.relpath(default.resolve(), args.manifest.parent.resolve())
                applied = True
            if not isinstance(r.get("config"), str) or not r["config"]:
                raise ValueError(f"{r['id']}: custom recording needs a config")
        elif "config" in r:
            raise ValueError(f"{r['id']}: config conflicts with a built-in dataset")
        if (not isinstance(r.get("path"), str) or not isinstance(r.get("sha256"), str)
                or r.get("dataset") not in ("boneseed", "lafan", "amass", "custom", "motion")):
            raise ValueError("expected dataset, recording path and SHA-256")
        if (type(r.get("start", 0)) is not int or r.get("start", 0) < 0 or r.get("count") is not None
                and (type(r["count"]) is not int or r["count"] < 1)):
            raise ValueError(f"{r['id']}: invalid frame range")
        r.setdefault("scene", "flat")
        r.setdefault("group", "unspecified")
        r.setdefault("action", Path(r["path"]).stem)
    if default and not applied:
        raise ValueError("--config unused: selected rows already specify an adapter or a built-in dataset")
    return selected


def execute(fn, jobs, workers):
    start = time.perf_counter()
    errors = 0
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, *job): job[0]["id"] for job in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                results.append(f.result())
                print(json.dumps(dict(done=i, total=len(jobs), **results[-1])), flush=True)
            except Exception:
                errors += 1
                print("failed", futures[f], traceback.format_exc(), flush=True)
    print(json.dumps(dict(total=len(jobs), errors=errors, wall_s=time.perf_counter() - start)), flush=True)
    if errors:
        raise SystemExit(1)
    return results


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "test", "blind", "probe"], required=True)
    p.add_argument("--ids", nargs="+")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--scales", choices=SCALES, nargs="+", default=SCALES)
    return p


def main():
    p = parser()
    p.add_argument("--rig", type=Path)
    p.add_argument("--smplx", type=Path)
    p.add_argument("--fps", type=int, default=120, choices=(30, 60, 120))
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--stages", choices=["input", "warm", *PRESETS], nargs="+", required=True)
    args = p.parse_args()
    if args.iterations < 1:
        p.error("iterations must be positive")
    rows = records(args)
    args.version = versions(robot())
    if args.version["git_dirty"]:
        p.error("use a clean commit to run recorded experiments")
    for stages in (["input"], ["warm"], [m for m in args.stages if m in PRESETS]):
        modes = [m for m in stages if m in args.stages]
        if not modes:
            continue
        args.protocol = dict(version=args.version, fps=args.fps, max_iter=args.iterations)
        if "input" in modes:
            args.protocol["rig"] = file_hash(args.rig) if args.rig else None
        print(json.dumps(dict(modes=modes, protocol=args.protocol)), flush=True)
        scales = ["common"] if "input" in modes else args.scales
        execute(task, [(r, s, m, args) for r in rows for s in scales for m in modes], args.workers)


if __name__ == "__main__":
    main()
