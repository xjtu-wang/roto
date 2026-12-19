"""Run V0, V1a and V1b before any repair. Each clip is an independent recovery unit."""
import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..retarget import Solver, SqpConfig, load_robot, problem_from_source
from ..retarget.clip import versions, write_npz
from .files import dump, export, load
from .selection import choose, generate
from .source import Motion, file_hash
from .trajectory import difference


def solve_one(human: Path, folder: Path, reference=None):
    t0 = time.perf_counter()
    motion = Motion.load(human)
    r, cfg = load_robot("unitree_g1"), SqpConfig()
    problem = problem_from_source(motion.source, r)
    provenance = versions(r)
    digest = file_hash(human)
    stamp = dict(versions=provenance, input_sha256=digest, scale=motion.meta["scale"], frames=len(motion.time),
                 fps=motion.source.fps, config=asdict(cfg))
    if (folder / "solve.json").exists():
        result = load(folder / "solve.json")
        if (result["input_sha256"] != digest or result["versions"] != provenance or result["config"] != asdict(cfg)
                or bool(reference) != bool(result.get("baseline_check"))):
            raise FileExistsError("different input, code or configuration, use another output directory")
        if all((folder / name).is_file() and file_hash(folder / name) == sha
               for name, sha in result["files"].items()):
            return result
        raise ValueError("incomplete or changed outputs in completed run")
    if provenance["git_dirty"]:
        raise RuntimeError("use a committed checkout for a recorded experiment")
    tic = time.perf_counter()
    solver = Solver(problem, cfg)
    bank = generate(solver)
    generated = time.perf_counter()
    routes, search = choose(solver, bank)
    trace = dict(candidates=bank.q, labels=bank.names, native_pick=bank.native_pick)
    summary = dict(**stamp, id=human.parent.name, group=motion.meta["record"]["group"],
                   split=motion.meta["record"]["split"], dataset=motion.meta["record"]["dataset"],
                   duration_s=motion.time[-1], selection=search, warm_times=bank.times,
                   shared_s=generated - tic, labels=bank.names, methods={})
    files = ["trace.npz"]
    native = native_info = None
    for label in ("v0", "v1a", "v1b"):
        route = routes.get(label)
        fallback = route is not None and route.pick is None
        pick = np.zeros(solver.T, dtype=int) if label == "v0" or fallback else route.pick
        q0 = bank.original if label == "v0" or fallback else bank.q[np.arange(solver.T), pick]
        trace[f"{label}_pick"] = pick
        trace[f"{label}_initial"] = q0
        warm = bank.native_info if label == "v0" else dict(names=bank.names, fallback=fallback,
                                                           cost=route.cost, first_break=route.first_break)
        start = time.perf_counter()
        if fallback:
            q, info = native.copy(), native_info.copy()
        else:
            q, info = Solver(problem, cfg).refine(q0, warm)
        refine = time.perf_counter() - start
        if label == "v0":
            native, native_info = q, info
            if reference:
                with np.load(reference, allow_pickle=False) as z:
                    if str(z["input_sha256"]) != digest:
                        raise ValueError("V0 reference was computed for a different input")
                    baseline = dict(warm_max_abs=float(np.max(np.abs(q0 - solver.restore_ground(z["warm"])))),
                                    refined_max_abs=float(np.max(np.abs(q - z["q"]))),
                                    exact=bool(np.array_equal(q, z["q"])))
                    summary["baseline_check"] = baseline
                    if not baseline["exact"] or baseline["warm_max_abs"] > 0:
                        raise ValueError(f"V0 reference mismatch {baseline}")
        trace[f"{label}_refined"] = q
        total = generated - tic + refine
        if label != "v0":
            total += bank.times["score"] + bank.times[label]
        rec = dict(fallback=fallback, first_break=route.first_break if route else None,
                   pick_cost=route.cost if route else None, switches=int(np.count_nonzero(np.diff(
                       bank.native_pick if label == "v0" else pick))), refine_s=refine, solve_s=total,
                   reason=info["reason"], iterations=info["iterations"], max_violations=info["max_violations"])
        for suffix, pose in (("_initial", q0), ("", q)):
            fname = f"{label}{suffix}.npz"
            export(folder / fname, pose, motion, r, {**({} if suffix else info), **stamp, "method": label,
                                                      "phase": "initial" if suffix else "final", "fallback": fallback})
            files.append(fname)
        with np.load(folder / f"{label}.npz", allow_pickle=False) as z:
            rec["export_max_error"] = float(np.max(np.abs(difference(q, z["qpos"].astype(float)))))
        summary["methods"][label] = rec
    write_npz(folder / "trace.npz", **trace)
    summary["files"] = {name: file_hash(folder / name) for name in files}
    summary["wall_s"] = time.perf_counter() - t0
    dump(folder / "solve.json", summary)
    return summary


def job(args):
    human, out, reference = args
    folder = out / human.parent.name
    try:
        res = solve_one(human, folder, reference)
        return dict(id=res["id"], status="ok", frames=res["frames"], seconds=res["wall_s"])
    except Exception:
        rec = dict(id=human.parent.name, status="failed", error=traceback.format_exc())
        dump(folder / "failure.json", rec)
        return rec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=("dev", "blind", "probe"), required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reference", type=Path)
    p.add_argument("--clip", nargs="+")
    args = p.parse_args()
    names = sorted(args.inputs.glob(f"{args.split}-*/human.npz"))
    if args.clip:
        names = [x for x in names if x.parent.name in args.clip]
    if not names or (args.clip and len(names) != len(set(args.clip))):
        p.error("requested input(s) missing")
    jobs = [(x, args.out, args.reference / (x.parent.name + ".npz") if args.reference else None) for x in names]
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(job, jobs):
            print(json.dumps(result), flush=True)
            failed += result["status"] != "ok"
    if failed:
        raise SystemExit(f"{failed}/{len(names)} failed, retain these clips in the denominator")


if __name__ == "__main__":
    main()
