"""Retarget and independently verify one full, flat-ground recording on Unitree G1."""
import argparse
import json
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from ..retarget import Solver, SqpConfig, load_robot, problem_from_source
from ..retarget.clip import versions, write_npz
from .audit import freeze
from .evidence import Policy
from .files import dump, export, load
from .library import admitted, check_history, check_record, checked
from .repair import run_arm
from .selection import choose, generate
from .source import Motion, file_hash, read
from .verify import Verifier


def solve(motion, robot, method, out):
    """Use the same native initialization and SQP as the study. Skip the extra path scoring in V0."""
    start = time.perf_counter()
    problem, cfg = problem_from_source(motion.source, robot), SqpConfig()
    solver = Solver(problem, cfg)
    bank = generate(solver)
    pick = np.zeros(len(motion.time), dtype=int)
    diag, fallback = {}, False
    if method != "v0":
        choices, diag = choose(solver, bank)
        route = choices[method]
        fallback = route.pick is None
        diag.update(first_break_method=route.first_break, objective=route.cost)
        if not fallback:
            pick = route.pick
    native = method == "v0" or fallback
    initial = bank.original if native else bank.q[np.arange(len(pick)), pick]
    warm = bank.native_info if native else dict(names=bank.names, **diag)
    q, info = Solver(problem, cfg).refine(initial, warm)
    elapsed = time.perf_counter() - start
    provenance = versions(robot)
    trace = dict(candidates=bank.q, labels=bank.names, native_pick=bank.native_pick, pick=pick,
                 initial=initial, refined=q)
    write_npz(out / "trace.npz", **trace)
    stamp = dict(versions=provenance, input_sha256=file_hash(out / "human.npz"), method=method, fallback=fallback)
    export(out / "initial.npz", initial, motion, robot, stamp)
    export(out / "original.npz", q, motion, robot, {**info, **stamp})
    dump(out / "solve.json", dict(**stamp, config=asdict(cfg), labels=bank.names, selection=diag,
                                   warm_times=bank.times, solve_s=elapsed, stop=info["reason"],
                                   iterations=info["iterations"]))
    return provenance, fallback


def process(path, out, *, dataset, rig=None, smplx=None, start_frame=0, frames=None, scene="flat", method="v0",
            seconds=45., repair=True):
    """A new folder for each invocation. Only a successful dense replay can produce library/<stem>.npz."""
    path, out = Path(path), Path(out)
    if method not in ("v0", "v1a", "v1b") or seconds <= 0 or not np.isfinite(seconds):
        raise ValueError("choose v0, v1a or v1b and a positive time cap")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError("choose a new output directory to preserve previous exports")
    if dataset == "amass" and smplx is None:
        raise ValueError("AMASS needs --smplx containing the SMPL-X identity files")
    if dataset == "boneseed" and rig is None:
        raise ValueError("BONES-SEED needs --rig from roto prepare")
    name = path.stem
    robot, cfg = load_robot("unitree_g1"), Policy()
    row = dict(id=name, dataset=dataset, scene=scene, path=path.name, start=start_frame, count=frames,
               sha256=file_hash(path))
    read(row, path.parent, robot, rig=rig, smplx=smplx).save(out / "human.npz")
    motion = Motion.load(out / "human.npz")
    freeze(out, cfg)
    provenance, fallback = solve(motion, robot, method, out)
    v = Verifier(robot, motion, cfg)
    dump(out / "initial.json", v.check(out / "initial.npz"))
    first = out / "original.npz"
    original = v.check(first)
    dump(out / "original.json", original)
    selected = first
    if repair and not fallback and original["events"] and v.evidence.known:
        folder = out / "targeted"
        arm = run_arm(v, original, first, folder, "targeted", seconds, provenance)
        check_history(first, folder, arm)
        selected, expected = folder / "best.npz", load(folder / "best.json")
    else:
        expected = original
    best = out / "best.npz"
    shutil.copyfile(selected, best)
    final = check_record(v, best, expected)
    dump(out / "best.json", final)
    write_npz(out / "replay.npz", **v.traces)
    dense_cfg = replace(cfg, min_substeps=16, max_substeps=16)
    dense = Verifier(robot, motion, dense_cfg, v.g).check(best)
    dump(out / "dense.json", dense)
    ok = admitted(original, final, dense, fallback)
    library = out / "library" / (name + ".npz")
    if ok:
        library.parent.mkdir()
        shutil.copyfile(best, library)
        checked(library, final["export_sha256"])
    status = ("pass" if ok else "unresolved" if fallback else
              "failed" if "failed" in (final["status"], dense["status"]) else "review")
    result = dict(clip=name, method=method, status=status, fallback=fallback, frames=len(motion.time),
                  alarms_before=len(original["events"]), alarms_after=len(final["events"]),
                  dense_alarms=len(dense["events"]), admitted=ok, best=str(best),
                  accepted=str(library) if ok else None)
    dump(out / "result.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--dataset", required=True, choices=("boneseed", "lafan", "amass"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rig", type=Path)
    p.add_argument("--smplx", type=Path)
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--frames", type=int)
    p.add_argument("--scene", choices=("flat", "unknown"), default="flat")
    p.add_argument("--method", choices=("v0", "v1a", "v1b"), default="v0")
    p.add_argument("--seconds", type=float, default=45.)
    p.add_argument("--no-repair", action="store_false", dest="repair")
    args = p.parse_args()
    try:
        result = process(**vars(args))
    except (ValueError, OSError) as error:
        p.error(str(error))
    print(json.dumps(result, ensure_ascii=False))
    if not result["admitted"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
