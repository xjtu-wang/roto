"""Recompute V0 from frozen targets under a separate, unmodified source checkout."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import roto
from roto.retarget import warm
from roto.retarget.clip import write_npz
from roto.retarget.problem import REPO_ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("human", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--upstream", type=Path, required=True)
    args = p.parse_args()
    if REPO_ROOT != args.upstream.resolve() or hasattr(roto.Solver, "refine"):
        raise RuntimeError("run with an unmodified upstream Python tree before importing roto")
    t0 = time.perf_counter()
    with np.load(args.human, allow_pickle=False) as z:
        src = roto.Source(float(z["fps"]), z["targets"], z["normals"], z["toe"], z["heel"])
    robot = roto.load_robot("unitree_g1")
    problem = roto.problem_from_source(src, robot)
    # Observe the initializer's return by a pass-through wrapper, without changing the SQP input.
    start = []
    original = warm.sequential_warm_start

    def capture(solver):
        q, info = original(solver)
        start.append(q.copy())
        return q, info

    warm.sequential_warm_start = capture
    q, info = roto.solve(problem)
    digest = hashlib.sha256(args.human.read_bytes()).hexdigest()
    write_npz(args.out, q=q, warm=start[0], info=json.dumps(info), input_sha256=digest)
    print(json.dumps(dict(id=args.human.parent.name, frames=len(q), seconds=time.perf_counter() - t0,
                          iters=info["iterations"], reason=info["reason"], solve=info["time_s"])), flush=True)


if __name__ == "__main__":
    main()
