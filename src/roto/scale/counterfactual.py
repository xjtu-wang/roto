"""Executable controls with known FK truth, including redundant solutions that agree at the wrist."""
import argparse
from pathlib import Path

import mujoco
import numpy as np

from .. import kin
from ..quality.files import dump
from ..quality.replay import Geometry
from ..quality.source import Motion
from ..retarget.clip import versions, write_npz
from ..retarget.problem import Source
from .controls import elbow_orbit
from .local import body_poses
from .routes import choose, energies, expand
from .soft import SoftSolver
from .study import PRESETS, robot
from .targets import JOINT_IDS, Mapping


def known(robot, q, fps=120.):
    """Generate a strict target from a G1 trajectory. No human binding, scales or floor shifts are estimated."""
    model = kin.load_model(robot.model_path)
    d = mujoco.MjData(model)
    slots = robot.slots
    bid = np.array([model.body(n).id for n in slots["body_names"]])
    pos = np.empty((len(q), len(bid), 3))
    normal = np.empty_like(pos)
    for t, x in enumerate(q):
        kin.forward(model, d, x)
        axes = d.xmat.reshape(-1, 3, 3)
        pos[t] = kin.point_positions(d.xpos, axes, bid, slots["local_pos"])[0]
        normal[t] = kin.point_offsets(axes, bid, slots["local_normals"])
    bodies, rot = body_poses(robot, q)
    xyz = np.zeros((len(q), 22, 3))
    xyz[:, JOINT_IDS] = bodies
    frames = np.tile(np.eye(3), (len(q), 22, 1, 1))
    frames[:, JOINT_IDS] = rot
    src = Source(fps, pos, normal, xyz[:, 7:9], xyz[:, 7:9])
    meta = dict(scale=1., raw_fps=fps, record=dict(scene="flat", id="known"),
                floor=dict(n_stance_frames=len(q)))
    motion = Motion(src, xyz, frames, np.arange(len(q)), meta)
    return Mapping("known", motion, xyz, rot, {})


def staggered(robot):
    """Two trajectories each contain a different injected switch. A third path restores missing coverage."""
    n = 181
    real = np.tile(robot.bind_qpos, (n, 1))
    real[:, 2] = .80
    real[:, 22:25] = [-1.05, 1.85, -1.05]
    paths = np.repeat(real[:, None], 3, axis=1)
    for i, start in enumerate((20, 105)):
        step = np.interp(np.arange(n) - start, [0, 15, 30, 45], [0., 2.1, 2.1, 0.])
        paths[:, i, [22, 24]] += step[:, None]
    target = known(robot, real)
    sv = SoftSolver(robot, target, PRESETS["firm"])
    nodes = np.arange(0, n, 5)
    q = paths[nodes]
    costs = energies(sv, target.motion, target, nodes, q)
    results = []
    for k in (1, 2, 3):
        for whole in (True, False):
            route = choose(costs, k, whole)
            picked = q[np.arange(len(nodes)), route.pick]
            path = expand(sv.model, picked, nodes, target.motion.time)
            results.append(dict(paths=k, whole=whole, objective=route.cost,
                                max_error_rad=np.max(np.abs(path[:, 7:] - real[:, 7:])),
                                switches=int(np.count_nonzero(np.diff(route.pick))), picks=route.pick))
    return paths, results


def elbow_pair(r, n=160):
    orbit = elbow_orbit(r)
    # The two static endpoints are both clear of the original collision margin.
    orbit[:, 22] -= 1.6
    return np.tile(orbit[0], (n, 1)), np.tile(orbit[-1], (n, 1))


def static_trials(r, root, modes):
    from .motion import COSTS, MotionSolver
    geom = Geometry(r)
    truth, bad = elbow_pair(r)
    target = known(r, truth)
    cases = []
    write_npz(root / "elbow.npz", truth=truth, bad=bad)
    for name, q0 in (("other", bad), ("matched", truth)):
        for mode in modes:
            sv = MotionSolver(r, target, COSTS[mode], human=target.motion, seed=q0, max_iter=16)
            def value(q):
                return sv.evaluate(q).merit(sv.cfg) / len(q)
            q, info = sv.refine(q0)
            x, _ = body_poses(r, q)
            row = dict(mode=mode, seed=name, cost_truth=value(truth), cost_other=value(bad),
                       initial_clearance_mm=geom.forward(q0[0])[1] * 1000, solver=info["reason"],
                       trust=sv.trust[len(q)//2, 15] if hasattr(sv, "trust") else None,
                       error_rad=np.max(np.abs(q[:, 22:29] - truth[:, 22:29])),
                       elbow_mm=1000*np.mean(np.linalg.norm(x[:, 10] - target.xyz[:, 18], axis=1)),
                       wrist_mm=1000*np.mean(np.linalg.norm(x[:, 12] - target.xyz[:, 20], axis=1)))
            write_npz(root / f"{name}-{mode}.npz", qpos=q)
            cases.append(row)
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--methods", nargs="+", default=["body", "prior"])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    r = robot()
    paths, rows = staggered(r)
    write_npz(args.out / "staggered.npz", paths=paths)
    trials = static_trials(r, args.out, args.methods)
    dump(args.out / "report.json", dict(version=versions(r), staggered=rows, static=trials))
    for row in trials:
        print(row)


if __name__ == "__main__":
    main()
