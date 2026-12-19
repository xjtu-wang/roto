"""Counterfactual G1 branch controls. Source and robot share a global transform in every paired trial."""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .. import kin
from ..quality.evidence import Policy
from ..quality.files import dump
from ..quality.verify import angle, branch_signal
from ..retarget import load_robot
from ..retarget.clip import write_npz
from .local import REVIEW, robot_chain, windows


def elbow_orbit(robot):
    """G1 redundancy test. Sweep the left elbow around the shoulder-wrist axis while holding the wrist in place."""
    m = kin.load_model(robot.model_path)
    d = mujoco.MjData(m)
    q = robot.bind_qpos.copy()
    q[2] = .796
    q[22:29] = [-.1, .45, -.2, .45, .1, 0., 0.]
    ids = [m.body("left_" + n + "_link").id for n in ("shoulder_roll", "elbow", "wrist_yaw")]
    kin.forward(m, d, q)
    shoulder, elbow, wrist = d.xpos[ids].copy()
    orientation = d.xmat[ids[2]].copy()
    u = wrist - shoulder
    u /= np.linalg.norm(u)
    elbow_axis = shoulder + u * ((elbow - shoulder) @ u)
    lo, hi = m.jnt_range[16:23].T
    base = q.copy()
    tracks = []
    for sign in (-1., 1.):
        prev = base[22:29].copy()
        poses = [base]
        for theta in np.linspace(0, np.pi/3, 21)[1:]:
            e = elbow_axis + Rotation.from_rotvec(sign * theta * u).apply(elbow - elbow_axis)
            def residual(arm):
                q[22:29] = arm
                kin.forward(m, d, q)
                return np.r_[40. * (d.xpos[ids[2]] - wrist), d.xpos[ids[1]] - e,
                             .015 * (d.xmat[ids[2]] - orientation), .001 * (arm - prev)]
            x = least_squares(residual, prev, bounds=(lo, hi), max_nfev=25, ftol=1e-9)
            q[22:29] = prev = x.x
            poses.append(q.copy())
        tracks.append(np.array(poses))
    return np.concatenate((tracks[0][::-1], tracks[1][1:]))


def signals(robot, reference, altered, time, part):
    from .local import body_poses
    s0, r0 = body_poses(robot, reference), body_poses(robot, altered)
    src, actual = robot_chain(*s0, part), robot_chain(*r0, part)
    ids = [8, 10, 12] if part == "left_arm" else [2, 4, 6]
    js = slice(22, 29) if part == "left_arm" else slice(7, 13)
    score = []
    step = max(1, round(1 / (time[1] - time[0]) / 30))
    for k in range(step):
        a = slice(k, None, step)
        raw, _ = branch_signal(altered[a, js], s0[0][a][:, ids], s0[1][a][:, ids],
                               r0[0][a][:, ids], time[a], Policy())
        score.append(raw.max())
    rows = windows(altered[:, js], src, actual, time)
    local = [e for e in rows if e["reason"] == "local"]
    dot = np.sum(src.bend()[0] * actual.bend()[0], axis=1)
    return dict(world_rad=max(score), world=bool(max(score) >= 1.5),
                local_rad=max((e["excursion"] for e in local), default=0.), local=bool(local),
                augmented=any(e["reason"] in REVIEW for e in rows),
                excess_rad=max((e["extra_rad"] for e in rows), default=0.),
                joint_rate=np.max(np.abs(np.diff(altered[:, js], axis=0)) / np.diff(time)[:, None]),
                tip_mm=1e3*np.max(np.linalg.norm(actual.xyz[:, -1] - src.xyz[:, -1], axis=1)),
                tip_deg=np.rad2deg(np.max(angle(src.rot[:, -1], actual.rot[:, -1]))),
                bend_deg=np.rad2deg(np.max(np.arccos(np.clip(dot, -1., 1.)))),
                lever_mm=1e3*np.min(actual.bend()[1]))


def global_transform(q, t, mode):
    x = q.copy()
    if mode == "walking":
        x[:, 0] += t
    if mode == "turning":
        x[:, 3:7] = (Rotation.from_rotvec(np.outer(t, [0., 0., 3.5]))
                     * Rotation.from_quat(x[:, 3:7], scalar_first=True)).as_quat(scalar_first=True)
    return x


def synthetic(robot, fps, orbit):
    t = np.arange(round(1.2 * fps) + 1) / fps
    base = np.tile(robot.bind_qpos, (len(t), 1))
    base[:, 2] = .796
    base[:, 22:25] = [-1.05, 1.85, -1.05]
    bad = base.copy()
    shift = np.interp(t, [.2, .3, .4, .5], [0., 2.1, 2.1, 0.])
    bad[:, [22, 24]] += shift[:, None]
    for mode in ("static", "walking", "turning"):
        yield "cancel-" + mode, True, global_transform(base, t, mode), global_transform(bad, t, mode), t, "left_arm"
    s = t[t <= .60001]
    for speed in (2.7, 2.9, 3.5, 5.):
        brisk = base[:len(s)].copy()
        brisk[:, 22] += speed * (s - .3)
        changed = brisk.copy()
        changed[:, [22, 24]] += np.interp(s, [.1, .2, .35, .45], [0., 2.1, 2.1, 0.])[:, None]
        yield f"swing-{speed}", True, brisk, changed, s, "left_arm"
        yield f"matched-{speed}", False, changed, changed, s, "left_arm"
    path = np.interp(t, [.25, .45, .6, .8], [0, len(orbit)-1, len(orbit)-1, 0])
    changed = np.stack([np.interp(path, np.arange(len(orbit)), col) for col in orbit.T], axis=1)
    yield "elbow-orbit", True, np.tile(orbit[0], (len(t), 1)), changed, t, "left_arm"
    punch = base.copy()
    punch[:, 23] = .35
    punch[:, 22] += shift
    yield "fast-reversal", False, punch, punch, t, "left_arm"
    kick = base.copy()
    kick[:, 7] -= .94 * shift
    yield "fast-kick", False, kick, kick, t, "left_leg"
    through = base.copy()
    through[:, 23] = 1.50 + .6 * t
    through[:, 25] = 1.25 + .5 * t
    yield "singular-passage", False, through, through, t, "left_arm"
    coded = base.copy()
    z = ((179 + 2*t + 180) % 360 - 180)[:, None]
    coded[:, 3:7] = Rotation.from_euler("z", z, degrees=True).as_quat(scalar_first=True)
    coded[::2, 3:7] *= -1.
    yield "encoding", False, coded, coded, t, "left_arm"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    r = load_robot("unitree_g1")
    orbit = elbow_orbit(r)
    results = []
    for fps in (30, 60, 120):
        for tag, label, ref, q, t, part in synthetic(r, fps, orbit):
            detail = signals(r, ref, q, t, part)
            results.append(dict(test=tag, fps=fps, positive=label, **detail))
            write_npz(args.out / f"{tag}-{fps}.npz", source=ref, altered=q, time=t)
    dump(args.out / "cases.json", results)
    print("Test count", len(results))
    for key in ("world", "local", "augmented"):
        print(key, sum(x[key] and x["positive"] for x in results), "hits,",
              sum(x[key] and not x["positive"] for x in results), "false alerts")


if __name__ == "__main__":
    main()
