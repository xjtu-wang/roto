"""Conditional lower bounds on G1 wrist error. These are not verdicts about full-body feasibility."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .. import kin
from ..quality.files import dump, load
from ..quality.source import file_hash
from ..quality.verify import validate_g1
from .study import parser, records, robot
from .targets import SCALES


def bound(robot, base, pelvis, chest, wrists):
    """Fix base position, pelvis rotation and chest rotation. Relax waist yaw and shoulder pitch.

    The roll origin follows a circle around the pitch axis. The waist offset perpendicular to yaw fits in
    a ball. Subtract that radius and an upper bound on the remaining linkage from the distance to the circle.
    Zero is inconclusive. A positive result rules out a smaller wrist error under the fixed trunk assumptions.
    """
    model = kin.load_model(robot.model_path)
    validate_g1(model)
    if (np.any(model.jnt_pos[13:] != 0.) or np.any(model.body_pos[[14, 16]] != 0.) or
            not np.array_equal(model.jnt_axis[13], [0., 0., 1.]) or np.any(model.body_quat[14:17, 1:] != 0.)):
        raise ValueError("expected the documented G1 waist and hinge origins")
    offset = model.body_pos[15]
    centre = base + offset[2]*pelvis[..., :, 2]
    waist_radius = np.linalg.norm(offset[:2])
    rows = []
    for side, pitch in enumerate((17, 24)):
        p = model.body_pos[pitch:pitch+7]
        R = Rotation.from_quat(model.body_quat[pitch], scalar_first=True).as_matrix()
        axis = model.jnt_axis[model.body_jntadr[pitch]]
        u = R @ axis
        axial = p[1] @ axis
        radius = np.linalg.norm(p[1] - axial * axis)
        # Wrist roll does not change a translation parallel to its axis, so these two offsets combine exactly.
        roll = pitch + 4
        if (np.linalg.norm(np.cross(model.jnt_axis[model.body_jntadr[roll]], p[5])) > 1.e-12
                or np.any(model.body_quat[roll, 1:] != 0.)):
            raise ValueError("wrist pitch origin is not on the roll axis")
        arm = np.linalg.norm([p[2], p[3], p[4]+p[5], p[6]], axis=1).sum()
        v = np.einsum("...ij,...i->...j", chest, wrists[..., side, :] - centre) - p[0] - axial*u
        parallel = v @ u
        perpendicular = np.linalg.norm(v - parallel[..., None]*u, axis=-1)
        distance = np.hypot(parallel, perpendicular - radius)
        rows.append(np.maximum(0., distance - waist_radius - arm))
    return np.stack(rows, axis=-1)


def describe(values):
    x = np.asarray(values)
    return dict(count=x.size, fraction_over10=np.mean(x > 10.), p95=np.percentile(x, 95),
                p99=np.percentile(x, 99), peak=x.max())


def main():
    p = parser()
    p.add_argument("--dest", type=Path, required=True)
    args = p.parse_args()
    if args.dest.exists():
        p.error("choose a new output")
    r = robot()
    groups, cases = {}, {}
    for row in records(args):
        root = args.out / row["id"]
        meta = load(root/"input.json")
        if row != meta["input_record"] or file_hash(root/"targets.npz") != meta["targets_sha256"]:
            raise ValueError("unexpected input")
        logs = cases[row["id"]] = {}
        with np.load(root/"targets.npz", allow_pickle=False) as z:
            R = z["rotations"]
            for k in SCALES:
                y = z[k]
                x = 1000. * bound(r, y[:, 0], R[:, 0], R[:, 1], y[:, 20:22])
                frame, side = np.unravel_index(x.argmax(), x.shape)
                logs[k] = dict(**describe(x), frame=frame, side=side)
                for name in ("all", row["dataset"]):
                    groups.setdefault(name, {}).setdefault(k, []).append(x)
    scores = {k: {s: describe(np.concatenate(x)) for s, x in b.items()} for k, b in groups.items()}
    print(scores["all"])
    dump(args.dest, dict(manifest=file_hash(args.manifest), model=file_hash(r.model_path), groups=scores,
                         recordings=cases))


if __name__ == "__main__":
    main()
