"""Diagnose the six R3 document criteria and two warnings at original 120 Hz export samples.

python -m roto.scale.doccheck RUN DEST --methods team/selected r3/hierarchy [--ids clip1 clip2]
This reads archived target clocks and replays both references on the same frame geometry.
It never changes study decisions or applies subframe, velocity, support or smoothness checks.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..quality.files import clean, dump, load
from ..quality.replay import Geometry, read_export
from ..quality.source import file_hash
from ..quality.trajectory import velocities
from ..quality.verify import angle
from . import mirror, study
from .guard import ENDS
from .tables import csv_file
from .targets import BODIES, KEYS, SCALES

TIPS = ("left_wrist", "right_wrist", "left_ankle", "right_ankle")
CHECKS = ("wrist", "ankle", "collision", "ground", "joint", "step")
WARNINGS = ("pelvis", "jump")
LIMIT_TOL = 2e-6  # radians, float32 export tolerance shared with quality.evidence.Policy
ROUNDING = 1e-11  # mm or degrees, for equality after subtraction, norms and radian conversion


def _array(x, shape):
    a = np.asarray(x, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected finite array of shape {shape}")
    return a


def _peak(x, names=None, offset=0):
    if not x.size:
        return dict(max=None, frame=None)
    where = np.unravel_index(x.argmax(), x.shape)
    record = dict(max=x[where], frame=where[0]+offset)
    if names is not None:
        record["part"] = names[where[1]]
    return record


def _test(values, threshold, unit, names=None, *, offset=0, inclusive=False):
    # 'inclusive' indicates that equality itself triggers the pelvis warning.
    eps = 0. if unit == "rad" else ROUNDING
    bad = values >= threshold-eps if inclusive else values > threshold+eps
    frames = np.flatnonzero(bad.any(axis=1) if bad.ndim == 2 else bad)
    return dict(**_peak(values, names, offset), unit=unit, threshold=threshold,
                violation=">=" if inclusive else ">", passed=not frames.size,
                bad_frames=len(frames), first_bad=frames[0]+offset if frames.size else None)


def _jumps(target, actual):
    def residual(x):
        return np.linalg.norm(x[1:-1]-.5*(x[:-2]+x[2:]), axis=-1)*1000.

    reference, solved = residual(target), residual(actual)
    result = {}
    for i, tip in enumerate(TIPS):
        ref = _test(reference[:, i], 5., "mm", offset=1)
        motion = _test(solved[:, i], 10., "mm", offset=1)
        result[tip] = dict(target=ref, actual=motion, warning=ref["passed"] and not motion["passed"])
    return result


def measure(target, target_pelvis, target_rotation, *, q, actual, pelvis, rotation, ground, collision,
            limit, tendon, limit_tol=LIMIT_TOL):
    """Evaluate one target against already replayed samples. Input coordinates are in world metres.

    Positions are (N, 4, 3) in TIPS order. Pelvis arrays are (N, 3) and (N, 3, 3).
    Ground and collision are signed penetration depths in mm, positive inside. Limit and tendon
    are nonnegative excesses in rad. Each of these four arrays has one scalar per original frame.
    The 29 limited hinge steps use the later frame index. No angle wrapping or root step is applied.
    """
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or len(q) < 3:
        raise ValueError("at least three G1 poses are required for the midpoint diagnostic")
    n = len(q)
    _array(q, (n, 36))
    target, actual = (_array(x, (n, 4, 3)) for x in (target, actual))
    target_pelvis, pelvis = (_array(x, (n, 3)) for x in (target_pelvis, pelvis))
    target_rotation, rotation = (_array(x, (n, 3, 3)) for x in (target_rotation, rotation))
    for r in (target_rotation, rotation):
        if (np.linalg.det(r) <= 0.).any() or not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-5, rtol=0.):
            raise ValueError("expected proper pelvis rotation matrices")
    ground, collision, limit, tendon = (_array(x, (n,)) for x in (ground, collision, limit, tendon))
    if not np.isfinite(limit_tol) or limit_tol < 0. or min(limit.min(), tendon.min()) < 0.:
        raise ValueError("limit residuals and tolerance must be nonnegative")

    error = np.linalg.norm(actual-target, axis=-1)*1000.
    joints = np.column_stack((limit, tendon))
    checks = dict(wrist=_test(error[:, :2], 80., "mm", TIPS[:2]), ankle=_test(error[:, 2:], 20., "mm", TIPS[2:]),
                  collision=_test(np.maximum(collision, 0.), 5., "mm"), ground=_test(np.maximum(ground, 0.), 1., "mm"),
                  joint=_test(joints, limit_tol, "rad", ("limit", "tendon")),
                  step=_test(np.rad2deg(np.abs(np.diff(q[:, 7:], axis=0))), 15., "deg", range(7, 36), offset=1))
    failures = [name for name in CHECKS if not checks[name]["passed"]]
    pose = dict(position=_test(np.linalg.norm(pelvis-target_pelvis, axis=-1)*1000., 50., "mm", inclusive=True),
                rotation=_test(np.rad2deg(angle(target_rotation, rotation)), 30., "deg", inclusive=True))
    jump = _jumps(target, actual)
    warnings = []
    if any(not item["passed"] for item in pose.values()):
        warnings.append("pelvis")
    if any(item["warning"] for item in jump.values()):
        warnings.append("jump")
    # Also expose the pooled interpretation. One fast target can mask an unrelated quiet limb.
    pooled = all(x["target"]["passed"] for x in jump.values()) and any(not x["actual"]["passed"] for x in jump.values())
    return clean(dict(frames=n, accepted=not failures, clean=not failures and not warnings, failures=failures,
                      warnings=warnings, checks=checks, pelvis=pose, jump=jump, pooled_jump=pooled,
                      strict_accepted=not failures and not joints.any(),
                      limits={k: _test(x, limit_tol, "rad") for k, x in (("limit", limit), ("tendon", tendon))}))


def replay(geometry, q, time):
    """Run real MJCF and collision geometry at every exported pose, without interpolation."""
    model = geometry.model
    ids = [model.body(BODIES[i]).id for i in ENDS]
    floor, gap = np.empty((2, len(q)))
    actual = np.empty((len(q), 4, 3))
    for t, pose in enumerate(q):
        floor[t], gap[t] = geometry.forward(pose)[:2]
        actual[t] = geometry.data.xpos[ids]
    residuals = geometry.limits(q, velocities(q, time))
    return dict(q=q, actual=actual, ground=-1000.*floor, collision=-1000.*gap, pelvis=q[:, :3],
                rotation=Rotation.from_quat(q[:, 3:7], scalar_first=True).as_matrix(),
                limit=residuals["limit"].max(axis=1), tendon=residuals["tendon"].max(axis=1))


def inputs(root):
    """Read the original 120 Hz evidence, rejecting replacements and clock changes."""
    spec = load(root/"input.json")
    motion = study.input_motion(root)
    record = motion.meta["record"]
    if spec["input_record"] != record or record["id"] != root.name or motion.source.fps != 120.:
        raise ValueError("expected matching recording and 120 Hz export clock")
    path = root/"targets.npz"
    if file_hash(path) != spec["targets_sha256"]:
        raise ValueError("changed reference targets")
    with np.load(path, allow_pickle=False) as z:
        if not np.array_equal(z["time"], motion.time) or not np.array_equal(z["source_frame"], motion.source_frame):
            raise ValueError("target clock mismatch")
        goals = {key: z[key] for key in (*SCALES, "rotations")}
    return spec, motion, goals


def references(root, method, model, spec, motion, goals):
    """Return the exported poses and both endpoint/pelvis/rotation reference triples."""
    scale, tag = method.split("/")
    folder = root/scale
    file = folder/(tag+".npz")
    meta = load(folder/(tag+".json"))
    if (meta["input_record"] != spec["input_record"] or meta["source_hash"] != spec["human_sha256"]
            or meta["output_sha256"] != file_hash(file) or meta["scale"] != scale or meta["method"] != tag):
        raise ValueError(f"different motion or export for {root.name} {method}")
    q, _ = read_export(file, model, motion)
    own = goals[scale][:, KEYS]
    if tag == "seed-offset":
        stage = folder/(tag+"-stages.npz")
        if file_hash(stage) != meta["trace_sha256"]:
            raise ValueError("changed offset target")
        with np.load(stage, allow_pickle=False) as z:
            own = z["own"]
    R = goals["rotations"][:, 0]
    return meta, q, dict(own=(own, goals[scale][:, 0], R), team=(goals["team"][:, KEYS], goals["team"][:, 0], R))


def _row(report):
    row = {k: report[k] for k in ("clip", "method", "reference", "frames", "accepted", "clean", "strict_accepted")}
    row.update(failures="|".join(report["failures"]), warnings="|".join(report["warnings"]),
               pooled_jump=report["pooled_jump"])
    fields = {**report["checks"], **report["limits"], **{"pelvis_"+k: v for k, v in report["pelvis"].items()}}
    for tip, details in report["jump"].items():
        row[tip+"_warning"] = details["warning"]
        for signal in ("target", "actual"):
            fields[tip+"_"+signal+"_jump"] = details[signal]
    for name, item in fields.items():
        row[name+"_"+item["unit"]] = item["max"]
        row[name+"_frame"] = item["frame"]
        if "part" in item:
            row[name+"_part"] = item["part"]
    return row


def _totals(group):
    return dict(recordings=len(group), **{k: sum(r[k] for r in group)
                                          for k in ("accepted", "clean", "strict_accepted", "pooled_jump")},
                failures={k: sum(k in r["failures"] for r in group) for k in CHECKS},
                warnings={k: sum(k in r["warnings"] for r in group) for k in WARNINGS})


def _by_method(methods, results):
    return {m: {k: _totals([r for r in results if r["method"] == m and r["reference"] == k])
                for k in ("own", "team")} for m in methods}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--ids", nargs="+")
    p.add_argument("--mirror", action="store_true",
                   help="also reflect the entire pose stream and compare both orientations on the same MJCF")
    args = p.parse_args(argv)
    if args.dest.exists():
        p.error("use a fresh destination outside the existing evidence")
    for name in args.methods:
        scale, _, tag = name.partition("/")
        if scale not in SCALES or not tag or Path(tag).name != tag or tag in (".", ".."):
            p.error("expected scale/method")
    ids = args.ids or sorted(f.parent.name for f in args.run.glob("*/input.json"))
    if (not ids or any(Path(i).name != i or i in ("", ".", "..") for i in ids)
            or len(set(ids)) != len(ids) or len(set(args.methods)) != len(args.methods)):
        p.error("expected distinct recording identifiers and methods")
    geometry = Geometry(study.robot())
    results, reflected, both = [], [], []
    for clip in ids:
        root = args.run/clip
        spec, motion, goals = inputs(root)
        for method in args.methods:
            meta, q, refs = references(root, method, geometry.model, spec, motion, goals)
            observed = replay(geometry, q, motion.time)
            if args.mirror:
                other = replay(geometry, mirror.poses(geometry.model, q), motion.time)
            for name, ref in refs.items():
                report = measure(*ref, **observed)
                src = dict(clip=clip, method=method, reference=name, export_sha256=meta["output_sha256"],
                           source_sha256=spec["human_sha256"], targets_sha256=spec["targets_sha256"],
                           offset_sha256=meta["trace_sha256"] if method.endswith("/seed-offset") else None)
                results.append(dict(**report, **src))
                if args.mirror:
                    reverse = measure(*mirror.reflect_reference(*ref), **other)
                    reflected.append(dict(**reverse, **src))
                    both.append(dict(**mirror.both_directions(report, reverse), **src))
    totals = _by_method(args.methods, results)
    args.dest.mkdir(parents=True, exist_ok=False)
    csv_file(args.dest/"recordings.csv", [_row(r) for r in results])
    if args.mirror:
        combined = _by_method(args.methods, both)
        csv_file(args.dest/"reflected.csv", [_row(r) for r in reflected])
        csv_file(args.dest/"both.csv", [dict(r, failures="|".join(r["failures"]), warnings="|".join(r["warnings"]))
                                        for r in both])
        dump(args.dest/"reflection.json", dict(reflected=reflected, both=both,
                                               totals=_by_method(args.methods, reflected), both_totals=combined,
                                               plane="world XZ", frame_rate=120, diagnostic_only=True))
        print(json.dumps({"both_directions": combined}))
    dump(args.dest/"summary.json", dict(recordings=len(ids), totals=totals, results=results, fps=120,
                                        mirror=args.mirror,
                                        diagnostic_only=True, subframes=False, limit_tol_rad=LIMIT_TOL,
                                        frame_index="zero-based, later frame for steps, part is qpos index for steps",
                                        jump_rule="per endpoint, full-clip target peak <=5 mm and actual peak >10 mm"))
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
