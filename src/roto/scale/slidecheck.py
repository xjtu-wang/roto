"""Paired sole trajectories during sliding, stationary and uncertain source contacts.

python -m roto.scale.slidecheck RUN DEST --methods team/feet-lm team/glide-lm team/light-lm [--ids clip1 clip2]
The first export is the baseline. Replay unsmoothed positions against the original human evidence,
independently of the solver's slot targets. A rotating foot can have stationary and moving corners
simultaneously. Report each corner, its overlap with other planted corners and the foot heading.
Use the same source windows to compare source to robot, mapped sole to robot and source to mapped sole.
No contact label implies an intent or a pass/fail decision.
"""
import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np

from .. import kin
from ..quality.evidence import Policy, support_events
from ..quality.files import dump
from ..quality.replay import sole_samples, source_soles
from . import doccheck, study
from .tables import csv_file
from .targets import SCALES

MODES = ("stance", "slide", "uncertain", "slide_without_stance", "slide_with_stance")
REFERENCES = {"source": ("source", "robot"), "own": ("mapped", "robot"), "mapping": ("source", "mapped")}
METRICS = (
    "source_net_mm", "actual_net_mm", "net_error_mm", "along_mm", "direction_deg", "source_path_mm",
    "actual_path_mm", "path_bias_mm", "path_error_mm", "max_drift_mm", "max_added_mm", "speed_mae_m_s",
    "velocity_rms_m_s", "source_jitter_mm", "actual_jitter_mm", "jitter_error_mm", "peak_jitter_mm",
    "peak_jitter_error_mm", "float_p95_mm",
)
EPS_M = 1.e-6


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _rms(x):
    return np.sqrt(np.mean(_norm(x)**2))


def _angle(a, b):
    return np.arctan2(a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0], np.sum(a*b, axis=-1))


def _turn(foot):
    """Absolute heading travel in the ground plane. Hidden if the projected sole axis degenerates."""
    axis = foot[:, 2:, :2].mean(1)-foot[:, :2, :2].mean(1)
    if np.any(_norm(axis) <= EPS_M):
        return None
    return np.rad2deg(np.abs(_angle(axis[:-1], axis[1:])).sum())


def interval(time, source, actual):
    """XY trajectories in metres on one support. Cancel each starting point before comparing drift.

    Jitter is twice the distance from a sample to its neighbours' linear interpolant. This is
    the second difference on a uniform clock. Record the RMS and peak on interior samples only.
    """
    time, source, actual = (np.asarray(x, float) for x in (time, source, actual))
    if (time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all() or (np.diff(time) <= 0.).any()
            or source.shape != (len(time), 2) or actual.shape != source.shape
            or not np.isfinite(source).all() or not np.isfinite(actual).all()):
        raise ValueError("expected two finite XY tracks on one increasing clock")
    h, r = source-source[0], actual-actual[0]
    a, b = h[-1], r[-1]
    na, nb = _norm(a), _norm(b)
    dt = np.diff(time)[:, None]
    dh, dr = np.diff(h, axis=0), np.diff(r, axis=0)
    sh, sr = _norm(dh).sum(), _norm(dr).sum()
    vh, vr = dh/dt, dr/dt
    out = dict(source_dx_mm=1000.*a[0], source_dy_mm=1000.*a[1], actual_dx_mm=1000.*b[0],
               actual_dy_mm=1000.*b[1], source_net_mm=1000.*na, actual_net_mm=1000.*nb,
               net_error_mm=1000.*_norm(b-a), along_mm=1000.*(a@b)/na if na > EPS_M else None,
               direction_deg=np.rad2deg(abs(_angle(a, b))) if min(na, nb) > EPS_M else None,
               source_path_mm=1000.*sh, actual_path_mm=1000.*sr, path_bias_mm=1000.*(sr-sh),
               path_error_mm=1000.*abs(sr-sh), max_drift_mm=1000.*_norm(r-h).max(),
               max_added_mm=1000.*(_norm(r)-_norm(h)).max(),
               speed_mae_m_s=np.mean(np.abs(_norm(vr)-_norm(vh))), velocity_rms_m_s=_rms(vr-vh),
               source_jitter_mm=None, actual_jitter_mm=None, jitter_error_mm=None, peak_jitter_mm=None,
               peak_jitter_frame=None, peak_jitter_error_mm=None, peak_jitter_error_frame=None)
    if len(time) >= 3:
        spacing = 2000.*dt[:-1]*dt[1:]/(dt[:-1]+dt[1:])
        jh, jr = (np.diff(v, axis=0)*spacing for v in (vh, vr))
        out.update(source_jitter_mm=_rms(jh), actual_jitter_mm=_rms(jr), jitter_error_mm=_rms(jr-jh))
        for name, values in (("peak_jitter", _norm(jr)), ("peak_jitter_error", _norm(jr-jh))):
            out[name+"_mm"] = values.max()
            out[name+"_frame"] = 1+int(values.argmax())
    return out


def mapped_soles(source, joints, goals):
    """The fit of the foot slot cloud commutes with translating every slot by the ankle anchor change.

    targets.construct retains all foot normals and offsets. Each corner of one foot has the same
    translation. Reconstruct it from the archived ankle origins rather than refitting rotations.
    """
    if (source.shape != (len(joints), 2, 4, 3) or joints.shape != (len(joints), 22, 3)
            or any(goals[k].shape != joints.shape for k in SCALES)
            or not np.array_equal(goals["native"][:, 7:9], joints[:, 7:9])):
        raise ValueError("unaligned ankle anchors")
    return {k: source+(goals[k][:, 7:9]-joints[:, 7:9])[:, :, None] for k in SCALES}


def measure(time, source, outputs, cfg=Policy(), *, own=None):
    """Use identical inclusive corner intervals for all exports. Expose pivots and missing angles."""
    time, source = np.asarray(time, float), np.asarray(source, float)
    arrays = {name: np.asarray(v, float) for name, v in outputs.items()}
    refs = {} if own is None else {name: np.asarray(v, float) for name, v in own.items()}
    if (time.ndim != 1 or not len(time) or not np.isfinite(time).all() or (np.diff(time) <= 0.).any()
            or (own is not None and refs.keys() != arrays.keys())
            or not arrays or any(p.shape != (len(time), 2, 4, 3) or not np.isfinite(p).all()
                                 for p in (source, *arrays.values(), *refs.values()))):
        raise ValueError("expected aligned finite four-corner sole positions and an increasing clock")
    supports, _ = support_events(source, time, cfg)
    planted = np.zeros(source.shape[:-1], bool)
    for s in supports:
        if s.mode == "stance":
            planted[s.start:s.stop+1, s.foot, s.corner] = True
    rows = []
    for n, s in enumerate(supports):
        seq = slice(s.start, s.stop+1)
        foot = source[seq, s.foot]
        other = planted[seq, s.foot].copy()
        other[:, s.corner] = False
        common = dict(event=n, part=s.part, mode=s.mode, start=s.start, stop=s.stop, confidence=s.confidence,
                      start_s=time[s.start], stop_s=time[s.stop], other_stance_frames=int(other.any(1).sum()),
                      toe_stance_frames=int(other[:, 2:].any(1).sum()))
        for name, positions in arrays.items():
            tracks = dict(source=foot, robot=positions[seq, s.foot])
            if refs:
                tracks["mapped"] = refs[name][seq, s.foot]
            for reference, (a, b) in REFERENCES.items():
                if a not in tracks or b not in tracks:
                    continue
                goal, actual = tracks[a], tracks[b]
                corner = actual[:, s.corner]
                values = interval(time[seq], goal[:, s.corner, :2], corner[:, :2])
                for key in ("peak_jitter_frame", "peak_jitter_error_frame"):
                    if values[key] is not None:
                        values[key] += s.start
                rows.append(dict(**common, method=name, reference=reference, **values, source_turn_deg=_turn(goal),
                                 actual_turn_deg=_turn(actual),
                                 float_p95_mm=1000.*np.percentile(np.maximum(corner[:, 2], 0.), 95)))
    return rows


def _soles(model, robot, q):
    ids = [model.body(n).id for n in robot.slots["foot_body_names"]]
    local = sole_samples(robot)
    data = mujoco.MjData(model)
    xyz = np.empty((len(q), 2, 4, 3))
    for i, pose in enumerate(q):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        rot = data.xmat[ids].reshape(2, 3, 3)
        xyz[i] = data.xpos[ids, None]+local@rot.transpose(0, 2, 1)
    return xyz


def _groups(row):
    yield row["mode"]
    if row["mode"] == "slide":
        yield "slide_with_stance" if row["other_stance_frames"] else "slide_without_stance"


def _stats(pairs):
    if not pairs:
        return dict(baseline_median=None, candidate_median=None, delta=None)
    x, y = np.asarray(pairs).T
    return dict(baseline_median=np.median(x), candidate_median=np.median(y), delta=np.median(y-x))


def paired(rows, methods, *, references=None, **identity):
    """First pair by event. Compute the per-recording median change on jointly defined observations."""
    if references is None:
        references = dict.fromkeys(r["reference"] for r in rows) or ("source",)
    groups = {(k, g): {} for k in references for g in MODES}
    for row in rows:
        for g in _groups(row):
            groups[row["reference"], g].setdefault(row["event"], {})[row["method"]] = row
    for (reference, mode), group in groups.items():
        for candidate in methods[1:]:
            for metric in METRICS:
                data = [(x[methods[0]][metric], x[candidate][metric]) for x in group.values()]
                valid = [(x, y) for x, y in data if x is not None and y is not None]
                yield dict(**identity, reference=reference, mode=mode, baseline=methods[0], method=candidate,
                           metric=metric, events=len(data), paired_events=len(valid), **_stats(valid))


def _summary(rows):
    by = {}
    for row in rows:
        key = row["reference"], row["mode"], row["baseline"], row["method"], row["metric"]
        by.setdefault(key, []).append(row)
    for (reference, mode, baseline, method, metric), group in by.items():
        valid = [r for r in group if r["paired_events"]]
        values = _stats([(r["baseline_median"], r["candidate_median"]) for r in valid])
        diff = [r["delta"] for r in valid]
        # Median of paired event changes per clip, then one vote per clip, also for long recordings.
        values["delta"] = np.median(diff) if valid else None
        yield dict(reference=reference, mode=mode, baseline=baseline, method=method, metric=metric,
                   recordings=len(group), paired_recordings=len(valid), events=sum(r["events"] for r in group),
                   paired_events=sum(r["paired_events"] for r in valid), lower=sum(d < 0 for d in diff),
                   higher=sum(d > 0 for d in diff), **values)


def _name(value):
    return value not in ("", ".", "..") and Path(value).name == value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--ids", nargs="+")
    args = p.parse_args(argv)
    methods = args.methods
    ids = args.ids or sorted(f.parent.name for f in args.run.glob("*/input.json"))
    if args.dest.exists():
        p.error("use a fresh destination")
    if not ids or len(ids) != len(set(ids)) or not all(map(_name, ids)):
        p.error("expected distinct recording identifiers")
    if len(methods) < 2 or len(methods) != len(set(methods)):
        p.error("a baseline and distinct candidate methods are required")
    for method in methods:
        scale, _, tag = method.partition("/")
        if scale not in SCALES or not _name(tag):
            p.error("expected scale/method")

    cfg = Policy()
    robot = study.robot()
    model = kin.load_model(robot.model_path)
    events, pairs, sources = [], [], {}
    for clip in ids:
        root = args.run/clip
        spec, motion, goals = doccheck.inputs(root)
        original = source_soles(motion, robot)
        mapped = mapped_soles(original, motion.joints, goals)
        actual, hashes, own = {}, {}, {}
        for name in methods:
            meta, q, _ = doccheck.references(root, name, model, spec, motion, goals)
            actual[name] = _soles(model, robot, q)
            own[name] = mapped[name.split("/")[0]]
            hashes[name] = meta["output_sha256"]
        # Same evidence gate as quality.evidence.Evidence, regardless of the mapped sole heights.
        known = motion.meta["record"].get("scene") == "flat" and bool(motion.meta["floor"]["n_stance_frames"])
        rows = measure(motion.time, original, actual, cfg, own=own) if known else []
        dataset = spec["input_record"]["dataset"]
        for r in rows:
            events.append(dict(clip=clip, dataset=dataset, source_start=motion.source_frame[r["start"]],
                               source_stop=motion.source_frame[r["stop"]], **r))
        pairs.extend(paired(rows, methods, references=REFERENCES, clip=clip, dataset=dataset))
        sources[clip] = dict(dataset=dataset, known_floor=known, frames=len(motion.time),
                             events=len({r["event"] for r in rows}),
                             human_sha256=spec["human_sha256"], targets_sha256=spec["targets_sha256"], exports=hashes)
    summary = list(_summary(pairs))
    args.dest.mkdir(parents=True, exist_ok=False)
    if events:
        csv_file(args.dest/"events.csv", events)
    else:
        with (args.dest/"events.csv").open("x", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(["clip", "dataset", "event", "method", "reference", "part", "mode", *METRICS])
    csv_file(args.dest/"pairs.csv", pairs)
    csv_file(args.dest/"summary.csv", summary)
    dump(args.dest/"summary.json", dict(
        methods=methods, baseline=methods[0], recordings=len(ids), sources=sources, policy=cfg.fingerprint,
        summary=summary, modes=MODES, missing_contacts=[tag for tag in ids if not sources[tag]["events"]],
        references=REFERENCES, windows="Original native source sole contacts, fixed for all references and outputs",
        tracks="source_* trajectory metrics use the first named track, actual_* and float use the second",
        overlap="slide_with_stance overlaps any other stance corner on that foot for at least one frame",
        index="120 Hz samples, zero-based and inclusive. source_start and source_stop use the original frame clock",
        direction="Unsigned angle between net vectors. Undefined below one micrometre. along_mm is signed projection",
        jitter="RMS twice the XY interpolation residual at interior samples. Error uses the robot minus source trace",
        delta="Median of candidate minus baseline over matched corners, then median over recordings",
        counts="Each contact refers to one corner. Slide subsets overlap the slide total. Missing evidence is empty"))
    print(json.dumps(dict(recordings=len(ids), events=sum(v["events"] for v in sources.values()),
                          methods=methods, dest=str(args.dest))))


if __name__ == "__main__":
    main()
