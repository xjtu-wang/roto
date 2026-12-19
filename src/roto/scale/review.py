"""Replay exported G1 poses using identical human evidence, event windows and world references for all methods."""
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.signal import find_peaks

from ..quality.evidence import Policy, derivative, smooth, spans, unit
from ..quality.files import dump, load
from ..quality.replay import Geometry
from ..quality.source import file_hash
from ..quality.verify import CHAINS, Verifier, angle, branch_signal
from ..retarget.clip import versions, write_npz
from .study import execute, input_motion, parser, records, robot
from .targets import KEYS, SCALES


@lru_cache(maxsize=1)
def geometry():
    return Geometry(robot())


def summary(x):
    a = np.asarray(x)
    if not a.size:
        return dict(mean=None, p50=None, p95=None, maximum=None)
    return dict(mean=a.mean(), p50=np.percentile(a, 50), p95=np.percentile(a, 95), maximum=a.max())


def rms(x):
    return np.sqrt(np.mean(np.square(x))) if np.size(x) else None


def speed_peaks(t, target, actual):
    """Speed events on the common reference. A missing peak incurs the full search radius in the timing summary."""
    fps = 1 / (t[1] - t[0])
    radius = max(1, round(.17 * fps))
    records = []
    def signals(p):
        return np.linalg.norm(derivative(smooth(p, fps, .025), t), axis=-1)
    a, b = signals(target), signals(actual)
    for j in range(4):
        idx, _ = find_peaks(a[:, j], prominence=.65, height=1.1, distance=round(.28 * fps))
        maxima, _ = find_peaks(b[:, j], prominence=.18)
        used = set()
        for k in idx:
            possible = [h for h in maxima if h not in used and abs(k-h) <= radius]
            if possible:
                q = max(possible, key=lambda h: b[h, j])
                used.add(q)
                found, delay = True, t[q] - t[k]
            else:
                q = int(k)
                found, delay = False, radius / fps
            records.append(dict(end=j, frame=k, hit=found, ref=a[k, j], actual=b[q, j],
                                ratio=b[q, j] / a[k, j], abs_ms=abs(delay) * 1000., robot_frame=q if found else None))
    return records


def extended_branches(v):
    """Keep the original 30 Hz physical windows and test all subphases of a faster clock."""
    factor = max(1, int(round(v.fps / 30)))
    if factor == 1:
        return []
    hips, knees, ankles, shoulders, elbows, wrists = v.body_points()
    merged = []
    for part, (idx, src) in CHAINS.items():
        if part == "waist":
            robot_pos = np.stack((hips.mean(1), v.r.positions[:, v.g.names.index("torso_link")],
                                  shoulders.mean(1)), axis=1)
        else:
            points = (shoulders, elbows, wrists) if part.endswith("arm") else (hips, knees, ankles)
            robot_pos = np.stack([p[:, int(part.startswith("right"))] for p in points], axis=1)
        strength, details = np.zeros(len(v.t)), np.zeros((len(v.t), 9))
        for offset in range(factor):
            s = slice(offset, None, factor)
            strength[s], details[s] = branch_signal(v.r.q[s, 7:][:, idx], v.motion.joints[s][:, src],
                                                     v.motion.frames[s][:, src], robot_pos[s], v.t[s], v.cfg)
            details[s, 0] = details[s, 0] * factor + offset
        for a, b in spans(strength >= v.cfg.branch_rad, gap=2*factor):
            k = a + np.argmax(strength[a:b + 1])
            merged.append(dict(part=part, start=details[k, 0], stop=b, peak=k, travel_rad=strength[k],
                               joint=v.g.model.joint(1 + idx[int(details[k, 7])]).name, speed_rad_s=details[k, 1],
                               source_m_s=details[k, 3], robot_m_s=details[k, 5]))
    return merged


def branch_counts(report):
    """Count a resampled alarm separately if no same-chain alarm at the output rate overlaps it.

    Native alarms are kept intact even if one broad 30 Hz event touches several. Counts describe
    detector output. An event on one leg cannot account for simultaneous rotation of the waist.
    """
    native = [e for e in report["events"] if e["kind"] == "branch"]
    sub = report["branch_review"]
    extra = sum(not any(a["part"] == b["part"] and max(a["start"], b["start"]) <= min(a["stop"], b["stop"])
                        for a in native) for b in sub)
    return dict(worldNative=len(native), worldSubphase=len(sub), worldAdditional=extra,
                world=len(native)+extra)


def issues(report):
    """Source and geometry alarms for the common clock. The 30 Hz surface endpoint rule is diagnostic only."""
    reasons = Counter(e["kind"] for e in report["events"] if e["kind"] != "endpoint")
    if not report["source_floor_known"]:
        reasons["floor_unknown"] += 1
    count = branch_counts(report)
    if count["world"]:
        reasons["branch"] = count["world"]
    return dict(reasons)


def validate(report, policy):
    """Guard against a stale or inconsistent pass flag, including a missed hard violation."""
    alarms = issues(report)
    if (report["branch_counts"] != branch_counts(report) or report["issues"] != alarms
            or report["quality_pass"] != (not alarms) or report["policy"] != policy.fingerprint
            or report["settings"] != asdict(policy)):
        raise ValueError("inconsistent replay verdict")
    metrics = report["metrics"]
    for key, limit in (("ground", policy.ground_mm), ("self", policy.collision_mm),
                       ("velocity", policy.speed_tol), ("limit", policy.limit_rad), ("tendon", policy.limit_rad)):
        maximum = metrics[key+("_max_mm" if key in ("self", "ground") else "_max")]
        if maximum is None or not np.isfinite(maximum) or maximum < 0. or (maximum > limit) != (key in alarms):
            raise ValueError(f"{key} measurement conflicts with its alarms")


def measure(v, report, targets, scale):
    """All FK comes from the reloaded float32 export. Measurements have no access to optimizer residuals."""
    r, m = v.r, report["metrics"]
    hip, _, ankle, shoulder, elbow, wrist = v.body_points()
    actual = np.concatenate([wrist, ankle], axis=1)
    base = r.positions[:, v.g.names.index("pelvis")]
    traces = dict(time=v.t, actual=actual, base=base, source_frame=v.motion.source_frame)
    for ref in SCALES:
        p = targets[ref]
        error = actual - p[:, KEYS]
        rel = error - (base - p[:, 0])[:, None]
        for label, distance in (("", error), ("relative_", rel)):
            key = label + ref
            traces[key] = np.linalg.norm(distance, axis=-1) * 1e3
            for body, sl in (("wrist", slice(None, 2)), ("ankle", slice(2, None))):
                m[f"{key}_{body}"] = summary(traces[key][:, sl])
        m[ref + "_pelvis"] = summary(np.linalg.norm(base - p[:, 0], axis=-1) * 1e3)
    common = targets["team"][:, KEYS]
    lag = max(1, round(.1 * v.fps))
    diff = actual - common
    traces["travel"] = np.linalg.norm(diff[lag:] - diff[:-lag], axis=-1) * 1e3
    traces["own"] = (np.linalg.norm(actual - targets["own"], axis=-1) * 1e3
                     if "own" in targets else traces[scale])
    traces["sole"] = r.soles
    traces["samples"] = r.samples
    traces["ground"] = -r.low * 1e3
    traces["collision"] = -r.gap * 1e3
    traces["float_mm"] = np.maximum(r.soles[..., 2][v.evidence.confidence >= .7], 0.) * 1e3
    traces["legacy"] = v.traces["end_mm"]
    m["own_wrist"] = summary(traces["own"][:, :2])
    m["own_ankle"] = summary(traces["own"][:, 2:])
    m["jerk_rms"] = rms(np.diff(r.q[:, 7:], n=3, axis=0) * v.fps ** 3)
    m["step_deg"] = np.rad2deg(np.abs(np.diff(r.q[:, 7:], axis=0))).max(initial=0.)
    m["joint_acc_rms"] = rms(v.traces["joint_acc"][1:-1])
    m["pelvis_deg"] = summary(np.rad2deg(angle(targets["rotations"][:, 0], r.rotations[:, v.g.names.index("pelvis")])))
    src = v.motion.joints
    for label, a, b in (("upper", elbow-shoulder, src[:, 18:20]-src[:, 16:18]),
                        ("forearm", wrist-elbow, src[:, 20:22]-src[:, 18:20])):
        cosine = np.clip(np.sum(unit(a) * unit(b), axis=-1), -1., 1.)
        traces[label] = np.rad2deg(np.arccos(cosine))
        m[label + "_deg"] = summary(traces[label])
    report["speed_peaks"] = speed_peaks(v.t, common, actual)
    report["branch_review"] = extended_branches(v)
    report["branch_counts"] = branch_counts(report)
    report["issues"] = issues(report)
    report["quality_pass"] = not report["issues"]
    return traces


def check(v, path, targets, scale, out):
    report = v.check(path)
    traces = measure(v, report, targets, scale)
    write_npz(out, **traces)
    return report


def review(record, scale, mode, args):
    tag = record["id"]
    root = args.out / tag
    folder = root / scale
    file = folder / f"{mode}.npz"
    meta = load(folder / f"{mode}.json")
    spec = load(root / "input.json")
    target_path = root / "targets.npz"
    if (spec["input_record"] != record or meta["input_record"] != record
            or meta["source_hash"] != spec["human_sha256"] or file_hash(file) != meta["output_sha256"]
            or file_hash(target_path) != spec["targets_sha256"]):
        raise ValueError(f"provenance mismatch: {file}")
    goal = folder / args.label
    goal.mkdir(parents=True, exist_ok=True)
    path = goal / f"{mode}.json"
    trace_file = goal / f"{mode}.npz"
    if path.exists():
        old = load(path)
        if (old["version"] != args.version or old["export_sha256"] != meta["output_sha256"]
                or old["policy"] != args.cfg.fingerprint or file_hash(trace_file) != old["trace_sha256"]):
            raise FileExistsError("stale review, choose a new label")
        validate(old, args.cfg)
        return dict(clip=tag, method=f"{scale}/{mode}", reused=True)
    start = perf_counter()
    motion = input_motion(root)
    v = Verifier(robot(), motion, args.cfg, geometry())
    with np.load(target_path, allow_pickle=False) as z:
        if not np.array_equal(z["time"], motion.time) or not np.array_equal(z["source_frame"], motion.source_frame):
            raise ValueError("target clock mismatch")
        goals = {k: z[k] for k in (*SCALES, "rotations")}
        if mode == "seed-offset":
            trace = folder / (mode + "-stages.npz")
            if file_hash(trace) != meta["trace_sha256"]:
                raise ValueError("changed offset target")
            with np.load(trace, allow_pickle=False) as data:
                goals["own"] = data["own"]
        report = check(v, file, goals, scale, trace_file)
    total = perf_counter() - start
    warm_s = meta["warm_s"] if "warm_s" in meta else load(folder / "warm.json")["elapsed_s"]
    report.update(method=mode, scale=scale, dataset=record["dataset"], split=record["split"], group=record["group"],
                  version=args.version, source_hash=meta["source_hash"], settings=asdict(args.cfg), review_s=total,
                  trace_sha256=file_hash(trace_file), solve_s=meta["solve_s"], warm_s=warm_s)
    validate(report, args.cfg)
    dump(path, report)
    return dict(clip=tag, method=f"{scale}/{mode}", issues=report["issues"], seconds=round(total, 3))


def pairs(methods, scales):
    out = []
    for m in methods:
        if "/" in m and m.split("/", 1)[0] not in scales:
            raise ValueError("method specifies a scale outside this study")
        for s in scales:
            if m.startswith(s + "/"):
                out.append((s, m[len(s) + 1:]))
            elif "/" not in m:
                out.append((s, m))
    if not out or len(out) != len(set(out)) or any(not m or not m.replace("-", "").isalnum() for _, m in out):
        raise ValueError("expected unique scale/method or method names")
    return out


def main():
    p = parser()
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--label", default="review")
    p.add_argument("--substeps", type=int, default=4)
    args = p.parse_args()
    if not args.label.isidentifier():
        p.error("use a single directory name for this review")
    args.cfg = Policy(min_substeps=args.substeps, max_substeps=max(8, args.substeps))
    args.version = versions(robot())
    if args.version["git_dirty"]:
        p.error("use a clean commit for review")
    methods = pairs(args.methods, args.scales)
    execute(review, [(r, s, m, args) for r in records(args) for s, m in methods], args.workers)


if __name__ == "__main__":
    main()
