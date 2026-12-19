"""Make recording-paired tables. Pooled tails, per-recording effects and event counts have separate denominators."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..quality.files import clean, dump, load
from ..quality.source import file_hash
from ..retarget.clip import versions
from .review import branch_counts, pairs
from .study import parser, records, robot

# Values with an interpretable smaller-is-better direction, evaluated with an equal vote per recording.
PAIRED = (
    "wrist95", "ankle95", "wrist99", "ankle99", "wristMax", "ankleMax", "relativeW95", "relativeA95",
    "base95", "pelvisDeg95", "chestDeg95", "wristDeg95", "ankleDeg95", "upper95", "forearm95", "leg95",
    "thigh95", "shin95", "kneePos95", "relKnee95",
    "float95", "planted95", "extraMean", "slide95", "totalMean", "touch95", "touchMax",
    "miss", "peakErrMean", "phase95", "speedErrMean", "speedPhase95", "quiet", "acc", "jerk", "noiseRms",
    "world", "suspects", "worstLocal", "longArcs", "worstLong", "ground", "self", "limit", "velocity",
    "tendon", "seconds", "top95", "flank95", "curve95", "near3", "near1", "near01", "nearLongest1",
)
CROSS = ("positive", "retained", "added", "negative", "wrong", "strong", "strong_kept", "ordered_kept",
         "strong_both", "reversed")
BENDS = ("elbow", "knee")


def dist(prefix, x, *, tail=False):
    """Report absent events as null, even when a comparison includes no matching movement at all."""
    values = np.asarray(x).ravel()
    if not len(values):
        q = [None]*4
    else:
        q = np.percentile(values, [50, 95, 99, 100])
    out = {prefix+"95": q[1], prefix+"Max": q[3], prefix+"Mean": np.mean(values) if len(values) else None}
    if tail:
        out.update({prefix+"50": q[0], prefix+"99": q[2], prefix+"N": len(values)})
    return out


def summarize(arrays):
    metrics = {}
    for prefix in ("wrist", "ankle", "ownW", "ownA", "base", "relativeW", "relativeA", "float", "touch",
                   "armReach", "travelW", "travelA", "phase", "speedPhase", "peakErr", "speedErr",
                   "top", "flank", "curve"):
        if prefix in arrays:
            metrics.update(dist(prefix, arrays[prefix], tail=True))
    for name in ("pelvisDeg", "chestDeg", "wristDeg", "ankleDeg", "leg", "upper", "forearm",
                 "planted", "extra", "slide", "total", "ownBase", "ownRelW", "ownRelA",
                 "thigh", "shin", "kneePos", "ownKnee", "relKnee",
                 "nativeW", "nativeA", "r3W", "r3A", "oldW", "oldA", "loss"):
        metrics.update(dist(name, arrays[name]))
    for k, x in (("noise", arrays["noise"]),):
        metrics[k+"Rms"] = np.sqrt(np.mean(np.square(x)))
    ratio = arrays["ratio"]
    speed = arrays["speedHit"]
    metrics.update(peaks=len(ratio), miss=np.sum(ratio < .7), peakRetention=np.median(ratio) if len(ratio) else None,
                   peakPass=np.mean(ratio >= .7) if len(ratio) else None, speedEvents=len(speed),
                   speedPass=np.mean(speed) if len(speed) else None, speedMissing=np.sum(speed == 0.),
                   over80=np.sum(arrays["wrist"] > 80.), over20=np.sum(arrays["ankle"] > 20.),
                   wristUnder10=np.mean(arrays["wrist"] <= 10.), ankleUnder10=np.mean(arrays["ankle"] <= 10.))
    if "swivel" in arrays:
        for which, sl in zip(BENDS, (slice(0, 2), slice(2, 4))):
            values = arrays["swivel"][:, sl]
            for tag, mask in (("", np.isfinite(values)), ("Strict", arrays["observable"][:, sl])):
                deg = values[mask]
                metrics.update(dist(which+tag, deg, tail=True))
                metrics[which+tag+"Opposite"] = np.count_nonzero(deg > 90.+1.e-8)
                metrics[which+tag+"Valid"] = np.mean(mask)
    return clean(metrics)


def traces(main, audit):
    out = {}
    for k, w, a in (("team", "wrist", "ankle"), ("own", "ownW", "ownA"), ("relative_team", "relativeW", "relativeA"),
                    ("native", "nativeW", "nativeA"), ("r3", "r3W", "r3A"), ("travel", "travelW", "travelA"),
                    ("legacy", "oldW", "oldA")):
        x = main[k]
        out[w], out[a] = x[:, :2], x[:, 2:]
    own = audit["own_relative"]
    out.update(thigh=audit["leg_deg"][:, :2], shin=audit["leg_deg"][:, 2:])
    for short, name in (("kneePos", "team_knee"), ("ownKnee", "own_knee"), ("relKnee", "relative_knee")):
        out[short] = audit[name] if name in audit else np.empty((0, 2))
    if "swivel_deg" in audit:
        out.update(swivel=audit["swivel_deg"], observable=audit["swivel_strict"])
    out.update(ownRelW=own[:, :2], ownRelA=own[:, 2:], base=audit["team_base"], ownBase=audit["own_base"],
               upper=main["upper"], forearm=main["forearm"], leg=audit["leg_deg"], pelvisDeg=audit["pelvis_deg"],
               chestDeg=audit["chest_deg"], wristDeg=audit["wrist_deg"], ankleDeg=audit["ankle_deg"],
               float=main["float_mm"], touch=np.maximum(0., audit["touch"]), planted=audit["planted"],
               extra=audit["extra"], slide=audit["slide"], total=audit["total"], noise=audit["highfreq"],
               phase=audit["phase"], ratio=audit["peak_ratio"], speedPhase=audit["speed_phase"],
               loss=np.maximum(0., 1-audit["peak_ratio"]), speedHit=audit["speed_hit"],
               peakErr=np.abs(1-audit["peak_ratio"]), speedErr=np.abs(1-audit["speed_ratio"]))
    return out


def report_row(record, meta, report, audit):
    x = report["metrics"]
    local = audit["stages"]["export"]
    long = local.get("long")
    count = local["counts"]
    version = meta.get("version") or meta["protocol"]["version"]
    solver = meta.get("solver", {})
    warm, solve = report["warm_s"], report["solve_s"]
    return dict(clip=record["id"], action=record["action"], group=record["group"], dataset=record["dataset"],
                method=report["scale"]+"/"+report["method"], scale=report["scale"],
                revision=version["git_commit"], verifier=report["version"]["git_commit"], policy=report["policy"],
                exported=report["export_sha256"], frames=report["frames"], duration=report["duration_s"],
                passed=int(report["quality_pass"]), issues=report["issues"], status=solver.get("reason"),
                steps=solver.get("iterations"), worldAlarm=report["issues"].get("branch", 0), **branch_counts(report),
                local=count.get("local", 0), excess=count.get("excess", 0), detour=count.get("detour", 0),
                active=count.get("active_source", 0), suspects=local["candidates"], worstLocal=local["excursion"],
                longArcs=len(long) if long is not None else None,
                worstLong=max((e["excursion"] for e in long), default=0.) if long is not None else None,
                quiet=x["quiet_rms_rad_s"], acc=x["joint_acc_rms"], jerk=x["jerk_rms"], jointV=x["joint_speed_max"],
                jointA=x["joint_acc_max"], added=x["added_cm"], slip=x["slip_cm"], ground=x["ground_max_mm"],
                self=x["self_max_mm"], groundFrame=x.get("ground_frame_max_mm"), selfFrame=x["self_frame_max_mm"],
                groundSeconds=x["ground_seconds"], selfSeconds=x["self_seconds"], checks=x["interpolated_checks"],
                limit=x["limit_max"], tendon=x["tendon_max"], velocity=x["velocity_max"],
                seconds=warm+solve, initSeconds=warm, solveSeconds=solve, reviewSeconds=report["review_s"],
                auditSeconds=audit.get("audit_s"), auditSetupSeconds=audit.get("common_s"),
                candidateReviewSeconds=meta.get("candidate_review_s", 0.),
                candidateAuditSeconds=meta.get("candidate_audit_s", 0. if "inspected" not in meta else None),
                retry=bool(meta.get("trigger")), changed=bool(meta.get("changed")), selected=meta.get("selected"),
                orders=x["order_windows"], touchWindows=x["touch_windows"], quantization=audit["quantization_rad"])


def read_record(root, record, scale, method, review="review", label="audit"):
    folder = root / record["id"] / scale
    name, file = method+".json", method+".npz"
    meta = load(folder / name)
    report = load(folder / review / name)
    audit = load(folder / label / name)
    if (record != audit["record"] or audit["review_hash"] != file_hash(folder / review / name)
            or audit["trace_hash"] != file_hash(folder / label / file)
            or meta["output_sha256"] != audit["source"] or report["export_sha256"] != file_hash(folder / file)
            or report["trace_sha256"] != file_hash(folder / review / file)):
        raise ValueError("unpaired or damaged evidence")
    with np.load(folder / review / file, allow_pickle=False) as main, np.load(folder / label / file,
                                                                           allow_pickle=False) as extra:
        arrays = traces(main, extra)
    spatial = [e for e in audit.get("phases", []) if e["unit"] == "mm"]
    arrays["top"] = np.abs([e["high_error"] for e in spatial])
    arrays["flank"] = np.abs([e[k] for e in spatial for k in ("left_error", "right_error")])
    arrays["curve"] = np.asarray([e["curve_rmse"] for e in spatial])
    metrics = summarize(arrays)
    row = report_row(record, meta, report, audit)
    row["twistPeak"] = audit.get("twist", {}).get("worst")
    row["twistSigned"] = audit.get("twist", {}).get("signed")
    for key in CROSS:
        cs = audit.get("crossings")
        row["cross_"+key] = sum(c[key] for c in cs) if cs is not None and all(key in c for c in cs) else None
    for name, part in zip(BENDS, ("arm", "leg")):
        windows = audit.get("swivel", {}).get("strict", {}).get("windows")
        row[name+"Windows"] = (sum(w["part"].endswith(part) for w in windows) if windows is not None else None)
    knees = list(audit.get("knee", {}).get("limbs", {}).values())
    for field, name in (("negative", "kneeNegative"), ("near_limit", "kneeNear"), ("below_limit", "kneeBelow")):
        row[name] = sum(k[field]["frames"] for k in knees) if knees else None
        row[name+"Seconds"] = sum(k[field]["seconds"] for k in knees) if knees else None
    heads = audit.get("headroom")
    row.update(near3=heads["any_fraction"] if heads else None,
               near1=heads["tighter"]["1"]["any_fraction"] if heads else None,
               near01=heads["tighter"]["0.1"]["any_fraction"] if heads else None,
               nearLongest1=heads["tighter"]["1"]["longest_s"] if heads else None)
    row.update(metrics)
    row.update(within80_20=bool(row["wristMax"] <= 80. and row["ankleMax"] <= 20.),
               pelvisDrift=bool(row["baseMax"] >= 50. or row["pelvisDegMax"] >= 30.))
    return row, arrays, audit


def combine(items):
    rows = [x[0] for x in items]
    def values(k):
        return [r[k] for r in rows if r[k] is not None]
    def total(k):
        return sum(values(k))
    result = summarize({k: np.concatenate([x[1][k] for x in items], axis=0) for k in items[0][1]})
    issues = sum((Counter(r["issues"]) for r in rows), Counter())
    for k in ("passed", "duration", "frames", "within80_20", "pelvisDrift", "checks", "world", "local", "excess",
              "detour", "active", "suspects", "seconds", "reviewSeconds", "orders", "touchWindows",
              "worldNative", "worldSubphase", "worldAdditional", "worldAlarm",
              "retry", "changed", "selfSeconds", "groundSeconds"):
        result[k] = total(k)
    timing = ("auditSeconds", "auditSetupSeconds", "candidateReviewSeconds", "candidateAuditSeconds")
    for k in timing:
        result[k] = total(k) if len(values(k)) == len(rows) else None
    # Component times are worker seconds. Exclude input conversion, shared setup and scheduling.
    stages = ("seconds", "reviewSeconds", "auditSeconds", "candidateReviewSeconds", "candidateAuditSeconds")
    result["measuredPerMin"] = (60*sum(result[k] for k in stages)/total("duration")
                                if all(result[k] is not None for k in stages) else None)
    for k in ("acc", "jerk", "quiet", "added", "slip", "noiseRms", "near3", "near1", "near01"):
        result[k+"Clip"] = np.mean(values(k)) if values(k) else None
    result["nearLongest1"] = max(values("nearLongest1"), default=None)
    for name in CROSS:
        k = "cross_"+name
        result[k] = total(k) if len(values(k)) == len(rows) else None
    for name in BENDS:
        k = name+"Windows"
        result[k] = total(k) if len(values(k)) == len(rows) else None
        result[k+"Clips"] = sum(v > 0 for v in values(k)) if len(values(k)) == len(rows) else None
    for name in ("kneeNegative", "kneeNear", "kneeBelow"):
        present = len(values(name)) == len(rows)
        result[name] = total(name) if present else None
        result[name+"Clips"] = sum(n > 0 for n in values(name)) if present else None
        result[name+"Seconds"] = total(name+"Seconds") if present else None
    for k in ("ground", "groundFrame", "self", "selfFrame", "limit", "velocity", "tendon", "jointA", "jointV",
              "worstLocal", "quantization", "twistPeak", "twistSigned"):
        result[k] = max(values(k), default=None)
    if len(values("twistPeak")) == len(rows):
        result["twistClips"] = sum(n > 1.5 for n in values("twistPeak"))
        result["twistMean"] = np.mean(values("twistPeak"))
        result["signedClips"] = sum(n > 1.5 for n in values("twistSigned"))
        result["signedMean"] = np.mean(values("twistSigned"))
    for k in ("suspects", "world", "local", "excess", "detour", "ground", "self"):
        result[k+"Clips"] = sum(v > 0. for v in values(k))
    # Never count a missing long-window diagnostic as a clean recording.
    full = len(values("longArcs")) == len(rows)
    result.update(longArcs=total("longArcs") if full else None, worstLong=max(values("worstLong")) if full else None,
                  longClips=sum(r["longArcs"] > 0 for r in rows) if full else None,
                  clear=sum(bool(r["passed"] and not r["suspects"] and not r["longArcs"])
                            for r in rows) if full else None)
    observed = all(result[name+"Windows"] is not None for name in BENDS)
    result["screened"] = (sum(bool(r["passed"] and not r["suspects"] and not r["longArcs"]
                                    and not r["elbowWindows"] and not r["kneeWindows"])
                              for r in rows) if full and observed else None)
    result.update(n=len(rows), issues=dict(issues), timePerMin=60*total("seconds") / total("duration"),
                  solver=dict(Counter(r["status"] or "other" for r in rows)),
                  clean=sum(r["passed"] and not r["suspects"] for r in rows))
    return clean(result)


def paired_swivel(before, after):
    """An apparent improvement can be caused by straightening the arm. Also use the shared observable set."""
    if not before or set(before) != set(after):
        return {}
    rows = {}
    for name, sl in zip(BENDS, (slice(0, 2), slice(2, 4))):
        samples = []
        for clip in sorted(before):
            a, av = before[clip]
            b, bv = after[clip]
            common = av[:, sl] & bv[:, sl]
            if common.any():
                samples.append(np.stack((a[:, sl][common], b[:, sl][common])))
        if not samples:
            rows[name] = dict(clips=0, n=0)
            continue
        combined = np.hstack(samples)
        changes = np.asarray([np.diff(np.percentile(p, 95, axis=1))[0] for p in samples])
        rows[name] = dict(clips=len(samples), n=combined.shape[1], p95=np.percentile(combined, 95, axis=1),
                          opposite=(combined > 90.+1.e-8).sum(1), recordingMedian=np.median(changes),
                          better=(changes < -1.e-6).sum(), worse=(changes > 1.e-6).sum())
    return clean(rows)


def paired(baseline, candidate, *, iterations=10000, seed=197703):
    """Paired differences per recording. Percentile intervals resample recordings, never adjacent frames."""
    ids = sorted(baseline)
    if ids != sorted(candidate):
        raise ValueError("paired comparison requires all recordings")
    for i in ids:
        if any(baseline[i][k] != candidate[i][k] for k in ("clip", "dataset", "frames", "policy")):
            raise ValueError("cannot pair these recordings")
    deltas = {}
    for metric in PAIRED:
        valid = [i for i in ids if baseline[i][metric] is not None and candidate[i][metric] is not None]
        if not valid:
            continue
        d = np.array([candidate[i][metric] - baseline[i][metric] for i in valid], float)
        if not np.isfinite(d).all():
            raise ValueError("non-finite measure")
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(d), size=(iterations, len(d)))
        ci = np.percentile(np.median(d[draws], axis=1), [2.5, 97.5]) if iterations else []
        deltas[metric] = dict(n=len(d), median=np.median(d), mean=np.mean(d), ci95=ci,
                              better=np.sum(d < -1e-6), tied=np.sum(np.abs(d) <= 1e-6), worse=np.sum(d > 1e-6))
    # Descriptive only. A reference envelope is never used for fitting, filtering clips or a quality decision.
    sensitivity = {}
    for slack in (0, 2, 5):
        subset = [i for i in ids if all(candidate[i][k] <= max(10., baseline[i][k]) + slack
                                       for k in ("wrist95", "ankle95"))]
        sensitivity[str(slack)] = dict(n=len(subset), passed=sum(candidate[i]["passed"] for i in subset))
    return clean(dict(n=len(ids), paired=deltas, sensitivity=sensitivity,
                      recovered=[i for i in ids if candidate[i]["passed"] > baseline[i]["passed"]],
                      regressed=[i for i in ids if candidate[i]["passed"] < baseline[i]["passed"]]))


def csv_file(path, rows):
    if not rows:
        return
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        keys = dict.fromkeys(k for row in rows for k in row)
        writer = csv.DictWriter(f, list(keys))
        writer.writeheader()
        writer.writerows(rows)


def subsets(records, cohorts=None):
    """An optional independent partition is specified before solving, keyed by complete recording ID."""
    by = defaultdict(list)
    datasets = {r["dataset"] for r in records}
    if cohorts is not None and (not isinstance(cohorts, dict)
                                or set(cohorts) != {r["id"] for r in records}
                                or not all(isinstance(g, str) and g.strip() for g in cohorts.values())):
        raise ValueError("cohort labels must cover exactly the compared recordings")
    for i, r in enumerate(records):
        by["all"].append(i)
        by[r["dataset"]].append(i)
        group = r["group"]
        if group == "all" or group in datasets or group.startswith("cohort/"):
            group = "group/"+group
        by[group].append(i)
        if cohorts is not None:
            by["cohort/"+cohorts[r["id"]]].append(i)
    return by


def components(root, batch, sets):
    data = []
    for r in batch:
        with np.load(root/r["id"]/"scale_components.npz", allow_pickle=False) as z:
            data.append(dict(z))
    return {g: {k: dist("", np.concatenate([data[i][k] for i in ids]), tail=True) for k in data[0]}
            for g, ids in sets.items()}


def tabulate(args):
    batch = records(args)
    methods = pairs(args.methods, args.scales)
    cohorts = load(args.cohorts) if getattr(args, "cohorts", None) else None
    sets = subsets(batch, cohorts)
    rows, tables, stages, windows, contacts, events = {}, {}, [], [], [], []
    phases, crossings, headroom, bends, knees, turns, planes = [], [], [], [], [], [], defaultdict(dict)
    for scale, method in methods:
        key = f"{scale}/{method}"
        items = []
        for rec in batch:
            row, arrays, evidence = read_record(args.out, rec, scale, method, args.review, args.label)
            items.append((row, arrays))
            turns.extend(dict(clip=row["clip"], method=key, **w) for w in evidence.get("twist", {}).get("peaks", []))
            if "swivel" in arrays:
                planes[key][row["clip"]] = (arrays["swivel"], arrays["observable"])
                for tag, report in (("all", evidence["swivel"]), ("strict", evidence["swivel"]["strict"])):
                    bends.extend(dict(clip=row["clip"], method=key, scope=tag, **w) for w in report["windows"])
            for part, stats in evidence.get("knee", {}).get("limbs", {}).items():
                knees.append(dict(clip=row["clip"], method=key, part=part, minDeg=stats["min_deg"],
                                  lowerDeg=stats["lower_deg"], negative=stats["negative"]["frames"],
                                  near=stats["near_limit"]["frames"], longestNear=stats["near_limit"]["longest_s"],
                                  below=stats["below_limit"]["frames"], neutralP95=stats["zero_lever_mm"]["p95"],
                                  correctedP95=stats["corrected_lever_mm"]["p95"]))
            for stage, info in evidence["stages"].items():
                desc = dict(clip=row["clip"], method=key, stage=stage)
                stages.append(dict(**desc, candidates=info["candidates"], excursion=info["excursion"],
                                   longArcs=len(info["long"]) if "long" in info else None,
                                   **info["counts"]))
                windows.extend(dict(**desc, **item) for item in info["windows"])
                events.extend(dict(**desc, **item) for item in info["events"])
                events.extend(dict(**desc, **item) for item in info.get("long", []))
            contacts.extend(dict(clip=row["clip"], method=key, **item) for item in evidence["touch"])
            phases.extend(dict(clip=row["clip"], method=key, **item) for item in evidence.get("phases", []))
            crossings.extend(dict(clip=row["clip"], method=key, **item) for item in evidence.get("crossings", []))
            if "headroom" in evidence:
                h = evidence["headroom"]
                for joint, item in h["joints"].items():
                    tight = h["tighter"]["1"]["joints"][joint]
                    exact = h["tighter"]["0.1"]["joints"][joint]
                    headroom.append(dict(clip=row["clip"], method=key, joint=joint, minDeg=item["min_deg"],
                                         minFrame=item["min_frame"], side=item["side"],
                                         near3=item["fraction"], longest3=item["longest_s"],
                                         near1=tight["fraction"], longest1=tight["longest_s"],
                                         near01=exact["fraction"], longest01=exact["longest_s"]))
        tables[key] = {g: combine([items[i] for i in indexes]) for g, indexes in sets.items()}
        rows[key] = {item[0]["clip"]: item[0] for item in items}
        v = tables[key]["all"]
        print(key, len(items), "W A base float jerk suspects pass",
              *[round(float(v[k]), 2) if v[k] is not None else "-" for k in
                ("wrist95", "ankle95", "base95", "float95", "jerkClip", "suspects", "passed")], flush=True)
    comparisons = {base: {k: paired(rows[base], rows[k], iterations=args.iterations)
                          for k in rows if k != base} for base in args.compare}
    for base, methods in comparisons.items():
        for k, item in methods.items():
            item["sharedSwivel"] = paired_swivel(planes[base], planes[k])
    result = dict(version=versions(robot()), manifest_hash=file_hash(args.manifest), split=args.split,
                  bootstrap=args.iterations, samples=len(batch), summary=tables, paired=comparisons,
                  components=components(args.out, batch, sets), recordings=rows)
    if cohorts is not None:
        result.update(cohorts=cohorts, cohorts_sha256=file_hash(args.cohorts))
    dest = args.dest
    dest.mkdir(parents=True, exist_ok=False)
    dump(dest / "summary.json", result)
    csv_file(dest / "recordings.csv", [x for a in rows.values() for x in a.values()])
    csv_file(dest / "summary.csv", [dict(method=k, stratum=s, **v) for k, b in tables.items() for s, v in b.items()])
    csv_file(dest / "contrasts.csv", [dict(reference=b, method=k, measure=m, **stat)
                                      for b, col in comparisons.items() for k, item in col.items()
                                      for m, stat in item["paired"].items()])
    csv_file(dest / "stages.csv", stages)
    csv_file(dest / "windows.csv", windows)
    csv_file(dest / "near-contact.csv", contacts)
    csv_file(dest / "phases.csv", phases)
    csv_file(dest / "crossings.csv", crossings)
    csv_file(dest / "headroom.csv", headroom)
    csv_file(dest / "excursions.csv", events)
    csv_file(dest / "swivel.csv", bends)
    csv_file(dest / "knees.csv", knees)
    csv_file(dest / "twist.csv", turns)
    return result


def main():
    p = parser()
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--compare", nargs="+", default=["team/hierarchy"])
    p.add_argument("--review", default="review")
    p.add_argument("--label", default="audit")
    p.add_argument("--iterations", type=int, default=10000)
    p.add_argument("--cohorts", type=Path, help="optional JSON mapping from each compared clip ID to one cohort")
    p.add_argument("--dest", type=Path, required=True)
    args = p.parse_args()
    if args.dest.exists() or args.iterations < 0 or not args.label.isidentifier() or not args.review.isidentifier():
        p.error("use a fresh report destination, valid labels and non-negative bootstrap count")
    tabulate(args)


if __name__ == "__main__":
    main()
