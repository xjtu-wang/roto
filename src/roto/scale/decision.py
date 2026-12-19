"""A conservative full-export decision. All candidates keep their own verdict and cost, including rejected ones."""
import math
import shutil
from collections import defaultdict
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..quality.evidence import Policy
from ..quality.files import dump, load
from ..quality.source import file_hash
from ..retarget.clip import versions
from .axial import migration, signed_migration
from .local import REVIEW
from .study import execute, parser, records, robot
from .tables import read_record

# Units are millimetres, degrees, milliseconds and physical radian derivatives. The clearances below are
# on independently recomputed signed geometry. The wrist and ankle scales are smooth loss parameters.
SCALES = {
    "wrist95": (10., 1.5), "ankle95": (10., 1.5), "wrist99": (20., .6), "ankle99": (18., .6),
    "wristMax": (55., .35), "ankleMax": (30., .35), "relativeW95": (30., .6), "base95": (25., .8),
    "pelvisDeg95": (8., .35), "chestDeg95": (10., .5), "wristDeg95": (12., .5), "ankleDeg95": (12., .4),
    "upper95": (20., .5), "forearm95": (20., .5), "leg95": (18., .4),
    "float95": (12., .65), "planted95": (20., .5), "slide95": (40., .35),
    "touch95": (40., .7), "touchMax": (70., .3), "peakErrMean": (.12, .8),
    "phase95": (40., .4), "speedPhase95": (25., .4), "quiet": (.12, .5), "jerk": (650., .45),
    "worstLocal": (1.5, 1.), "jointA": (400., .3), "twistPeak": (1.5, .35), "twistSigned": (1.5, .35),
    "curve95": (25., .4), "top95": (30., .2), "flank95": (30., .2),
    "near1": (.25, .30), "nearLongest1": (1., .25),
}
PROTECTED = ("slip", "float", "slide_direction", "order", "cross_lost", "touch", "peak")
HARD = ("ground", "self", "velocity", "limit", "tendon")


def loss(row):
    """Pseudo-Huber gives progressively less benefit near zero. No endpoint distance changes eligibility."""
    # Score the largest excursion once. A fast event and slow travel can refer to the same motion.
    row = dict(row, worstLocal=max(row["worstLocal"], row.get("worstLong") or 0.))
    parts = {key: weight * (math.hypot(1., row[key] / scale) - 1.) for key, (scale, weight) in SCALES.items()
             if row.get(key) is not None}
    parts.update(review=.6*row["local"] + .45*row["detour"] + .18*row["excess"] + .45*row["world"]
                 + .25*row["longArcs"] + .6*(row.get("elbowWindows") or 0),
                 defects=.5*sum(row["issues"].get(k, 0) for k in PROTECTED)
                         + .2*row["issues"].get("jitter", 0) + .6*row["speedMissing"])
    return parts


def needs_retry(row):
    return bool(row["issues"] or row["suspects"] or row["longArcs"] or row.get("elbowWindows"))


def evidence(review, audit):
    """Keep the channels separate. A new local excursion cannot hide behind an old fast-gesture suspicion."""
    index = defaultdict(list)

    def add(name, part, event, rad=None):
        index[(name, part)].append((event["start"], event["stop"], event["peak"], rad))

    exported = audit["stages"]["export"]
    for e in audit.get("swivel", {}).get("strict", {}).get("windows", ()):
        if e["part"].endswith("_arm"):
            add("elbow", e["part"], e, math.radians(e["peak_deg"]))
    for e in exported["long"]:
        add("long_arc", e["part"], e, e["excursion"])
    for e in exported["events"]:
        if e["reason"] in REVIEW:
            add(e["reason"], e["part"], e, e["excursion"])
    for e in review["events"]:
        if e["kind"] == "branch":
            add("world", e["part"], e, e["value"])
        elif e["kind"] in (*PROTECTED, "jitter"):
            add(e["kind"], e["part"], e)
    for e in review["branch_review"]:
        add("subphase", e["part"], e, e["travel_rad"])
    for e in review["speed_peaks"]:
        if not e["hit"]:
            index[("speed", str(e["end"]))].append((e["frame"],)*3 + (None,))
    return dict(index)


def displaced(before, after, fps):
    """Require a distinct overlapping predecessor per event, on the same chain and near its old peak."""
    failures = []
    for key, new in after.items():
        old = before.get(key, ())
        name, part = key
        radius = round(.075*fps)
        possible = np.zeros((len(new), len(old)), dtype=bool)
        for i, (a, b, k, r) in enumerate(new):
            for j, (c, d, h, t) in enumerate(old):
                possible[i, j] = (max(a, c) <= min(b, d) and abs(k-h) <= radius
                                  and (r is None or r <= t + .05))
        if len(new) > len(old) or not possible[linear_sum_assignment(~possible)].all():
            failures.append(f"unmatched_{name}_{part}")
    return failures


def reasons(old, new):
    """No new hard failure or source event loss. Reject newly evident excursions and deterioration at seams."""
    if any(old[k] != new[k] for k in ("clip", "policy", "duration", "frames", "scale", "source")):
        raise ValueError("decision spans different recording, reference, policy or clock")
    out = displaced(old["evidence"], new["evidence"], (old["frames"]-1)/old["duration"])
    if ("twist" in old) != ("twist" in new):
        raise ValueError("mixed arm rotation evidence")
    if "twist" in old and migration(old["twist"], new["twist"], (old["frames"]-1)/old["duration"]):
        out.append("new_arm_twist")
    if "net" in old and signed_migration(old["net"], new["net"], (old["frames"]-1)/old["duration"]):
        out.append("new_signed_twist")
    cfg = Policy()
    for k, tol in zip(HARD, (cfg.ground_mm, cfg.collision_mm, cfg.speed_tol, cfg.limit_rad, cfg.limit_rad)):
        x = new[k]
        if x is None:
            out.append("unknown_" + k)
        elif x > tol or (k in ("ground", "self") and x > old[k]+.05):
            out.append(k)
    for k in PROTECTED:
        if new["issues"].get(k, 0) > old["issues"].get(k, 0):
            out.append("new_" + k)
    if new["speedMissing"] > old["speedMissing"]:
        out.append("missed_speed")
    # A lost crossing or a newly inverted depth can be shorter than the coarser duration alarms.
    if "crossings" in old:
        if [(x["start"], x["stop"], x["sign"]) for x in old["crossings"]] != [
                (x["start"], x["stop"], x["sign"]) for x in new["crossings"]]:
            raise ValueError("inconsistent crossing windows")
        for a, b in zip(old["crossings"], new["crossings"]):
            if (b["wrong"] > a["wrong"] or b["added"] > a["added"]+1
                    or b["ordered_kept"] < a["ordered_kept"]-1 or b["strong_kept"] < a["strong_kept"]-1
                    or b.get("strong_both", 0) < a.get("strong_both", 0)-1):
                out.append("crossing_regression")
                break
    if new["passed"] < old["passed"]:
        out.append("lost_pass")
    if new["local"] > old["local"] or new["world"] > old["world"] or new["suspects"] > old["suspects"]:
        out.append("more_suspects")
    if (new.get("elbowWindows") or 0) > (old.get("elbowWindows") or 0):
        out.append("new_elbow")
    if new["worstLocal"] > old["worstLocal"] + .05:
        out.append("larger_excursion")
    if (new.get("worstLong") or 0.) > (old.get("worstLong") or 0.) + .05:
        out.append("larger_long_excursion")
    if (needs_retry(old) and new["suspects"] >= old["suspects"] and new["longArcs"] >= old["longArcs"]
            and new["worstLocal"] > old["worstLocal"] - .15
            and (new.get("worstLong") or 0.) > (old.get("worstLong") or 0.) - .15
            and (new.get("elbowWindows") or 0) >= (old.get("elbowWindows") or 0)
            and not any(new["issues"].get(k, 0) < n for k, n in old["issues"].items())):
        out.append("no_target_reduction")
    for k, slack in (("base95", 4.), ("chestDeg95", 2.), ("wristDeg95", 4.), ("upper95", 5.),
                     ("forearm95", 5.), ("float95", 2.), ("touchMax", 6.), ("leg95", 4.),
                     ("planted95", 3.), ("slide95", 4.), ("quiet", .012), ("jerk", 35.),
                     ("top95", 5.), ("flank95", 5.), ("curve95", 3.)):
        if old[k] is not None and (new[k] is None or new[k] > 1.15 * old[k] + slack):
            out.append(k)
    return out


def choose(original, candidates):
    baseline = loss(original)
    best, best_score = original["method"], sum(baseline.values())
    log = [dict(method=best, terms=baseline, loss=best_score, reasons=[])]
    for item in candidates:
        why = reasons(original, item)
        scores = loss(item)
        score = sum(scores.values())
        if score >= sum(baseline.values()) - 1.e-5:
            why.append("no_improvement")
        log.append(dict(method=item["method"], terms=scores, loss=score, reasons=why))
        if not why and score < best_score - 1.e-5:
            best, best_score = item["method"], score
    return best, log


def enrich(row, review, audit, path):
    """Same verified evidence for selection and for the later archive replay."""
    if "twist" in audit:
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
            row["twist"] = z["twist_path"]
            row["net"] = np.vstack((np.zeros(2), np.cumsum(z["twist_robot"] - z["twist_human"], axis=0)))
    row.update(evidence=evidence(review, audit), source=review["source_hash"], crossings=audit["crossings"],
               audit_hash=file_hash(path))
    return row


def decide(record, scale, args):
    folder = args.out / record["id"] / scale
    begin = perf_counter()
    def summary(name):
        row, _, audit = read_record(args.out, record, scale, name, args.review, args.label)
        review = load(folder / args.review / (name+".json"))
        return enrich(row, review, audit, folder / args.label / (name+".json"))
    base = summary(args.initial)
    inspected = [base]
    if needs_retry(base):
        inspected.extend(summary(name) for name in args.candidates)
    selected, history = choose(base, inspected[1:])
    name = selected.split("/")[1]
    original = folder/(name+".npz")
    digest = file_hash(original)
    meta = load(folder/(name+".json"))
    inspected_sha = {r["method"]: r["exported"] for r in inspected}
    file, path = folder/(args.tag+".npz"), folder/(args.tag+".json")
    key = dict(version=args.version, input_record=record, source_hash=meta["source_hash"], method=args.tag,
               scale=scale, primary=args.initial, declared=args.candidates, inspected=inspected_sha,
               audits={r["method"]: r["audit_hash"] for r in inspected},
               selected=selected, output_sha256=digest)
    if path.exists():
        old = load(path)
        if any(old.get(k) != v for k, v in key.items()) or file_hash(file) != digest:
            raise FileExistsError("different selection or inputs")
        return dict(clip=record["id"], reused=True)
    # Charge all inspected candidates even if rejected. Avoid counting an exact reused initial export twice.
    cost = base["seconds"]
    base_seed = load(folder/(args.initial+".json")).get("initial_sha256")
    for row in inspected[1:]:
        info = load(folder/(row["method"].split("/")[1]+".json"))
        # Patches explicitly declare their parent and alternate generation costs.
        if info.get("seed_sha256") == base["exported"] or info.get("initial_sha256") == base["exported"]:
            cost += row["solveSeconds"]
            if f"{scale}/{info.get('alternate')}" not in inspected_sha:
                cost += info.get("alternate_s", 0.)
        elif base_seed and info.get("initial_sha256") == base_seed:
            cost += row["solveSeconds"]
        elif base_seed and info.get("local_initial_sha256") == base_seed:
            # The other mapping's arm seed is additional. Its local torso/leg start is already paid for.
            cost += row["seconds"] - base["initSeconds"]
        else:
            cost += row["seconds"]
    shutil.copyfile(original, file)
    if file_hash(file) != digest:
        raise IOError("selected export changed during copy")
    delta = perf_counter()-begin
    audits = [r["auditSeconds"] for r in inspected]
    dump(path, dict(**key, history=history, warm_s=cost, solve_s=delta,
                    candidate_review_s=sum(r["reviewSeconds"] for r in inspected),
                    candidate_audit_s=sum(audits) if None not in audits else None,
                    trigger=needs_retry(base), changed=digest != base["exported"]))
    return dict(clip=record["id"], trigger=needs_retry(base), selected=selected, changed=digest != base["exported"])


def main():
    p = parser()
    p.add_argument("--initial", required=True)
    p.add_argument("--candidates", nargs="+", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--review", default="review")
    p.add_argument("--label", default="verified")
    args = p.parse_args()
    names = [args.initial, args.tag, *args.candidates]
    if not all(n.replace("-", "").isalnum() for n in names) or len(names) != len(set(names)):
        p.error("choose unique, simple method names")
    if not all(n.isidentifier() for n in (args.review, args.label)):
        p.error("choose simple measurement folders")
    args.version = versions(robot())
    if args.version["git_dirty"]:
        p.error("use a clean checkout")
    execute(decide, [(r, s, args) for r in records(args) for s in args.scales], args.workers)


if __name__ == "__main__":
    main()
