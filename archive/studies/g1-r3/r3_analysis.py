"""Summarize the complete paired study. No optimizer or action-specific tuning is used here.

python archive/studies/g1-r3/r3_analysis.py RUN DEST --workers 4
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import protocol
from r3_statistics import ALL, FLAGS, PRIMARY, paired

from roto.g1.r3_release import validate
from roto.g1.r3_solver import trigger
from roto.quality.files import clean, dump, load
from roto.quality.source import file_hash
from roto.scale import episodes, tables

REGISTRATION = "08e6536cb1ad93c4954ba87a3b2253559fde51ca65645ef689d3f5e02aaf76d3"
DISPLAY = ("T", "H", "TB40", "TQ40", "B40", "Q40", "B40_full", "Q40_full")
BRANCH = ("branch", "short_window", "long_window", "persistent_elbow", "check_knee",
          "returnRad", "handExtra", "twistSigned")
POOLED = ("wrist", "ankle", "relativeW", "relativeA", "upper", "forearm", "leg", "base", "float", "planted",
          "slide", "wristDeg", "ankleDeg", "pelvisDeg", "chestDeg", "touch", "peakErr", "phase", "rate_mae",
          "increment")
EVENT_PAIRS = (*PRIMARY, ("T", "H"), ("H", "B40"), ("H", "Q40"), ("B40", "B40_full"), ("Q40", "Q40_full"))
BINDS = ("actual", "ownXYZ", "baseXYZ", "ownBaseXYZ", "elbowVectors", "swivel", "observable", "q", "arc", "fast")
POSTURES = ("left_arm", "right_arm", "left_leg", "right_leg")


def dist(a):
    return 1000.*np.linalg.norm(a, axis=-1)


def scalar(x):
    return None if x is None else max(x, 0.)


def enrich(row, arrays):
    w, a = arrays["wrist"], arrays["ankle"]
    error = np.column_stack((w, a))
    if error.shape != (row["frames"], 4) or not np.isfinite(error).all():
        raise ValueError("incorrect endpoint measurements")
    np.testing.assert_allclose(dist(arrays["actual"]-arrays["ownXYZ"]), error, atol=1.e-7, rtol=0.)
    np.testing.assert_allclose([row["wrist95"], row["ankle95"]], [np.percentile(m, 95) for m in (w, a)],
                               atol=1.e-7, rtol=0.)
    if bool(trigger(row)) == bool(row["released"]):
        raise ValueError("release mismatch")
    maximum = max(row["wrist95"], row["ankle95"])
    single = np.percentile(error, 95, axis=0)
    simultaneous = np.percentile(error.max(1), 95)
    alerts = set(trigger(row))
    base = dict(own10=int(maximum <= 10.), released10=int(row["released"] and maximum <= 10.),
                strict10=int(single.max() <= 10.), simultaneous10=int(simultaneous <= 10.),
                simultaneous95=simultaneous, leftW95=single[0], rightW95=single[1],
                leftA95=single[2], rightA95=single[3], motionOver=max(maximum-10., 0.),
                physical_ok=1-protocol.screen(row), noPelvisWarning=int(not row["pelvisDrift"]),
                branchClear=int(not any(k in alerts or "dense_"+k in alerts for k in BRANCH)),
                returnExcess=scalar(row["returnRad"]), wristExcess=scalar(row["wristReturn"]),
                excessHand=scalar(row["handExtra"]), perMin=60.*row["seconds"]/row["duration"],
                verifiedPerMin=60.*row["measuredSeconds"]/row["duration"])
    result = clean({**row, **base})
    if set(ALL) - set(result):
        raise ValueError(f"incomplete recording statistics: {set(ALL)-set(result)}")
    return result


def masks(a, b, i):
    q1 = a["swivel"][:, i] > 90.+1.e-8
    q2 = b["swivel"][:, i] > 90.+1.e-8
    x, y = a["observable"][:, i], b["observable"][:, i]
    if any(np.any(z["observable"][:, i] & ~np.isfinite(z["swivel"][:, i])) for z in (a, b)):
        raise ValueError("observability contradicts measured angle")
    joint = x & y
    lost = x & q1 & ~y
    loose = np.isfinite(b["swivel"][:, i])
    return dict(total=len(x), before_valid=x.sum(), after_valid=y.sum(), common=joint.sum(),
                before_opposite=(x & q1).sum(), after_opposite=(y & q2).sum(),
                common_before=(joint & q1).sum(), common_after=(joint & q2).sum(),
                common_persistent=(joint & q1 & q2).sum(), added=(joint & ~q1 & q2).sum(),
                new_visibility=(~x & y & q2).sum(), lost_visibility=lost.sum(),
                lost_still_opposite=(lost & q2).sum(), lost_unobservable=(lost & ~loose).sum())


def cases(clip, x, y, a, b):
    """Save exact windows lost or gained by strict visibility. Unclassified samples are never credited as repairs."""
    from roto.quality.evidence import spans
    for arm in range(2):
        old, new = a["swivel"][:, arm], b["swivel"][:, arm]
        s, t = a["observable"][:, arm], b["observable"][:, arm]
        label = np.where(s & (old > 90.+1.e-8), np.where(t, 1, 2), np.where(t & (new > 90.+1.e-8), 3, 0))
        for i, tag in enumerate(("shared_old", "lost_visibility", "new_opposite"), 1):
            for p, q in spans(label == i, min_len=1):
                w = slice(p, q+1)
                def med(ray):
                    mask = ray[w][np.isfinite(ray[w])]
                    return np.median(mask) if len(mask) else None
                yield dict(clip=clip, baseline=x, method=y, part=POSTURES[arm], tag=tag, start=p, stop=q, n=q-p+1,
                           before_deg=med(old), after_deg=med(new), before_strict=s[w].sum(), after_strict=t[w].sum(),
                           before_offset_mm=med(a["elbowVectors"][:, arm, 2]),
                           after_offset_mm=med(b["elbowVectors"][:, arm, 2]), after_valid=np.isfinite(new[w]).sum(),
                           after_over90=(new[w] > 90.+1.e-8).sum(), after_under15=(new[w] < 15.).sum())


def landmarks(a, b):
    """Target shift, its base component and actual motion separation all use the same joint origins and clock."""
    out = {}
    for name, key, base in (("mapping", "ownXYZ", "ownBaseXYZ"), ("export", "actual", "baseXYZ")):
        shift = b[key]-a[key]
        root = b[base]-a[base]
        rel = shift-root[:, None, :]
        for tag, z in (("W", shift[:, :2]), ("A", shift[:, 2:]), ("Base", root),
                       ("relW", rel[:, :2]), ("relA", rel[:, 2:])):
            values = dist(z)
            out.update(tables.dist(name+tag, values, tail=True))
    return out


def collect_events(data):
    report = dict(events=data["events"], branch_review=data["subphase"])
    audit = dict(stages=dict(export=data["local"]), swivel=dict(strict=dict(windows=data["bends"])))
    return episodes.collect(report, audit)


def summarize_group(rows, arrays):
    """Count whole recordings, worker seconds and disjoint event denominators. Pool samples separately."""
    n = len(rows)
    totals = {k: sum(r[k] for r in rows) for k in (*FLAGS, "frames", "duration", "seconds", "measuredSeconds",
              "retry", "changed", "denseChecks", "world", "worldNative", "worldSubphase", "worldAdditional",
              "local", "detour", "excess", "suspects", "longArcs", "elbowWindows", "kneeWindows", "over80",
              "over20", "peaks", "miss", "source_stanceN", "source_slideN", "orders", "touchWindows",
              "kneeNegativeSeconds", "kneeNearSeconds", "elbowStrictOpposite", "kneeStrictOpposite")}
    totals.update(total=n, worst_clip=max(rows, key=lambda r: r["measuredSeconds"])["clip"],
                  max_checked_s=max(r["measuredSeconds"] for r in rows),
                  generation_per_min=60.*totals["seconds"]/totals["duration"],
                  checked_per_min=60.*totals["measuredSeconds"]/totals["duration"])
    for k in ("ground", "self", "limit", "velocity", "tendon", "nearLongest1", "returnRad", "handExtra", "twistSigned"):
        totals[k+"_max"] = max((r[k] for r in rows if r[k] is not None), default=None)
    for k in ("world", "suspects", "longArcs", "elbowWindows", "kneeWindows", "peaks", "source_stanceN",
              "source_slideN", "orders", "touchWindows"):
        totals[k+"_clips"] = sum(r[k] > 0 for r in rows)
    for k in ("handExtra", "returnRad", "twistSigned"):
        totals[k+"_clips"] = sum((r[k] or 0.) > 1.5 for r in rows)
    result = {}
    for key in POOLED:
        data = np.concatenate([m[key].ravel() for m in arrays])
        if not np.isfinite(data).all():
            raise ValueError("invalid pooled samples: "+key)
        result.update(tables.dist(key, data, tail=True))
    return clean(dict(counts=totals, pooled=result))


def receipt_info(run, clip, tag, report):
    local = run/clip
    for key, s in report["scores"].items():
        relative = s["method"]
        path = local/(relative+".json")
        meta = load(path)
        if s["sha256"] != meta["output_sha256"] or s["sha256"] != file_hash(path.with_suffix(".npz")):
            raise ValueError("different export in score ledger")
        if key != "base" and report["trials"][key]["receipt"] != file_hash(path):
            raise ValueError("candidate metadata changed")
        yield dict(clip=clip, profile=tag, kind=key, method=relative, initial=meta["projected"],
                   sha256=s["sha256"], trigger=report["triggered"], full=report["selected"]["full"] == key,
                   eligible=not s["reasons"], remaining=s["alerts"], loss=s["loss"], rejected=s["reasons"],
                   warm_s=meta["warm_s"], solve_s=meta["solve_s"], budget_s=meta.get("budget_s"),
                   stop=meta["solver"]["reason"], iterations=meta["solver"]["iterations"],
                   active=meta.get("active"), sides=meta.get("sides"))



def load_groups(run, clip, signature):
    entry = validate(run, clip, signature)
    if entry["codes"] != list(protocol.CODES):
        raise ValueError("analysis needs the full paired protocol")
    root = run/"results"/clip
    arrays, trace, detail, rows = {}, {}, {}, {}
    with np.load(run/clip/"targets.npz", allow_pickle=False) as src:
        time, clock = src["time"], src["source_frame"]
        goals = {k: src[k] for k in ("r3", "team")}
    if len(time) != entry["frames"]:
        raise ValueError("length mismatch")
    from roto.g1.r3_metrics import KEYS
    identity = None
    for code in protocol.CODES:
        detail[code] = load(root/(code+".json"))
        r = detail[code]["row"]
        key = r["trace_key"]
        if key not in trace:
            path = root/(key+".npz")
            with np.load(path, allow_pickle=False) as contents:
                trace[key] = (file_hash(path), {k: contents[k] for k in (*POOLED, *BINDS)})
        digest, arrays[code] = trace[key]
        actual = run/clip/(r["method"]+".npz")
        scale = r["method"].split("/")[0]
        if (scale != ("team" if code.startswith("T") else "r3") or r["clip"] != clip or r["code"] != code
                or digest != r["evidence_hash"] or r["exported"] != file_hash(actual)
                or not np.array_equal(goals[scale][:, KEYS], arrays[code]["ownXYZ"])):
            raise ValueError(f"incompatible source or method {clip}:{code}")
        anchors = (r["source"], r["goal_hash"], r["dataset"], r["group"],
                   [(p["kind"], p["start"], p["frame"], p["stop"]) for p in detail[code]["phases"]],
                   [(s["part"], s["start"], s["stop"], s["mode"], s["reference"]) for s in detail[code]["supports"]])
        if identity is None:
            identity = anchors
        if anchors != identity:
            raise ValueError("mismatched source windows")
        rows[code] = enrich(r, arrays[code])
    return rows, arrays, detail, time, clock


def items(row):
    return {k: json.dumps(v, ensure_ascii=False, separators=(",", ":")) if isinstance(v, (list, dict)) else v
            for k, v in clean(row).items()}


def diagnostics(run, clip, signature):
    rows, arrays, details, time, clock = load_groups(run, clip, signature)
    saved = defaultdict(list)
    for x, y in EVENT_PAIRS:
        a, b = arrays[x], arrays[y]
        names = dict(clip=clip, baseline=x, method=y)
        paired_windows = episodes.pair(collect_events(details[x]), collect_events(details[y]), time,
                                       source_frame=clock, strict=np.stack([a["observable"], b["observable"]]))
        saved["episodes"].extend({**names, **e} for e in paired_windows)
        saved["cases"].extend(cases(clip, x, y, a, b))
        for i, part in enumerate(POSTURES):
            saved["plane"].append(dict(**names, part=part, **masks(a, b, i)))
        saved["shifts"].append(dict(**names, **landmarks(a, b)))
    for key in ("B40", "Q40"):
        report = load(run/"results"/clip/(key+"-decision.json"))
        saved["ledger"].extend(receipt_info(run, clip, key, report))
        for suffix, choice in report["selected"].items():
            alt = rows[key+"_"+suffix]
            s = report["scores"][choice]
            if s["sha256"] != alt["exported"] or s["alerts"] != alt["alerts"]:
                raise ValueError("inconsistent selection record")
            saved["selection"].append(dict(clip=clip, profile=key, variant=suffix, candidate=choice,
                                           changed=alt["changed"], included=report["included"][suffix],
                                           trigger=report["triggered"], active=report["active"], remaining=s["alerts"],
                                           released=alt["released"], screened=alt["screened"],
                                           before_loss=report["scores"]["base"]["loss"], loss=s["loss"],
                                           work=alt["retryGeneration"], review=alt["retryCheck"],
                                           decision=alt["decisionSeconds"]))
    for m in DISPLAY:
        d, r = details[m], rows[m]
        for key in ("phases", "supports", "returns", "hand", "speed"):
            saved[key].extend(dict(clip=clip, code=m, **e) for e in d[key])
        for key in ("events", "dense_events"):
            saved["alarms"].extend(dict(**e, code=m, replay=key, note=e["kind"] == "endpoint")
                                    for e in d[key])
        for e in collect_events(d):
            saved["branch"].append(dict(clip=clip, code=m, **e))
        if r["alerts"]:
            saved["pending"].append(dict(clip=clip, code=m, issues=r["alerts"], group=r["group"],
                                         screened=r["screened"], wrist95=r["wrist95"], ankle95=r["ankle95"]))
    # Drop the arrays used only for local comparisons before sending back the data for pooling.
    for z in arrays.values():
        for k in BINDS:
            z.pop(k, None)
    return rows, arrays, {k: [items(r) for r in v] for k, v in saved.items()}


def verify_header(run, *, preregistered=True):
    index = load(run/"complete.json")
    for k, h in index.items():
        if file_hash(run/k) != h:
            raise ValueError("inconsistent global receipt: "+k)
    settings = load(run/"settings.json")
    ids = settings["ids"]
    if not ids or len(set(ids)) != len(ids) or not settings["benchmark"]:
        raise ValueError("not a complete benchmark")
    if set(index) != {"settings.json", "recordings.csv", "robot/index.json", "robot/index.csv", "summary.json",
                      *("complete/"+c+".json" for c in ids)}:
        raise ValueError("incomplete study index")
    if preregistered:
        plan = load(run/"preregistered.json")
        if (plan["settings"] != index["settings.json"] or plan["evidence"]["ids"] != ids
                or plan["evidence"]["seal"] != protocol.SAMPLE or plan["methods"] != list(protocol.CODES)
                or plan["script"] != file_hash(Path(protocol.__file__))
                or plan["text"] != file_hash(protocol.HERE/"PROTOCOL.md") or len(ids) != 96
                or file_hash(run/"preregistered.json") != REGISTRATION):
            raise ValueError("different preregistration")
    return ids, index["settings.json"]


def summarize(run, dest, *, workers=2, preregistered=True, draws=protocol.DRAWS):
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

    start = perf_counter()
    ids, sig = verify_header(run, preregistered=preregistered)
    if preregistered and draws != protocol.DRAWS:
        raise ValueError("different bootstrap")
    groups, traces, files = [], [], defaultdict(list)
    pool = ThreadPoolExecutor if workers == 1 else ProcessPoolExecutor
    with pool(max_workers=workers) as ex:
        jobs = [ex.submit(diagnostics, run, i, sig) for i in ids]
        for n, task in enumerate(jobs, 1):
            rows, arrays, pieces = task.result()
            for k, data in pieces.items():
                files[k].extend(data)
            groups.append(rows)
            traces.append(arrays)
            if n % 12 == 0:
                print("recordings", n, "elapsed", round(perf_counter()-start, 2), flush=True)
    summary = {k: summarize_group([g[k] for g in groups], [z[k] for z in traces]) for k in protocol.CODES}
    for k, record in load(run/"summary.json").items():
        if any(record[j] != summary[k]["counts"]["retry" if j == "triggered" else j] for j in record):
            raise ValueError("index and trial counts differ")
    if preregistered:
        choice = load(run/"choice.json")
        if choice != protocol.choose(*[[g[k] for g in groups] for k in ("B40_full", "Q40_full")]):
            raise ValueError("decision differs from frozen results")
    else:
        choice = None
    for category in ("dataset", "group"):
        for v in sorted(set(g["T"][category] for g in groups)):
            ids_ = [i for i, g in enumerate(groups) if g["T"][category] == v]
            for k in DISPLAY:
                data = summarize_group([groups[i][k] for i in ids_], [traces[i][k] for i in ids_])
                files["strata"].append(dict(tag=category, value=v, code=k, **data["counts"], **data["pooled"]))
    print("bootstrap", draws, flush=True)
    files["paired"], files["cohorts"] = paired(groups, draws=draws)
    files["summary"] = [dict(code=k, **v["counts"], **v["pooled"]) for k, v in summary.items()]
    files["clips"] = [items(row) for g in groups for row in g.values()]
    dest.mkdir(parents=True, exist_ok=False)
    dump(dest/"summary.json", summary)
    dump(dest/"clips.json", groups)
    for key, data in files.items():
        tables.csv_file(dest/(key+".csv"), data)
    dump(dest/"index.json", dict(signature=sig, recordings=ids, n=len(ids), choice=choice,
                                 source=file_hash(run/"complete.json"), draws=draws, seed=protocol.RNG,
                                 sizes={k: len(v) for k, v in files.items()}, wall_s=perf_counter()-start,
                                 hashes={k.name: file_hash(k) for k in sorted(dest.iterdir())}))
    print("saved", dest, "elapsed", round(perf_counter()-start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    options = parser.parse_args()
    summarize(options.run, options.dest, workers=options.workers)
