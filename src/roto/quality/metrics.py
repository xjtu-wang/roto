"""Aggregate per-sample evidence without treating short clips as though they were long ones."""
from collections import Counter

import numpy as np

from .verify import CHAINS


def samples(archive, report):
    with np.load(archive, allow_pickle=False) as z:
        end = z["end_mm"].ravel()
        sole = z["soles"]
        count = sum(len(ids) * int(z[part + "_quiet"].sum()) for part, (ids, _) in CHAINS.items())
    support = [s for s in report["supports"] if s["confidence"] >= .7]
    heights = [sole[s["start"]:s["stop"] + 1, s["foot"], s["corner"], 2] for s in support]
    height = np.maximum(np.concatenate(heights), 0.) * 1000. if heights else np.empty(0)
    return dict(end_mm=end, float_mm=height, quiet_count=count)


def percentile(series, p=50):
    valid = [x for x in series if x is not None]
    return float(np.percentile(valid, p)) if valid else None


def rate(n, d):
    return n / d if d else None


def summarize(rows, threshold, reviewed):
    """A method on one panel. Fallback poses never contribute to a pass or to a successful correction."""
    usable = [x for x in rows if x.get("record") and not x["record"].get("fallback")]
    records = [x["record"] for x in usable]
    durations = [r["duration_s"] for r in records]
    minutes = sum(durations) / 60.
    events = [e for r in records for e in r["events"]]
    peaks = [p for r in records for p in r["peaks"]]
    supports = [s for r in records for s in r["supports"] if s["confidence"] >= .7]
    quiet = sum(x["samples"]["quiet_count"] for x in usable)
    power = sum(x["samples"]["quiet_count"] * (x["record"]["metrics"]["quiet_rms_rad_s"] or 0.) ** 2
                for x in usable)
    times = [(x["seconds"], x["id"]) for x in usable]
    counts = Counter(e["kind"] for e in events)
    candidates = [e for e in events if e["kind"] == "branch"]
    confirmed = [e for e in candidates if e["review"] == "confirmed"]
    pending = [e for e in candidates if e["review"] not in ("confirmed", "false_alarm")]
    normal = [r for r in records if r["clip"] in reviewed]
    dense = [x["dense"] for x in usable if x.get("dense")]

    def metric(key):
        return [r["metrics"][key] for r in records if r["metrics"].get(key) is not None]

    def pooled(key, p):
        values = [x["samples"][key] for x in usable if len(x["samples"][key])]
        return float(np.percentile(np.concatenate(values), p)) if values else None

    def maximum(key):
        return max(metric(key), default=None)

    def worst(kind):
        event = max((e for e in events if e["kind"] == kind), key=lambda e: e["value"], default=None)
        return dict(id=event["clip"], frame=event["peak"], value=event["value"]) if event else None

    result = dict(inputs=len(rows), evaluated=len(records), frames=sum(r["frames"] for r in records),
                  duration_s=sum(durations), passed=sum(r["status"] == "pass" for r in records),
                  dense_checked=len(dense), dense_passed=sum(r["status"] == "pass" for r in dense) if dense else None,
                  dense_ground_mm=max((r["metrics"]["ground_max_mm"] for r in dense
                                       if r["metrics"]["ground_max_mm"] is not None), default=None),
                  dense_self_mm=max((r["metrics"]["self_max_mm"] for r in dense), default=None),
                  dense_alarms=sum(len(r["events"]) for r in dense) if dense else None,
                  status=Counter(x["record"]["status"] if x.get("record") else "error" for x in rows),
                  fallback=sum(bool(x.get("record", {}).get("fallback")) for x in rows),
                  missing=sum("record" not in x for x in rows), alarms=len(events), kinds=counts,
                  alarms_per_min=rate(len(events), minutes), severe=sum(e["severity"] == "severe" for e in events),
                  branch_candidates=len(candidates), branch_pending=len(pending),
                  branch_confirmed=len(confirmed) if not pending and candidates else None,
                  confirmed_per_min=rate(len(confirmed), minutes) if not pending and candidates else None,
                  branch_worst=worst("branch"), fast_reviewed=len(normal),
                  fast_flagged=sum(any(e["kind"] == "branch" for e in r["events"]) for r in normal),
                  fast_false_rate=rate(sum(any(e["kind"] == "branch" for e in r["events"]) for r in normal),
                                       len(normal)),
                  end_p50_mm=pooled("end_mm", 50), end_p95_mm=pooled("end_mm", 95), support_points=len(supports),
                  float_p95_mm=pooled("float_mm", 95),
                  added_cm=rate(sum(s["added_cm"] for s in supports), len(supports)),
                  raw_cm=rate(sum(s["raw_cm"] for s in supports), len(supports)), added_max_cm=maximum("added_max_cm"),
                  peak_count=len(peaks), median_ratio=percentile([p["ratio"] for p in peaks]),
                  peak_retained=rate(sum(p["ratio"] >= threshold for p in peaks), len(peaks)),
                  phase_ms=percentile([abs(p["delay_ms"]) for p in peaks if p["kind"].endswith("speed")]),
                  quiet_rms_rad_s=np.sqrt(power / quiet) if quiet else None, quiet_samples=quiet,
                  order_windows=sum(metric("order_windows")), order_errors=counts["order"],
                  touch_windows=sum(metric("touch_windows")), touch_losses=counts["touch"],
                  interpolated_checks=sum(metric("interpolated_checks")), seconds=sum(t for t, _ in times),
                  seconds_per_min=rate(sum(t for t, _ in times), minutes),
                  slowest=max(times)[1] if times else None, slowest_s=max(times)[0] if times else None,
                  additional_s=sum(r.get("extra_s", 0.) for r in rows),
                  switches=sum(r.get("switches", 0) for r in usable))
    for kind in ("ground", "self"):
        result[kind + "_max_mm"] = maximum(kind + "_max_mm")
        result[kind + "_frame_max_mm"] = maximum(kind + "_frame_max_mm")
        seconds = metric(kind + "_seconds")
        result[kind + "_seconds"] = sum(seconds) if seconds else None
        result[kind + "_worst"] = worst(kind)
        result[kind + "_between"] = sum(e["kind"] == kind and e["evidence"]["between"] for e in events)
    return result


def repairs(rows):
    data = [x["repair"] for x in rows if x.get("repair")]
    events = [e for r in data for e in r["events"]]
    attempts = [a for r in data for a in r["attempts"]]
    trials = [x for a in attempts for x in a["candidates"]]
    kinds = {}
    for kind in sorted({e["kind"] for e in events}):
        group = [e for e in events if e["kind"] == kind]
        direct = [e for e in group if e["attempted"]]
        kinds[kind] = dict(original=len(group), attempted=len(direct),
                           cleared=sum(e["state"] == "cleared" for e in direct),
                           collateral=sum(e["state"] == "cleared" and not e["attempted"] for e in group),
                           remaining=sum(e["state"] != "cleared" for e in group))
    seconds = sum(x["seconds"] for x in data)
    cleared = sum(k["cleared"] for k in kinds.values())
    return dict(kinds=kinds, input_clips=len(data), passed=sum(x["status"] == "pass" for x in data),
                untouched=sum(not x["attempts"] for x in data),
                rolled_back=sum(bool(x["attempts"]) and not any(a["accepted"] for a in x["attempts"]) for x in data),
                original=len(events), attempted=sum(e["attempted"] for e in events), cleared=cleared,
                remaining=sum(r["remaining"] for r in data), rounds=len(attempts), exports=len(trials),
                rejected_rounds=sum(r["rejected"] for r in data),
                rejected_exports=sum(not t["accepted"] for t in trials),
                blocked_migrations=sum(any(s.startswith("new_or_moved:") for s in t["reasons"]) for t in trials),
                new_severe=sum(len(r["new_severe"]) for r in data),
                regressions=sum(bool(r["regressions"]) for r in data),
                stopped=Counter(x["stop"] for x in data), seconds=seconds, seconds_per_cleared=rate(seconds, cleared))
