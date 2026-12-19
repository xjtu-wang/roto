"""Matched pre/post SQP and repair tables with a manifest denominator, event provenance and failure lists."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from .accept import guard, matches
from .files import clean, dump, load
from .library import checked, lock_policy
from .metrics import repairs, samples, summarize
from .selection import PASSES
from .source import file_hash

METHODS = ("v0", "v1a", "v1b")
ARMS = ("continue", "targeted")


def table(file, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(clean(v), ensure_ascii=False) if isinstance(v, (list, tuple, dict)) else v
                             for k, v in row.items()})


def native_source(picks, label, frame):
    if label == "v0":
        source = "native"
    else:
        source = str(picks["labels"][picks[label + "_pick"][frame]])
    if source == "native":
        source += "/" + PASSES[picks["native_pick"][frame]]
    return source


def distance(a, b, key):
    x, y = a["metrics"].get(key), b["metrics"].get(key)
    return y - x if x is not None and y is not None else None


def pair(base, row):
    """Keep both directions. A smaller count can conceal a migrated or a new severe event."""
    before, after = base["record"], row["record"]
    a, b = before["events"], after["events"]
    cleared = [x["id"] for x in a if not any(matches(x, e) for e in b)]
    new = [x for x in b if not any(matches(x, e) for e in a)]
    diff = {key: distance(before, after, key) for key in
            ("end_p95_mm", "added_cm", "float_p95_mm", "ground_max_mm", "self_max_mm", "phase_ms", "retention")}
    return dict(id=row["id"], reference=base["method"], method=row["method"], before=before["status"],
                after=after["status"], alarms_before=len(a), alarms_after=len(b), alarm_delta=len(b) - len(a),
                cleared=cleared, new_or_moved=[e["id"] for e in new],
                new_severe=sum(e["severity"] == "severe" for e in new), guards=guard(before, after),
                **{"delta_" + k: v for k, v in diff.items()})


def read_method(args, entry, solved, method, initial, freeze, approval, cfg):
    name = entry["id"]
    arm = method in ARMS
    stage = method.endswith("_initial")
    label = initial if arm else method.removesuffix("_initial")
    method_info = solved["methods"][label]
    folder, audit = args.runs / name, args.audit / name
    extra, log = 0., None
    if arm and not method_info["fallback"] and load(audit / (label + ".json"))["events"]:
        dest = args.repairs / name / method
        log = load(dest / "attempts.json")
        if log["budget_s"] != freeze["budget_s"] or log["mode"] != method:
            raise ValueError("repair cap or arm changed")
        extra = log["seconds"]
        trajectory = checked(dest / "best.npz", log["final_hash"])
        if approval["arms"][method] != log["final_hash"]:
            raise ValueError("repair selection changed after admission check")
        prefix = args.release / "checks" / name / method
    else:
        stem = label if arm else method
        prefix = audit / stem
        trajectory = checked(folder / (stem + ".npz"), solved["files"][stem + ".npz"])
    record = load(prefix.with_suffix(".json"))
    if (record["clip"] != name or record["policy"] != cfg.fingerprint
            or record["input_sha256"] != solved["input_sha256"]
            or record["export_sha256"] != file_hash(trajectory)):
        raise ValueError("unmatched exported file, policy or source")
    features = samples(checked(prefix.with_suffix(".npz"), record["trace_sha256"]), record)
    if method == "targeted" and approval.get("admitted"):
        checked(args.release / "library" / (name + ".npz"), record["export_sha256"])
    seconds = method_info["solve_s"] - (method_info["refine_s"] if stage else 0.) + extra
    dense = None
    if args.dense and not stage and not method_info["fallback"]:
        if method == "targeted":
            dense = load(args.release / "checks" / name / "dense.json")
        elif method == "continue" and record["export_sha256"] != solved["files"][label + ".npz"]:
            dense = load(args.release / "checks" / name / "dense-continue.json")
        else:
            # Continuation may use the baseline's dense result only if the bytes are identical.
            dense = load(args.dense / name / (label + ".json"))
        count = freeze["promotion_substeps"]
        expected = replace(cfg, min_substeps=count, max_substeps=count).fingerprint
        if dense["export_sha256"] != record["export_sha256"] or dense["policy"] != expected:
            raise ValueError("dense check requires a fresh replay of this exact trajectory")
    return dict(id=name, method=method, dataset=entry["dataset"], group=entry["group"], seconds=seconds,
                extra_s=extra, switches=method_info["switches"], record=record, samples=features, repair=log,
                dense=dense)


def attempt_rows(log, method):
    for attempt in log["attempts"]:
        for trial in attempt["candidates"] or [attempt]:
            yield dict(id=log["clip"], method=method, round=attempt["index"], family=attempt["family"],
                       first=attempt["first"], last=attempt["last"], targets=attempt["targets"],
                       modules=attempt["modules"], proposal=trial.get("file"), fraction=trial.get("fraction"),
                       accepted=trial["accepted"], reasons=trial.get("reasons"), cleared=trial.get("cleared", []),
                       marginal=trial.get("marginal", []), improved=trial.get("improved", []),
                       round_seconds=attempt["seconds"], stop=log["stop"], retained=log["retained"])


def describe(row, entry, solved, picks, reviews, original_states, approval, initial):
    record, method = row["record"], row["method"]
    label = initial if method in ARMS else method.removesuffix("_initial")
    log = row["repair"]
    dense = row["dense"]
    info = solved["methods"][label]
    base = dict(id=row["id"], dataset=row["dataset"], group=row["group"], method=method)
    rec = dict(**base, status=record["status"], fallback=info["fallback"], action=entry["action"],
               frames=record["frames"], duration_s=record["duration_s"], alarms=len(record["events"]),
               kinds=Counter(e["kind"] for e in record["events"]), seconds=row["seconds"], extra_s=row["extra_s"],
               solve_stop=info["reason"], iterations=info["iterations"], switches=info["switches"],
               pick_cost=info["pick_cost"], labels=solved["labels"], export_max_error=info["export_max_error"],
               repair_stop=log["stop"] if log else None, exact=solved.get("baseline_check", {}).get("exact"),
               admitted=approval.get("admitted") if method == "targeted" else None,
               dense_status=dense["status"] if dense else None,
               dense_ground_mm=dense["metrics"]["ground_max_mm"] if dense else None,
               dense_self_mm=dense["metrics"]["self_max_mm"] if dense else None,
               sha256=record["export_sha256"], **record["metrics"])
    events = []
    for event in record["events"]:
        frame = event["peak"]
        annotation = reviews.get("events", {}).get(method + "/" + event["id"], {})
        event["review"] = annotation.get("decision", "pending")
        state = original_states.get(event["id"], {}) if method == initial else {}
        if method in ARMS:
            state = {method: "remaining"}
        events.append(dict(**base, event=event["id"], kind=event["kind"], part=event["part"], start=event["start"],
                           stop=event["stop"], peak=frame, source_frame=event["source_frame"], time_s=event["time_s"],
                           source=native_source(picks, label, frame), severity=event["severity"], value=event["value"],
                           confidence=event["confidence"], evidence=event["evidence"], repair=state or "untried",
                           review=event["review"], comment=annotation.get("note", "")))
    return rec, events


def panel(rows, cfg, reviews):
    groups, arms = {}, {}
    for method, entries in rows.items():
        normal = {k for k, v in reviews.get("fast", {}).items() if method in v["methods"]}
        groups[method] = summarize(entries, cfg.peak_ratio, normal)
        if method in ARMS:
            arms[method] = repairs(entries)
    return dict(methods=groups, repair=arms)


def report(args):
    freeze = load(args.freeze)
    cfg = lock_policy(args.audit, freeze)
    if args.dense:
        lock_policy(args.dense)
    if file_hash(args.manifest) not in freeze["manifests"] or freeze["flags"]:
        raise ValueError("unknown manifest or possible overlap")
    if bool(args.release) != bool(args.repairs):
        raise ValueError("report paired repairs only after running the admission checks")
    index = {}
    if args.release:
        release = load(args.release / "index.json")
        if release["freeze"] != file_hash(args.freeze) or release["split"] != args.split:
            raise ValueError("release, split and freeze disagree")
        index = {r["id"]: r for r in release["clips"]}
    reviews = load(args.reviews) if args.reviews else {}
    initial = freeze["start"]
    methods = list(METHODS)
    if args.stages:
        methods.extend(m + "_initial" for m in METHODS)
    if args.repairs:
        methods.extend(ARMS)
    manifest = [r for r in load(args.manifest) if r["split"] == args.split]
    if not manifest:
        raise ValueError("empty split")
    clips, events, pairs, trials, errors, unresolved = [], [], [], [], [], []
    rows = {m: [] for m in methods}
    for entry in manifest:
        name = entry["id"]
        values = {}
        try:
            src = freeze["records"][name]
            solved = load(args.runs / name / "solve.json")
            if src["human"] != solved["input_sha256"] or entry["sha256"] != src["source"]:
                raise ValueError("input changed after freezing")
            traj = checked(args.runs / name / "trace.npz", solved["files"]["trace.npz"])
            with np.load(traj, allow_pickle=False) as archive:
                picks = {k: archive[k] for k in archive.files if k == "labels" or k.endswith("_pick")}
            for method in methods:
                try:
                    values[method] = read_method(args, entry, solved, method, initial, freeze, index.get(name, {}), cfg)
                except (ValueError, OSError, KeyError) as ex:
                    errors.append(dict(id=name, method=method, error=str(ex)))
            states = defaultdict(dict)
            for m in ARMS:
                if log := values.get(m, {}).get("repair"):
                    trials.extend(attempt_rows(log, m))
                    for e in log["events"]:
                        states[e["id"]][m] = e["state"] if e["attempted"] else "unattempted/" + e["state"]
            for m, row in values.items():
                clip, found = describe(row, entry, solved, picks, reviews, states, index.get(name, {}), initial)
                clips.append(clip)
                events.extend(found)
                if clip["status"] != "pass" or clip["admitted"] is False:
                    unresolved.append(clip)
                ref = "v0_initial" if m.endswith("_initial") else ("v0" if m not in ARMS else initial)
                if ref != m and ref in values:
                    pairs.append(pair(values[ref], row))
                if m == "v1b" and "v1a" in values:
                    pairs.append(pair(values["v1a"], row))
        except (ValueError, OSError, KeyError) as ex:
            errors.append(dict(id=name, method="all", error=str(ex)))
        for m in methods:
            if m not in values:
                fail = dict(id=name, dataset=entry["dataset"], group=entry["group"], method=m, status="error")
                clips.append(fail)
                unresolved.append(fail)
                values[m] = fail
            rows[m].append(values[m])
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("clips", clips), ("events", events), ("pairs", pairs), ("unresolved", unresolved),
                       ("attempts", trials), ("errors", errors)):
        table(args.out / (name + ".csv"), data)
    summary = dict(split=args.split, freeze=file_hash(args.freeze), policy=cfg.fingerprint,
                   inputs=len(manifest), errors=errors, all=panel(rows, cfg, reviews))
    for key in ("group", "dataset"):
        summary[key] = {}
        for value in sorted({entry[key] for entry in manifest}):
            subset = {m: [x for x in entries if x[key] == value] for m, entries in rows.items()}
            summary[key][value] = panel(subset, cfg, reviews)
    dump(args.out / "summary.json", summary)
    print(json.dumps({m: [s["passed"], s["alarms"]] for m, s in summary["all"]["methods"].items()}))
    if errors:
        raise SystemExit(f"{len(errors)} failed records included in denominator, see errors.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "runs", "audit", "freeze"):
        p.add_argument(field, type=Path)
    for field in ("repairs", "release", "reviews", "dense"):
        p.add_argument("--" + field, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=("dev", "blind", "probe"), required=True)
    p.add_argument("--stages", action="store_true")
    report(p.parse_args())


if __name__ == "__main__":
    main()
