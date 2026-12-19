"""Pair export-stage branch review windows without changing acceptance decisions.

python -m roto.scale.episodes RUN DEST --baseline team/hierarchy --methods team/selected --label checked
With no --baseline, the first method is the baseline. Native and resampled world channels remain
separate. Counts are review windows, which can overlap across channels, not confirmed physical flips.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..quality.files import clean, dump, load
from ..quality.source import file_hash
from ..quality.verify import CHAINS
from .doccheck import inputs
from .guard import LIMBS
from .local import REVIEW
from .tables import csv_file
from .targets import SCALES

RADIUS_S = .075
KINDS = ("world", "subphase", *REVIEW, "long_arc", "elbow", "knee")
STATUS = ("retained", "added", "disappeared")
FIELDS = ("start", "stop", "peak", "joint", "magnitude", "peak_time_s", "peak_source_frame")


def collect(review, audit):
    """Use the final exported suspects and strict swivel windows. Ignore solver stages and unscreened peaks."""
    events = []

    def add(kind, e, magnitude):
        joint = e.get("name", e.get("joint", e.get("evidence", {}).get("joint")))
        events.append(dict(kind=kind, part=e["part"], start=e["start"], stop=e["stop"], peak=e["peak"],
                           joint=joint, magnitude=e[magnitude]))

    for e in review["events"]:
        if e["kind"] == "branch":
            add("world", e, "value")
    for e in review["branch_review"]:
        add("subphase", e, "travel_rad")
    exported = audit["stages"]["export"]
    short = [e for e in exported["events"] if e["reason"] in REVIEW]
    if len(short) != exported["candidates"]:
        raise ValueError("inconsistent number of local suspects")
    for e in short:
        add(e["reason"], e, "excursion")
    for e in exported["long"]:
        add("long_arc", e, "excursion")
    for e in audit["swivel"]["strict"]["windows"]:
        add("elbow" if e["part"].endswith("_arm") else "knee", e, "peak_deg")
    return events


def _group(events, t, source):
    groups = defaultdict(list)
    for item in events:
        event = item.copy()
        part, kind = event["part"], event["kind"]
        if (kind not in KINDS or part not in CHAINS or (kind == "elbow" and not part.endswith("_arm"))
                or (kind == "knee" and not part.endswith("_leg"))):
            raise ValueError("unknown branch channel or chain")
        for key in ("start", "peak", "stop"):
            x = event[key]
            if not np.isfinite(x) or int(x) != x:
                raise ValueError("expected an integral frame index")
            event[key] = int(x)
        k = event["peak"]
        if not 0 <= event["start"] <= k <= event["stop"] < len(t):
            raise ValueError("invalid inclusive event bounds")
        value = event.get("magnitude")
        if value is not None and (not np.isfinite(value) or value < 0.):
            raise ValueError("invalid branch magnitude")
        event.update(peak_time_s=t[k], peak_source_frame=source[k] if source is not None else None)
        groups[part, kind].append(event)
    for group in groups.values():
        group.sort(key=lambda e: (e["peak"], e["start"], e["stop"], str(e.get("joint", ""))))
    return groups


def _links(before, after):
    """Maximum cardinality, then minimum total absolute peak time difference. Bounds are inclusive."""
    cost = np.full((len(before), len(after)), np.inf)
    for i, a in enumerate(before):
        for j, b in enumerate(after):
            dt = abs(a["peak_time_s"]-b["peak_time_s"])
            if max(a["start"], b["start"]) <= min(a["stop"], b["stop"]) and dt <= RADIUS_S+1.e-12:
                cost[i, j] = dt
    # Even the most expensive full set of valid pairs is cheaper than one extra invalid edge.
    penalty = (min(cost.shape)+1)*RADIUS_S
    match = linear_sum_assignment(np.where(np.isfinite(cost), cost, penalty))
    links = {i: j for i, j in zip(*match) if np.isfinite(cost[i, j])}
    for i, old in enumerate(before):
        yield old, after[links[i]] if i in links else None
    used = set(links.values())
    for j, new in enumerate(after):
        if j not in used:
            yield None, new


def pair(before, after, time, *, source_frame=None, strict=None):
    """Pair same-chain, same-kind windows on their original clock. Excursion size never changes a match."""
    t = np.asarray(time, dtype=float)
    if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0.):
        raise ValueError("expected a finite increasing clock")
    if source_frame is not None:
        source_frame = np.asarray(source_frame, dtype=float)
        if source_frame.shape != t.shape or not np.isfinite(source_frame).all():
            raise ValueError("invalid original source clock")
    if strict is not None:
        strict = np.asarray(strict)
        if strict.shape != (2, len(t), len(LIMBS)) or strict.dtype != bool:
            raise ValueError("expected two aligned strict visibility masks")
    a, b = (_group(events, t, source_frame) for events in (before, after))
    rows = []
    for part, kind in sorted(a.keys() | b.keys()):
        swivel = kind in ("elbow", "knee")
        for old, new in _links(a.get((part, kind), []), b.get((part, kind), [])):
            status = "added" if not old else "disappeared" if not new else "retained"
            windows = [e for e in (old, new) if e]
            lo, hi = min(e["start"] for e in windows), max(e["stop"] for e in windows)
            row = dict(status=status, part=part, kind=kind, unit="deg" if swivel else "rad",
                       start=lo, stop=hi, peak_delta_ms=None, magnitude_delta=None, overlap_frames=None,
                       common_strict_fraction=None, baseline_strict_fraction=None, candidate_strict_fraction=None)
            for tag, event in (("baseline", old), ("candidate", new)):
                row.update({tag+"_"+k: event.get(k) if event else None for k in FIELDS})
            if old and new:
                row.update(peak_delta_ms=1000.*(new["peak_time_s"]-old["peak_time_s"]),
                           overlap_frames=min(old["stop"], new["stop"])-max(old["start"], new["start"])+1)
                if old.get("magnitude") is not None and new.get("magnitude") is not None:
                    row["magnitude_delta"] = new["magnitude"]-old["magnitude"]
            if swivel and strict is not None:
                x, y = strict[:, lo:hi+1, LIMBS.index(part)]
                row.update(common_strict_fraction=(x & y).mean(), baseline_strict_fraction=x.mean(),
                           candidate_strict_fraction=y.mean())
            rows.append(row)
    return clean(sorted(rows, key=lambda r: (r["start"], r["stop"], r["part"], r["kind"])))


def _load(root, method, spec, motion, review, label):
    scale, tag = method.split("/")
    folder, name, file = root/scale, tag+".json", tag+".npz"
    report, audit = load(folder/review/name), load(folder/label/name)
    meta = load(folder/name)
    if (audit["record"] != spec["input_record"] or meta["input_record"] != audit["record"]
            or report["clip"] != root.name or report["frames"] != len(motion.time)
            or any(d["scale"] != scale or d["method"] != tag or d["source_hash"] != spec["human_sha256"]
                   for d in (report, meta)) or report["export_sha256"] != meta["output_sha256"]
            or audit["source"] != report["export_sha256"] or audit["source"] != file_hash(folder/file)
            or audit["review_hash"] != file_hash(folder/review/name)
            or audit["trace_hash"] != file_hash(folder/label/file)
            or report["trace_sha256"] != file_hash(folder/review/file)):
        raise ValueError(f"unpaired or damaged evidence for {root.name} {method}")
    with np.load(folder/review/file, allow_pickle=False) as z:
        if not np.array_equal(z["time"], motion.time) or not np.array_equal(z["source_frame"], motion.source_frame):
            raise ValueError("different review clock")
    with np.load(folder/label/file, allow_pickle=False) as z:
        mask = z["swivel_strict"]
    record = dict(export_sha256=audit["source"], review_sha256=audit["review_hash"],
                  audit_sha256=file_hash(folder/label/name), policy=report["policy"], model=report["model_sha256"])
    return collect(report, audit), mask, record


def _counts(rows):
    counts = Counter(r["status"] for r in rows)
    return dict(baseline_n=counts["retained"]+counts["disappeared"], candidate_n=counts["retained"]+counts["added"],
                **{k: counts[k] for k in STATUS})


def _valid(name):
    return name not in ("", ".", "..") and Path(name).name == name


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--baseline")
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--ids", nargs="+")
    p.add_argument("--label", default="audit")
    p.add_argument("--review", default="review")
    args = p.parse_args(argv)
    methods = [args.baseline, *args.methods] if args.baseline else args.methods
    ids = args.ids or sorted(f.parent.name for f in args.run.glob("*/input.json"))
    if args.dest.exists():
        p.error("use a fresh output directory")
    if (len(methods) < 2 or len(set(methods)) != len(methods) or not ids or len(set(ids)) != len(ids)
            or not all(map(_valid, [args.label, args.review, *ids]))):
        p.error("expected distinct methods, recordings and valid review directories")
    for method in methods:
        scale, _, tag = method.partition("/")
        if scale not in SCALES or not _valid(tag):
            p.error("expected scale/method")
    events, recordings, evidence = [], [], {}
    for clip in ids:
        root = args.run/clip
        spec, motion, _ = inputs(root)
        before, mask, key = _load(root, methods[0], spec, motion, args.review, args.label)
        evidence[clip] = {methods[0]: key}
        for method in methods[1:]:
            trial, strict, record = _load(root, method, spec, motion, args.review, args.label)
            if any(key[k] != record[k] for k in ("policy", "model")):
                raise ValueError("different review policies or robot models")
            evidence[clip][method] = record
            pairs = pair(before, trial, motion.time, source_frame=motion.source_frame, strict=(mask, strict))
            identity = dict(clip=clip, dataset=spec["input_record"]["dataset"], baseline=methods[0], method=method)
            recordings.append(dict(**identity, **_counts(pairs)))
            events.extend(dict(**identity, **r) for r in pairs)
    totals = {}
    for method in methods[1:]:
        group = [e for e in events if e["method"] == method]
        totals[method] = dict(**_counts(group), by_kind={k: _counts([e for e in group if e["kind"] == k])
                                                        for k in KINDS})
    args.dest.mkdir(parents=True, exist_ok=False)
    csv_file(args.dest/"recordings.csv", recordings)
    for name in ("events", *STATUS):
        entries = events if name == "events" else [e for e in events if e["status"] == name]
        path = args.dest/(name+".csv")
        if entries:
            csv_file(path, entries)
        else:
            path.write_text("clip,dataset,baseline,method,status,part,kind,start,stop\n", encoding="utf-8-sig")
    dump(args.dest/"summary.json", dict(baseline=methods[0], samples=len(ids), stage="export", peak_radius_s=RADIUS_S,
                                        review=args.review, label=args.label, evidence=evidence, totals=totals,
                                        event_unit="individual detector windows, channels can overlap",
                                        visibility="strict fraction over window union for elbow and knee",
                                        recordings=recordings, events=events))
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
