"""Export pre-confirmation comparisons without using confirmation rows or observations."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from roto.g1.r3_gate import axis_checks
from roto.g1.r3_solver import trigger

FIELDS = """clip method dataset frames exported wrist95 ankle95 wrist99 ankle99 handRate fastMAE jerk
            upper95 forearm95 wristDeg95 float95 slide95 suspects longArcs elbowWindows returnRad handExtra
            twistSigned screened""".split()
METRICS = "wrist95 ankle95 wrist99 ankle99 handRate fastMAE jerk upper95 forearm95 wristDeg95 float95 slide95".split()


def load(p):
    return json.loads(p.read_text())


def write(target, rows):
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def record(row, code, changed=False):
    alerts = trigger(row)
    inside = int(max(row["wrist95"], row["ankle95"]) <= 10.)
    return dict(code=code, **{k: row[k] for k in FIELDS}, own10=inside, released=int(not alerts),
                changed=int(changed), released10=int(not alerts and inside), alerts=" ".join(alerts))


def development(source, dest):
    entries = [record(load(p)["row"], p.stem) for p in sorted((source / "devAll").glob("*/*.json"))]
    groups = defaultdict(list)
    for row in entries:
        groups[row["code"]].append(row)
    ids = {r["clip"] for r in groups["T"]}
    if len(groups) != 8 or len(ids) != 48 or any(
            len(rows) != 48 or {r["clip"] for r in rows} != ids for rows in groups.values()):
        raise ValueError("unpaired development results")
    for code in ("B40", "Q40"):
        for row in groups[code]:
            path = source / "check48" / f"{row['clip']}-{code}.json"
            if path.is_file() == bool(row["released"]):
                raise ValueError("trigger discrepancy")
            saved = load(path) if path.is_file() else None
            for variant in ("fixed", "more", "with_double"):
                label = code + "_" + variant
                if saved:
                    if saved["trials"][0]["exported"] != row["exported"]:
                        raise ValueError("wrong control")
                    name = saved["choices"][variant]
                    (trial,) = (t for t in saved["trials"] if t["method"] == name)
                    groups[label].append(record(trial, label, trial["exported"] != row["exported"]))
                else:
                    groups[label].append({**row, "code": label})
    counts = []
    for code, rows in groups.items():
        sums = {k: sum(r[k] for r in rows) for k in ("screened", "released", "own10", "released10", "changed")}
        for k in METRICS:
            values = [r[k] for r in rows if r[k] is not None]
            sums[k+"_n"] = len(values)
            sums[k] = median(values) if values else None
        counts.append(dict(code=code, total=len(rows), **sums))
    angles = []
    for p in sorted((source / "shoulder").glob("*/*/*/comparison.json")):
        report = load(p)
        pre, post = report["pre"], report["post"]
        veto = axis_checks(pre, post)
        decision = report["decision"]
        reasons = decision["scores"][1]["reasons"]
        for a, b in zip(pre, post, strict=True):
            angles.append(dict(clip=p.parent.name, profile=p.parents[2].name, trial=p.parents[1].name,
                               changed=decision["changed"] and not veto, reasons=" ".join(reasons+veto),
                               side=a["side"], start=a["start"], stop=a["stop"], before=a["cancellation"],
                               after=b["cancellation"]))
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "dev48.csv", counts)
    write(dest / "dev48-clips.csv", [r for g in groups.values() for r in g])
    write(dest / "shoulder.csv", angles)
    branch = load(source / "branch30" / "summary.json")
    write(dest / "branch30.csv", [dict(code=c, **d) for c, d in branch.items()])
    (dest / "branch30-clips.csv").write_bytes((source / "branch30" / "recordings.csv").read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    development(args.source, args.dest)
