"""Independently rescore saved trajectories after regular, audit and dense replay."""
import argparse
import json
from pathlib import Path

import numpy as np
from r3_metrics import Context, checked, flat

from roto.quality.files import dump, load
from roto.quality.source import file_hash
from roto.retarget.clip import write_npz
from roto.scale import study, tables

DEV = {"T": "team/hierarchy", "H": "r3/hierarchy", "B": "r3/glide-lm", "Q": "r3/glide-no-soft-lm",
       "B18": "r3/wrist-track", "Q18": "r3/quadratic-track", "B40": "r3/wrist-track40", "Q40": "r3/quadratic-track40"}


def save(directory, code, reading):
    directory.mkdir(exist_ok=True, parents=True)
    file = directory/(code+".npz")
    trace = reading.traces
    write_npz(file, **trace)
    row = dict(flat(reading.row), code=code, evidence_hash=file_hash(file))
    dump(directory/(code+".json"), dict(row=row, **reading.details))
    return row


def run(record, args):
    clip = record["id"]
    ctx = Context.read(args.run/clip)
    if ctx.spec["input_record"] != record:
        raise ValueError("wrong input")
    check = None
    for code, method in args.methods.items():
        scale, name = method.split("/")
        if code in DEV and code not in ("T", "H") and DEV[code] == method:
            with np.load(ctx.root/scale/(name+"-stages.npz"), allow_pickle=False) as z:
                if check is None:
                    check = z["initial"]
                np.testing.assert_array_equal(check, z["initial"])
        save(args.dest/clip, code, checked(ctx, scale, name, args.audit))
    return dict(clip=clip, count=len(args.methods))


def index(records, dest, methods):
    rows, files = [], {}
    for r in records:
        for code in methods:
            path = dest/r["id"]/(code+".json")
            row = load(path)["row"]
            files[str(path.relative_to(dest))] = file_hash(path)
            if (row["clip"] != r["id"] or row["code"] != code
                    or row["evidence_hash"] != file_hash(path.with_suffix(".npz"))):
                raise ValueError("mismatched measurements")
            rows.append(row)
    tables.csv_file(dest/"recordings.csv", rows)
    dump(dest/"evidence.json", files)
    for key in methods:
        group = [row for row in rows if row["code"] == key]
        print(json.dumps(dict(method=key, total=len(group), screened=sum(x["screened"] for x in group),
                              own10=sum(x["wrist95"] <= 10. and x["ankle95"] <= 10. for x in group),
                              return15=sum((x["returnRad"] or 0.) > 1.5 for x in group),
                              hand15=sum(x["handExtra"] > 1.5 for x in group))))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--methods", nargs="+", help="CODE=scale/method, defaults to the eight development controls")
    ap.add_argument("--audit", default="audit")
    args = ap.parse_args()
    args.methods = dict(x.split("=", 1) for x in args.methods) if args.methods else DEV
    if (not args.audit.isidentifier() or args.workers < 1 or any(not k.isidentifier() for k in args.methods)
            or any(len(v.split("/")) != 2 or any(not p.replace("-", "").isalnum() for p in v.split("/"))
                   for v in args.methods.values())):
        ap.error("invalid methods, directory or worker count")
    records = load(args.manifest or args.run/"manifest.json")
    if (not records or len(records) != len({r["id"] for r in records})
            or any(r["id"] in ("", ".", "..") or Path(r["id"]).name != r["id"] for r in records)):
        ap.error("expected unique recordings")
    args.dest.mkdir(parents=True, exist_ok=False)
    if args.workers == 1:
        for record in records:
            run(record, args)
    else:
        study.execute(run, [(r, args) for r in records], args.workers)
    index(records, args.dest, args.methods)


if __name__ == "__main__":
    main()
