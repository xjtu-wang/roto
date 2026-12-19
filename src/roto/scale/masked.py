"""Create counterbalanced A/B batches for the existing synchronized renderer.

python -m roto.scale.masked RUN OUT [--views front side] [--batches 2]
MUJOCO_GL=egl python -m roto.scale.render --batch OUT/batch-01.json --speed normal

Give reviewers only the videos and the blank sheet. All JSON files, including render keys, reveal identities.
"""
import argparse
import hashlib
import os
from collections import defaultdict
from pathlib import Path

from ..quality.files import load
from ..quality.source import file_hash
from .pipeline import write_once
from .tables import csv_file


def ordering(records, seed=197703):
    """Balance the left and right assignment within each data source before filtering or looking at scores."""
    def rank(part, name):
        return hashlib.sha256(f"{seed}:{part}:{name}".encode()).digest()

    groups = defaultdict(list)
    seen = set()
    for row in records:
        tag = row["id"]
        if Path(tag).name != tag or tag in seen or tag in ("", ".", ".."):
            raise ValueError("invalid or repeated recording ID")
        seen.add(tag)
        groups[row["dataset"]].append(tag)
    flip = {tag: bool((i + rank("offset", source)[0]) % 2)
            for source, tags in groups.items()
            for i, tag in enumerate(sorted(tags, key=lambda k: rank("side", k)))}
    return [(tag, flip[tag]) for tag in sorted(seen, key=lambda k: rank("screen", k))]


def receipts(root, clip, methods):
    folder = root/clip
    spec = load(folder/"input.json")
    record = spec["input_record"]
    if record["id"] != clip or spec["human_sha256"] != file_hash(folder/"human.npz"):
        raise ValueError(f"source mismatch on {clip}")
    hashes = {"human": spec["human_sha256"]}
    for method in methods:
        m = load(folder/(method+".json"))
        if (m["scale"]+"/"+m["method"] != method or m["input_record"] != record
                or m["source_hash"] != hashes["human"] or file_hash(folder/(method+".npz")) != m["output_sha256"]):
            raise ValueError(f"export mismatch on {clip} {method}")
        hashes[method] = m["output_sha256"]
    return record, hashes


def plan(run, out, *, methods=("team/hierarchy", "team/selected"), views=("front",), seed=197703,
         batches=1, ids=None):
    """Emit relocatable batch files and a separate answer key. Subsets preserve the original assignments."""
    settings = load(run/"settings.json")
    if not (len(set(methods)) == 2 and len(methods) == 2 and set(methods) <= set(settings["methods"])):
        raise ValueError("expected two different evaluated methods")
    for m in methods:
        if len(m.split("/")) != 2 or not all(s.replace("-", "").isalnum() for s in m.split("/")):
            raise ValueError("invalid method name")
    if not views or len(set(views)) != len(views) or not set(views) <= {"front", "side", "top", "feet"}:
        raise ValueError("invalid views")
    pool = settings["ids"]
    subset = set(ids) if ids is not None else set(pool)
    if (not subset or not subset <= set(pool) or (ids is not None and len(ids) != len(subset))
            or not 1 <= batches <= len(subset)*len(views)):
        raise ValueError("invalid subset or batch count")
    if any(Path(c).name != c or c in ("", ".", "..") for c in pool):
        raise ValueError("invalid recording ID")
    records, hashes = [], {}
    for tag in pool:
        record, digest = receipts(run, tag, methods)
        records.append(record)
        hashes[tag] = digest
    outputs = [[] for _ in range(batches)]
    rows, key = [], {}
    for number, (tag, reverse) in enumerate(ordering(records, seed), 1):
        if tag not in subset:
            continue
        a, b = reversed(methods) if reverse else methods
        key[tag] = dict(number=number, a=a, b=b, hashes=hashes[tag])
        path = Path(os.path.relpath((run/tag).resolve(), out.resolve()))
        for view in views:
            output = f"{tag}/{view}"
            row = dict(human=str(path/"human.npz"), first=str(path/(a+".npz")), second=str(path/(b+".npz")),
                       labels=["A", "B"], view=view, out=output)
            outputs[len(rows) % batches].append(row)
            rows.append(dict(number=number, clip=tag, view=view, file=output+"/normal.mp4",
                             preference="", part="", start_frame="", stop_frame="", observation="", confidence=""))
    config = dict(settings_sha256=file_hash(run/"settings.json"), seed=seed, batches=batches,
                  views=list(views), methods=list(methods), key=key)
    write_once(out/"answers.json", config)
    for i, batch in enumerate(outputs, 1):
        write_once(out/f"batch-{i:02d}.json", batch)
    sheet = out/"ratings.csv"
    if not sheet.exists():
        csv_file(sheet, rows)
    return config


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--methods", nargs=2, default=["team/hierarchy", "team/selected"])
    p.add_argument("--views", nargs="+", default=["front"])
    p.add_argument("--seed", type=int, default=197703)
    p.add_argument("--batches", type=int, default=1)
    p.add_argument("--ids", nargs="+")
    args = p.parse_args(argv)
    result = plan(**vars(args))
    print(f"{len(result['key'])} A/B pairs at {args.out}")


if __name__ == "__main__":
    main()
