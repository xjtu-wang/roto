"""Hash-checked, robot-only exports. Keep unresolved cases apart and never publish a half-finished run."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from roto.quality.files import dump, load
from roto.quality.source import file_hash
from roto.scale import package, pipeline, tables

GROUPS = ("screened", "pending")


def write_bytes(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != blob:
            raise FileExistsError(f"output changed at {path}")
        return
    tmp = path.with_suffix(".tmp"+str(os.getpid()))
    tmp.write_bytes(blob)
    tmp.replace(path)


def write_table(path, rows):
    tmp = path.with_suffix(".partial"+str(os.getpid()))
    tables.csv_file(tmp, rows)
    try:
        write_bytes(path, tmp.read_bytes())
    finally:
        tmp.unlink()


def publish(out, profile, item):
    r = item.row
    clip = r["clip"]
    scale, method = r["method"].split("/")
    if scale != "r3" or r["scale"] != scale or bool(r["alerts"]) == bool(r["released"]):
        raise ValueError("invalid release entry")
    group = GROUPS[int(not r["released"])]
    source = out/clip/scale/(method+".npz")
    path = out/"robot"/profile/group/(clip+".npz")
    if (out/"robot"/profile/GROUPS[int(bool(r["released"]))]/path.name).exists():
        raise FileExistsError("clip already exists in the other group")
    meta = dict(clip=clip, scale=scale, method=method, retry=bool(r["retry"]), changed=bool(r["changed"]))
    payload = package._robot(dict(**meta, sha256=r["exported"]), source.read_bytes())
    write_bytes(path, payload)
    # Read the actual product, including its new metadata and array precision.
    with np.load(source, allow_pickle=False) as src, np.load(path, allow_pickle=False) as dst:
        if json.loads(str(dst["info"])) != meta or set(dst.files) != {*package.ARRAYS, "info"}:
            raise ValueError("unexpected export metadata")
        for k in package.ARRAYS:
            a, b = src[k], dst[k]
            if a.dtype != b.dtype or not np.array_equal(a, b):
                raise ValueError(f"repack changed {k}")
    return dict(**meta, file=path.relative_to(out).as_posix(), profile=profile, group=group,
                export_sha256=r["exported"], sha256=hashlib.sha256(payload).hexdigest(),
                frames=r["frames"], wrist95=r["wrist95"], ankle95=r["ankle95"], issues=r["alerts"])


def receipt(out, entry):
    clip = entry["clip"]
    files = [p for folder in (out/clip, out/"results"/clip) for p in folder.rglob("*") if p.is_file()]
    files += [out/r["file"] for r in entry["published"]]
    hashes = {f.relative_to(out).as_posix(): file_hash(f) for f in sorted(files)}
    dump(out/"complete"/(clip+".json"), dict(**entry, files=hashes))


def validate(out, clip, signature):
    path = out/"complete"/(clip+".json")
    entry = load(path)
    if entry["clip"] != clip or entry["settings_sha256"] != signature:
        raise ValueError("different settings or clip")
    # Cover input, rejected candidates, intermediate states, evidence and exported files on cache hits.
    files = entry.pop("files")
    if not files:
        raise ValueError("empty completion record")
    for name, digest in files.items():
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or file_hash(out/p) != digest:
            raise ValueError(f"changed file {p}")
    for r in entry["published"]:
        if r["file"] not in files or r["sha256"] != files[r["file"]]:
            raise ValueError("published file is not bound to the completion record")
    return entry


def summarize(rows):
    result = {}
    for name in dict.fromkeys(r["code"] for r in rows):
        group = [r for r in rows if r["code"] == name]
        result[name] = dict(total=len(group), screened=sum(r["screened"] for r in group),
                            released=sum(r["released"] for r in group), changed=sum(r["changed"] for r in group),
                            triggered=sum(r["retry"] for r in group),
                            own10=sum(max(r["wrist95"], r["ankle95"]) <= 10. for r in group),
                            released10=sum(bool(r["released"]) and max(r["wrist95"], r["ankle95"]) <= 10.
                                           for r in group))
    return result


def finish(out, settings_hash, ids):
    clips = [validate(out, i, settings_hash) for i in ids]
    published = [item for c in clips for item in c["published"]]
    rows = []
    for batch in clips:
        root = out/"results"/batch["clip"]
        if batch["codes"] != clips[0]["codes"]:
            raise ValueError("unpaired cohort")
        for k in batch["codes"]:
            r = load(root/(k+".json"))["row"]
            if (r["clip"] != batch["clip"] or r["code"] != k
                    or r["evidence_hash"] != file_hash(root/(r["trace_key"]+".npz"))):
                raise ValueError("unpaired evidence")
            rows.append(r)
    summary = summarize(rows)
    write_table(out/"recordings.csv", rows)
    write_table(out/"robot"/"index.csv", published)
    pipeline.write_once(out/"robot"/"index.json", published)
    pipeline.write_once(out/"summary.json", summary)
    fixed = ["settings.json", "recordings.csv", "robot/index.json", "robot/index.csv", "summary.json"]
    fixed.extend("complete/"+i+".json" for i in ids)
    pipeline.write_once(out/"complete.json", {p: file_hash(out/p) for p in fixed})
    return summary
