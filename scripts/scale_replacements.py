"""Resolve *human* window overlaps before evaluating the held-out G1 recordings. Preserve the original samples."""
import argparse
import os
from pathlib import Path

from quality_freeze import windows
from quality_sample import digest, extract, members
from scale_freeze import nearest
from scale_sample import check_disjoint

from roto.quality.files import dump, load
from roto.quality.source import file_hash, read
from roto.scale import pipeline, study


def ranked(rows, index, used):
    candidates = []
    for r in rows:
        if r["dataset"] != "boneseed":
            raise ValueError("this fallback pool covers the uniform BONES-SEED prefix")
        available = sorted((p for p, name in index.items() if name == r["action"] and p not in used),
                           key=lambda p: digest(f"{r['seed']}:{p}".encode()))
        for k, path in enumerate(available, 2):
            candidates.append(dict(r, member=path, id=f"{r['id']}-r{k:02d}", replaces=r["id"], rank=k))
    return candidates


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("preflight", type=Path)
    p.add_argument("dataset_root", type=Path)
    p.add_argument("--history", type=Path, nargs="+", required=True)
    p.add_argument("--rig", type=Path, required=True)
    p.add_argument("--smplx", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    prior = load(args.preflight)
    if (file_hash(args.manifest) != prior["manifest_sha256"]
            or [file_hash(h) for h in args.history] != prior["history_sha256"]):
        raise ValueError("source selection changed")
    rows = load(args.manifest)
    flagged = [r for r in rows if r["id"] in prior["flags"]]
    if not flagged or len(flagged) != len(prior["flags"]) or prior["rms_limit_m"] != .012:
        raise ValueError("expected pre-identified human overlap")
    keep = [r for r in rows if r not in flagged]
    archive = [r for f in args.history for r in load(f)]
    pool = ranked(flagged, members(args.dataset_root, "bones"), {r["member"] for r in archive+rows})
    folder = args.out / "candidates"
    extract(args.dataset_root, folder, pool)

    def features(record, parent):
        m = read(record, parent, study.robot(), rig=args.rig, smplx=args.smplx, realtime_fps=pipeline.FPS)
        return windows(m.joints, m.source.fps)

    bank = {r["id"]: features(r, f.parent) for f in [*args.history, args.manifest] for r in load(f)}
    selected, log = {}, []
    for row in pool:
        name = row["replaces"]
        if name in selected:
            continue
        seq = features(row, folder)
        hit = nearest(seq, bank)
        ok = hit["rms_m"] >= prior["rms_limit_m"]
        log.append(dict(id=row["id"], replaces=name, accepted=ok, **hit))
        if ok:
            selected[name] = row
            bank[row["id"]] = seq
    dump(args.out/"selection.json", dict(preflight=file_hash(args.preflight), attempts=log))
    if len(selected) != len(flagged):
        raise ValueError("no isolated replacement for at least one action")

    def relocate(row):
        root = folder if "replaces" in row else args.manifest.parent
        return dict(row, path=os.path.relpath(root / row["path"], args.out))

    result = [relocate(selected.get(r["id"], r)) for r in rows]
    check_disjoint(archive+flagged, result)
    if len(result) != len(keep)+len(flagged):
        raise ValueError("changed sample count")
    dump(args.out/"manifest.json", result)
    dump(args.out/"overlap.json", [relocate(r) for r in flagged])
    print(len(result), [x for x in log if x["accepted"]], file_hash(args.out/"manifest.json"))


if __name__ == "__main__":
    main()
