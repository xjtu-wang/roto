"""Archived control for the team scale and the development rehearsal."""
import argparse
import sys
from pathlib import Path

from roto.g1.r3_batch import ingest, prepare, primary
from roto.g1.r3_solver import PROFILES, WRIST
from roto.quality.source import file_hash
from roto.scale import pipeline, study

LAB = Path(__file__).resolve().parents[1]/"g1-wrist-path"


def team_control(record, args, profile):
    # Reuse the existing fixed-profile implementation. No candidate or retry is shared between scales.
    sys.path.insert(0, str(LAB))
    try:
        import gesture
    finally:
        sys.path.pop(0)
    for module in ("experiment", "gesture"):
        if Path(sys.modules[module].__file__).resolve() != LAB/(module+".py"):
            raise ImportError("another wrist study was imported")
    files = {f: file_hash(WRIST if f == "wrist.py" else LAB/f) for f in ("wrist.py", "experiment.py", "gesture.py")}
    options = argparse.Namespace(version=args.version, code=files, profile=profile.lower(), out=args.out)
    name = gesture.refine(record, options, "team")
    if name != PROFILES[profile][0]:
        raise ValueError("inconsistent control")
    return name


def rehearsal(record, args):
    ctx = ingest(record, args)
    pairs = primary(ctx, args)
    return dict(clip=record["id"], comparisons=len(pairs))


def main():
    """Build a non-test rehearsal using only historical branch examples."""
    args, records = pipeline.arguments()
    if args.dataset or any(r["group"] != "branch" or r["split"] not in ("dev", "probe") for r in records):
        raise ValueError("rehearsal expects a historical development or probe branch manifest")
    args.controls, args.benchmark, args.profiles = True, False, list(PROFILES)
    prepare(args, records, require_commit=True)
    pipeline.write_once(args.out/"rehearsal.json", dict(input=args.input_protocol, ids=[r["id"] for r in records],
                                                        manifest=file_hash(args.manifest),
                                                        source=file_hash(Path(__file__))))
    study.execute(rehearsal, [(r, args) for r in records], args.workers)


if __name__ == "__main__":
    main()
