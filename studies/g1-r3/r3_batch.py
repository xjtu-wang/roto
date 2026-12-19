"""Shared ingestion and unchanged primary profiles for the R3 study and the single-motion command."""
import argparse
import sys
from pathlib import Path

import numpy as np
from r3_metrics import Context
from r3_solver import PROFILES, WRIST, digest, identify, mapping, replay, solve

from roto.quality.files import load
from roto.quality.source import file_hash
from roto.retarget.clip import versions
from roto.scale import pipeline, reference, study


def prepare(args, records):
    args.version = versions(study.robot())
    if args.version["git_dirty"] is not False or not args.version["git_commit"]:
        raise RuntimeError("use a clean, versioned ROTO checkout")
    args.control_protocol = dict(version=args.version, fps=pipeline.FPS, max_iter=30)
    args.input_protocol = dict(**args.control_protocol, **pipeline.verify_sources(args, records))
    if args.dataset:
        pipeline.write_once(args.manifest, records)


def ingest(record, args):
    opts = argparse.Namespace(**vars(args), fps=pipeline.FPS, iterations=30, protocol=args.input_protocol)
    study.task(record, "common", "input", opts)
    ctx = Context.read(args.out/record["id"])
    spec = ctx.spec
    if (spec["input_record"] != record or spec["frames"] != len(ctx.motion.time)
            or spec["human_sha256"] != file_hash(ctx.root/"human.npz")
            or record["dataset"] == "boneseed" and spec["rig_sha256"] != args.input_protocol["rig"]
            or record["dataset"] == "amass" and spec["model_sha256"] not in args.input_protocol["models"].values()):
        raise ValueError("incorrect input, clock or human model")
    return ctx


def team_control(record, args, profile):
    # Reuse the existing fixed-profile implementation. No candidate or retry is shared between scales.
    sys.path.insert(0, str(WRIST.parent))
    try:
        import gesture
    finally:
        sys.path.pop(0)
    for module in ("experiment", "gesture"):
        if Path(sys.modules[module].__file__).resolve() != WRIST.with_name(module+".py"):
            raise ImportError("another wrist study was imported")
    files = {f: file_hash(WRIST.with_name(f)) for f in ("wrist.py", "experiment.py", "gesture.py")}
    options = argparse.Namespace(version=args.version, code=files, profile=profile.lower(), out=args.out)
    name = gesture.refine(record, options, "team")
    if name != PROFILES[profile][0]:
        raise ValueError("inconsistent control")
    return name


def primary(ctx, args):
    record = ctx.spec["input_record"]
    reference.run(record, args, "r3")
    pairs = {}
    if args.controls:
        reference.run(record, args, "team")
        pairs.update(T=("team", "hierarchy"), H=("r3", "hierarchy"))
    plan = mapping(ctx)
    initial = {}
    for profile in args.profiles:
        name, meta = solve(ctx, args, profile, "main", plan=plan)
        pairs[profile] = ("r3", name)
        key = digest(identify(ctx, profile))
        if key != meta["projected"] or key != initial.setdefault("r3", key):
            raise ValueError("profiles changed primary start")
        if args.benchmark:
            control = team_control(record, args, profile)
            pairs["T"+profile] = ("team", control)
            path = ctx.root/"team"/(control+".json")
            receipt = load(path)
            for k in ("config", "max_iter", "wrist_rate", "track", "reference_sigma_s", "targets_sha256"):
                if receipt[k] != meta[k]:
                    raise ValueError("unpaired team control: "+k)
            with np.load(path.with_name(control+"-stages.npz"), allow_pickle=False) as z:
                key = digest(z["initial"])
            if key != initial.setdefault("team", key):
                raise ValueError("team controls changed primary start")
    replay(record, args, list(pairs.values()))
    return pairs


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
    prepare(args, records)
    pipeline.write_once(args.out/"rehearsal.json", dict(input=args.input_protocol, ids=[r["id"] for r in records],
                                                        manifest=file_hash(args.manifest),
                                                        source=file_hash(Path(__file__))))
    study.execute(rehearsal, [(r, args) for r in records], args.workers)


if __name__ == "__main__":
    main()
