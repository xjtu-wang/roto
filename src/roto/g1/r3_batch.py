"""Ingest a recording, construct the R3 reference and verify each projected initial trajectory."""
import argparse

import numpy as np

from roto.g1.r3_metrics import Context
from roto.g1.r3_solver import digest, identify, mapping, replay, solve
from roto.quality.files import load
from roto.quality.source import file_hash
from roto.retarget.clip import versions
from roto.scale import pipeline, reference, study


def prepare(args, records, *, require_commit=False):
    args.version = versions(study.robot())
    if require_commit and (args.version["git_dirty"] is not False or not args.version["git_commit"]):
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
            control = args.team_control(record, args, profile)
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
