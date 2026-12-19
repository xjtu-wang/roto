"""Reproducible G1 retargeting, export validation and optional paired controls on one original-time clock."""
import argparse
import json
import os
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .. import _core
from ..quality.evidence import Policy
from ..quality.files import clean, dump, load
from ..quality.source import file_hash
from ..retarget.clip import versions
from . import audit, decision, reference, review, study
from .improve import improve
from .motion import COSTS
from .tables import read_record
from .targets import SCALES

PROFILE = "glide"
PRIMARY = PROFILE+"-lm"
RETRIES = (PROFILE+"-firm", PROFILE+"-r3-arms")
CONTROLS = ("plain", "firm", "hierarchy")
FPS = 120
REGULAR = Policy()
DENSE = Policy(min_substeps=16, max_substeps=16)


def write_once(path, value):
    if not path.exists():
        dump(path, value)
    elif load(path) != clean(value):
        raise FileExistsError(f"changed settings at {path}, use a different output directory")


DATASETS = ("boneseed", "lafan", "amass", "motion")
SPLITS = ("dev", "test", "probe", "blind")


def add_inputs(p, *, check=False):
    """Use the same source arguments for the release command and historical studies."""
    p.add_argument("source", type=Path, help="one BVH, motion NPZ or a recording manifest JSON")
    if check:
        p.set_defaults(out=Path.cwd(), workers=1)
    else:
        p.add_argument("--out", type=Path, required=True, help="new run directory or an identical run to resume")
        p.add_argument("--workers", type=int, default=1, help="parallel recordings (default 1)")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--dataset", choices=DATASETS, help="for a single recording")
    group.add_argument("--config", type=Path, help="versioned TOML or JSON input adapter for a clip or manifest")
    p.add_argument("--start", type=int, default=0, help="first original frame, except native BONES-SEED")
    p.add_argument("--count", type=int, help="number of original frames")
    p.add_argument("--split", choices=SPLITS, help="select a manifest split")
    p.add_argument("--ids", nargs="+", help="restrict a manifest split by recording ID")
    p.add_argument("--rig", type=Path, help="matching SOMA-X rig for BONES-SEED")
    p.add_argument("--smplx", type=Path, help="AMASS SMPL-X model directory")


def parse_inputs(p, argv):
    args = p.parse_args(argv)
    if not args.source.is_file():
        p.error(f"input file not found: {args.source}")
    if args.workers < 1:
        p.error("--workers must be positive")
    if args.config and not args.config.is_file():
        p.error(f"input config not found: {args.config}")
    if args.source.suffix.lower() == ".json":
        if args.dataset or not args.split or args.start or args.count is not None:
            p.error("use --split and optional --ids with a manifest")
        args.manifest = args.source
        rows = study.records(args)
    else:
        if not (args.dataset or args.config) or args.split or args.ids:
            p.error("use --dataset or --config with one input file")
        if args.config:
            args.dataset = "custom"
        if args.start < 0 or (args.count is not None and args.count < 1):
            p.error("invalid frame range")
        if args.dataset == "boneseed" and (args.start or args.count is not None):
            p.error("the native SOMA loader reads whole BVH clips")
        expected = ".npz" if args.dataset in ("amass", "motion") else ".bvh"
        if args.dataset != "custom" and args.source.suffix.lower() != expected:
            p.error(f"{args.dataset} expects {expected}")
        args.split = "dev"
        args.manifest = args.out / "source.json"
        rows = [dict(id="clip", dataset=args.dataset, action=args.source.stem, group="single", split=args.split,
                     path=os.path.relpath(args.source.resolve(), args.out.resolve()), scene="flat",
                     sha256=file_hash(args.source), start=args.start, count=args.count)]
        if args.config:
            rows[0]["config"] = os.path.relpath(args.config.resolve(), args.out.resolve())
    if any(r["dataset"] == "boneseed" for r in rows) and not (args.rig and args.rig.is_file()):
        p.error("provide the rig matching this BONES-SEED release with --rig")
    if any(r["dataset"] == "amass" for r in rows) and not (args.smplx and args.smplx.is_dir()):
        p.error("provide the model directory with --smplx")
    if any(r["scene"] != "flat" for r in rows):
        p.error("the G1 floor checks in this study assume flat ground")
    return args, rows


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_inputs(p)
    p.add_argument("--scales", nargs="+", choices=SCALES, default=["team"])
    p.add_argument("--controls", action="store_true", help="also evaluate plain, firm and hierarchy for each scale")
    p.add_argument("--dense", action="store_true", help="repeat final and hierarchy replay at 16 substeps per interval")
    args, rows = parse_inputs(p, argv)
    if len(set(args.scales)) != len(args.scales):
        p.error("expected distinct scales")
    return args, rows


def verify_sources(args, rows):
    """Check both the raw recordings and the exact model bytes on resume, before a cached pose is used."""
    models, adapters, hashes = {}, {}, {}
    for r in rows:
        path = (args.manifest.parent / r["path"]).resolve()
        if file_hash(path) != r["sha256"]:
            raise ValueError(f"recording changed: {r['id']}")
        if r["dataset"] in ("motion", "custom"):
            from ..inputs.config import resolve

            adapters[r["id"]] = resolve(r, args.manifest.parent, hashes=hashes).fingerprint
        if r["dataset"] == "amass":
            with np.load(path, allow_pickle=False) as archive:
                gender = str(archive["gender"]).upper()
            if gender not in ("FEMALE", "MALE", "NEUTRAL"):
                raise ValueError("unknown SMPL-X model")
            if gender not in models:
                models[gender] = file_hash(args.smplx/f"SMPLX_{gender}.npz")
    assets = dict(models=models, rig=file_hash(args.rig) if args.rig else None)
    if adapters:
        assets["adapters"] = adapters
    return assets


def methods(scales, controls):
    core = (*CONTROLS, PRIMARY) if controls else (PRIMARY,)
    return [f"{s}/{m}" for s in scales for m in core+(("selected",) if s == "team" else ())]


def final_name(scale):
    return "selected" if scale == "team" else PRIMARY


def solve(record, scale, args, seed, tag, *, source=None):
    return improve(record, scale, PROFILE, Namespace(**vars(args), initial=seed, tag=tag, iterations=16,
                                                    seed_scale=source, seed_parts="arms" if source else "all"))


def inspect(record, pairs, args):
    if not pairs:
        return
    for scale, method in pairs:
        review.review(record, scale, method, Namespace(**vars(args), label="review", cfg=REGULAR))
    audit.run(record, Namespace(**vars(args), pairs=pairs, review="review", label="checked"))


def state(record, scale, method, args):
    return read_record(args.out, record, scale, method, "review", "checked")[0]


def generate(record, args):
    """Keep all writes to a recording in one worker. Compute alternative branches only on a retry."""
    tic = perf_counter()
    opts = Namespace(**vars(args), fps=FPS, iterations=30, protocol=args.input_protocol)
    study.task(record, "common", "input", opts)
    spec = load(args.out / record["id"] / "input.json")
    if spec["frames"] < 4:
        raise ValueError("need at least four output samples for derivative checks")
    if (record["dataset"] == "boneseed" and spec["rig_sha256"] != args.input_protocol["rig"]
            or record["dataset"] == "amass" and spec["model_sha256"] not in args.input_protocol["models"].values()):
        raise ValueError("unexpected human model")
    setup = perf_counter()-tic
    for scale in args.scales:
        reference.run(record, args, scale)
        solve(record, scale, args, "hierarchy", "lm")
    inspect(record, [(s, PRIMARY) for s in args.scales], args)
    opts.protocol = args.control_protocol
    triggered = changed = False
    if "team" in args.scales:
        triggered = decision.needs_retry(state(record, "team", PRIMARY, args))
        if triggered:
            for mode in ("warm", "firm"):
                study.task(record, "team", mode, opts)
            solve(record, "team", args, "firm", "firm")
            if "r3" not in args.scales:
                reference.run(record, args, "r3")
            solve(record, "team", args, "hierarchy", "arms", source="r3")
            inspect(record, [("team", m) for m in RETRIES], args)
        decision.decide(record, "team", Namespace(**vars(args), initial=PRIMARY, candidates=list(RETRIES),
                                                  tag="selected", review="review", label="checked"))
        changed = load(args.out / record["id"] / "team" / "selected.json")["changed"]
        inspect(record, [("team", "selected")], args)
    production = perf_counter()-tic-setup
    if args.controls:
        for scale in args.scales:
            for mode in ("warm", "plain", "firm"):
                study.task(record, scale, mode, opts)
        inspect(record, [(s, m) for s in args.scales for m in CONTROLS], args)
    control_s = perf_counter()-tic-setup-production
    start = perf_counter()
    if args.dense:
        for scale in args.scales:
            for mode in ((final_name(scale), "hierarchy") if args.controls else (final_name(scale),)):
                review.review(record, scale, mode, Namespace(**vars(args), label="dense", cfg=DENSE))
    return dict(clip=record["id"], frames=spec["frames"], trigger=triggered, changed=changed, input_s=setup,
                generation_and_review_s=production, controls_s=control_s, dense_s=perf_counter()-start,
                elapsed_s=perf_counter()-tic)

def disposition(row, dense=None):
    """Separate unresolved defects, suspected events and measurements. Never classify on wrist/ankle distance."""
    if any(row[key] is None for key in ("longArcs", "elbowWindows", "kneeWindows")):
        raise ValueError("incomplete branch review")
    reasons = dict(row["issues"])
    for key, issue in (("suspects", "short_window"), ("longArcs", "long_window"),
                       ("elbowWindows", "persistent_elbow"), ("kneeWindows", "check_knee")):
        if row[key]:
            reasons[issue] = row[key]
    if dense is not None:
        for k, count in dense["issues"].items():
            if k not in reasons:
                reasons["dense_"+k] = count
    return reasons


def index_record(record, scale, args):
    method = final_name(scale)
    folder = args.out / record["id"] / scale
    row = state(record, scale, method, args)
    review.validate(load(folder/"review"/(method+".json")), REGULAR)
    dense = None
    if args.dense:
        dense = load(folder / "dense" / (method+".json"))
        review.validate(dense, DENSE)
        if (dense["export_sha256"] != row["exported"] or dense["policy"] != DENSE.fingerprint
                or dense["trace_sha256"] != file_hash(folder / "dense" / (method+".npz"))
                or dense["source_hash"] != load(folder.parent/"input.json")["human_sha256"]):
            raise ValueError("dense measurement mismatch")
    reasons = disposition(row, dense)
    entry = dict(clip=record["id"], scale=scale, dataset=record["dataset"], action=record["action"],
                 file=str((folder/(method+".npz")).relative_to(args.out)), sha256=row["exported"],
                 method=row["selected"] or row["method"], retry=row["retry"], changed=row["changed"],
                 review=reasons, primary_pass=bool(row["passed"]), frames=row["frames"], seconds=row["duration"],
                 own_wrist_p95_mm=row["ownW95"], own_ankle_p95_mm=row["ownA95"],
                 team_wrist_p95_mm=row["wrist95"], team_ankle_p95_mm=row["ankle95"],
                 max_ground_mm=row["ground"], max_self_mm=row["self"])
    if dense is not None:
        entry.update(dense_ground_mm=dense["metrics"]["ground_max_mm"], dense_self_mm=dense["metrics"]["self_max_mm"])
    return entry


def main(argv=None):
    start = perf_counter()
    args, rows = arguments(argv)
    args.version = versions(study.robot())
    if args.version["git_dirty"]:
        raise RuntimeError("use a clean checkout for recorded experiments")
    if not args.version.get("git_commit"):
        # An installed wheel has no git revision. An archive or resume still has to identify its actual code.
        root = Path(__file__).resolve().parents[1]
        files = {str(p.relative_to(root)): file_hash(p) for p in root.rglob("*.py")}
        files["native_core"] = file_hash(Path(_core.__file__))
        args.version["implementation_sha256"] = study.fingerprint(files)
    assets = verify_sources(args, rows)
    args.control_protocol = dict(version=args.version, fps=FPS, max_iter=30)
    args.input_protocol = dict(**args.control_protocol, **assets)
    resumed = [r["id"] for r in rows if (args.out/r["id"]/"input.json").exists()]
    if args.dataset:
        write_once(args.manifest, rows)
    settings = dict(input=args.input_protocol, manifest_sha256=file_hash(args.manifest),
                    manifest=os.path.relpath(args.manifest.resolve(), args.out.resolve()),
                    ids=[r["id"] for r in rows], split=args.split, scales=args.scales, profile=PROFILE,
                    cost=asdict(COSTS[PROFILE]), reference=asdict(reference.Settings()), refinement_iterations=16,
                    team_retries=RETRIES, controls=args.controls, methods=methods(args.scales, args.controls),
                    policy=asdict(REGULAR), dense=asdict(DENSE) if args.dense else None)
    write_once(args.out/"settings.json", settings)
    print(json.dumps(dict(run=study.fingerprint(settings), profile=PROFILE, recordings=len(rows),
                          scales=args.scales, version=args.version["git_commit"])), flush=True)
    # Submit longer files first as a hint. No score or action name is used for scheduling.
    queue = sorted(rows, key=lambda r: (args.manifest.parent/r["path"]).stat().st_size, reverse=True)
    if args.workers == 1:
        results = []
        for r in queue:
            results.append(generate(r, args))
            print(json.dumps(dict(done=len(results), total=len(queue), **results[-1])), flush=True)
    else:
        results = study.execute(generate, [(r, args) for r in queue], args.workers)
    index = [index_record(r, s, args) for r in rows for s in args.scales]
    screened, pending = ([entry for entry in index if bool(entry["review"]) == flag] for flag in (False, True))
    for name, records in (("screened", screened), ("pending", pending)):
        write_once(args.out/(name+".json"), records)
    timing = dict(wall_s=perf_counter()-start, workers=args.workers, cached_inputs=resumed,
                  invocation="resumed" if resumed else "cold", rows=sorted(results, key=lambda x: x["clip"]))
    # An identical invocation validates existing products. Preserve the first successful run's timing.
    if not (args.out/"timing.json").exists():
        dump(args.out/"timing.json", timing)
    print(json.dumps(dict(screened=len(screened), pending=len(pending), out=str(args.out),
                          invocation_s=round(timing["wall_s"], 3))), flush=True)
    return index
