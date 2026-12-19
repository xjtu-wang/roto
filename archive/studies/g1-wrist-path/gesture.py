"""Run one gesture profile directly on a recording or manifest, with no retry or best-of selection.

python studies/g1-wrist-path/gesture.py --profile q40 clip.bvh --dataset lafan --out out/one
python studies/g1-wrist-path/gesture.py --profile b18 clips.json --split test --out out/batch --workers 4
"""
import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from experiment import configuration

from roto.g1 import wrist
from roto.g1.wrist import WristSolver
from roto.quality.files import dump, export, load
from roto.quality.source import file_hash
from roto.retarget.clip import versions, write_npz
from roto.scale import package, pipeline, reference, review, study
from roto.scale.seed import feasible, load_path
from roto.scale.soft import SoftSolver, Weights
from roto.scale.targets import construct

PROFILES = {
    "b": ("glide", "rerun"), "q": ("glide-no-soft", "rerun"),
    "b18": ("glide", "track"), "b40": ("glide", "track40"),
    "q18": ("glide-no-soft", "track"), "q40": ("glide-no-soft", "track40"),
}


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False, epilog="""Input options
  source                        A BVH, AMASS stageii NPZ, or manifest JSON
  --out PATH                    New folder or a matching run to resume
  --dataset boneseed|lafan|amass   Use with a single file
  --start N --count N           Original frame range for single LAFAN or AMASS recordings
  --split dev|test|probe|blind  Select a manifest split
  --ids ID [ID ...]             Restrict the split to these IDs
  --rig PATH                    Matching SOMA-X rig for BONES-SEED
  --smplx PATH                  AMASS model directory
  --scales team native r3       One or more mappings (default team)
  --workers N                   Number of processes (default 1)
  --controls                    Also audit the hierarchy seed
  --dense                       Included in every run, with 16 subdivisions per interval

Read the separate method counts and screened.json / pending.json before using exports.
""")
    p.add_argument("--profile", choices=PROFILES, required=True, help="b = reduced near-target gradients, "
                   "q = constant quadratic precision, optional 18/40 = angular reference filter width in ms")
    profile, other = p.parse_known_args(argv)
    args, records = pipeline.arguments(other)
    args.profile = profile.profile
    args.dense = True
    return args, records


def recipe(profile):
    control, variant = PROFILES[profile]
    name, cost, weight, track, sigma = configuration(control, variant)
    if not weight:
        return control+"-lm", cost, 0., False, None
    return name, cost, weight, track, sigma


def provenance():
    version = versions(study.robot())
    if version["git_dirty"] is not False or not version["git_commit"]:
        raise RuntimeError("use a clean ROTO checkout for a recorded gesture run")
    code = {k: file_hash(Path(wrist.__file__) if k == "wrist.py" else Path(__file__).with_name(k))
                 for k in ("gesture.py", "wrist.py", "experiment.py")}
    return version, code


def refine(record, args, scale):
    name, cost, weight, track, sigma = recipe(args.profile)
    root = args.out/record["id"]
    folder = root/scale
    spec = load(root/"input.json")
    raw, digest, warm = load_path(root, scale+"/hierarchy")
    key = dict(version=args.version, input_record=record, source_hash=spec["human_sha256"],
               method=name, scale=scale, initial_sha256=digest, targets_sha256=spec["targets_sha256"],
               implementation=args.code, seed="hierarchy", seed_scale=scale, max_iter=16, config=asdict(cost),
               wrist_rate=weight, track=track, reference_sigma_s=sigma)
    stage, path, receipt = (folder/(name+ext) for ext in ("-stages.npz", ".npz", ".json"))
    if receipt.exists():
        cached = load(receipt)
        if (any(cached.get(k) != v for k, v in key.items()) or cached["output_sha256"] != file_hash(path)
                or cached["trace_sha256"] != file_hash(stage)):
            raise FileExistsError(f"changed settings or product at {receipt}")
        return name
    if path.exists() or stage.exists():
        raise FileExistsError(f"incomplete refinement in {folder}, choose a new run directory")
    motion, robot = study.input_motion(root), study.robot()
    mapping = construct(motion, robot)[scale]
    with np.load(root/"targets.npz", allow_pickle=False) as z:
        for k, v in ((scale, mapping.xyz), ("rotations", mapping.rot), ("time", motion.time)):
            np.testing.assert_allclose(z[k], v, atol=1.e-12, rtol=0.)
    t = perf_counter()
    initial = feasible(SoftSolver(robot, mapping, Weights()), raw)
    solver = WristSolver(robot, mapping, cost, human=motion, seed=initial, max_iter=16,
                         weight=weight, tracking=track, sigma_s=sigma or .018)
    refined, info = solver.refine(initial)
    seconds = perf_counter()-t
    write_npz(stage, initial=initial, refined=refined)
    export(path, refined, motion, robot, key)
    dump(receipt, dict(**key, output_sha256=file_hash(path), trace_sha256=file_hash(stage),
                       solver=info, solve_s=seconds, warm_s=warm))
    return name


def generate(record, args):
    opts = argparse.Namespace(**vars(args), fps=pipeline.FPS, iterations=30, protocol=args.input_protocol)
    study.task(record, "common", "input", opts)
    root = args.out/record["id"]
    spec = load(root/"input.json")
    if (spec["frames"] < 4 or spec["targets_sha256"] != file_hash(root/"targets.npz")
            or spec["human_sha256"] != file_hash(root/"human.npz")):
        raise ValueError("insufficient frames or inconsistent motion evidence")
    if (record["dataset"] == "boneseed" and spec["rig_sha256"] != args.input_protocol["rig"]
            or record["dataset"] == "amass" and spec["model_sha256"] not in args.input_protocol["models"].values()):
        raise ValueError("incorrect human model")
    pairs = []
    for scale in args.scales:
        reference.run(record, args, scale)
        name = refine(record, args, scale)
        pairs.append((scale, name))
        if args.controls:
            pairs.append((scale, "hierarchy"))
    pipeline.inspect(record, pairs, args)
    cfg = argparse.Namespace(**vars(args), label="dense", cfg=pipeline.DENSE)
    for scale, name in pairs:
        review.review(record, scale, name, cfg)
    return dict(clip=record["id"], comparisons=len(pairs))


def collect(record, args, scale, name):
    folder = args.out/record["id"]/scale
    row = pipeline.state(record, scale, name, args)
    regular = load(folder/"review"/(name+".json"))
    path = folder/"dense"/(name+".json")
    dense = load(path)
    review.validate(regular, pipeline.REGULAR)
    review.validate(dense, pipeline.DENSE)
    if (dense["export_sha256"] != row["exported"] or dense["trace_sha256"] != file_hash(path.with_suffix(".npz"))
            or dense["source_hash"] != load(folder.parent/"input.json")["human_sha256"]
            or dense["metrics"]["interpolated_checks"] != 15*(row["frames"]-1)):
        raise ValueError("inconsistent dense verification")
    issues = pipeline.disposition(row, dense)
    entry = dict(clip=record["id"], scale=scale, method=scale+"/"+name, retry=False, changed=False,
                 sha256=row["exported"])
    blob = package._robot(entry, (folder/(name+".npz")).read_bytes())
    group = "pending" if issues else "screened"
    path = args.out/"robot"/group/scale/name/(record["id"]+".npz")
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if path.read_bytes() != blob:
            raise FileExistsError(f"changed robot package at {path}")
    else:
        with path.open("xb") as f:
            f.write(blob)
    return dict(clip=record["id"], method=entry["method"], file=str(path.relative_to(args.out)),
                sha256=hashlib.sha256(blob).hexdigest(), export_sha256=row["exported"],
                review=issues, frames=row["frames"],
                team_wrist_p95_mm=row["wrist95"], team_ankle_p95_mm=row["ankle95"],
                own_wrist_p95_mm=row["ownW95"], own_ankle_p95_mm=row["ownA95"], jerk_rad_s3=row["jerk"],
                dense_ground_mm=dense["metrics"]["ground_max_mm"], dense_self_mm=dense["metrics"]["self_max_mm"])


def main(argv=None):
    args, records = parse(sys.argv[1:] if argv is None else argv)
    args.version, args.code = provenance()
    assets = pipeline.verify_sources(args, records)
    args.input_protocol = dict(version=args.version, fps=pipeline.FPS, max_iter=30, **assets)
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    name, cost, weight, _, sigma = recipe(args.profile)
    names = [name] + (["hierarchy"] if args.controls else [])
    if any(r["id"] in ("robot", "settings.json", "source.json", "screened.json", "pending.json") for r in records):
        raise ValueError("recording ID collides with a run artifact")
    if not (output/"settings.json").exists() and any(output.iterdir()):
        raise FileExistsError("use an empty directory or a matching gesture run")
    if (output/"settings.json").exists() and not load(output/"settings.json").get("gesture"):
        raise FileExistsError("use a new output directory for the gesture study")
    if args.dataset:
        pipeline.write_once(args.manifest, records)
    settings = dict(gesture=args.profile, implementation=args.code, input=args.input_protocol,
                    manifest_sha256=file_hash(args.manifest), ids=[r["id"] for r in records], scales=args.scales,
                    methods=names, split=args.split, reference=asdict(reference.Settings()),
                    cost=asdict(cost), wrist_rate=weight, sigma_s=sigma, iterations=16,
                    policy=asdict(pipeline.REGULAR), dense=asdict(pipeline.DENSE))
    pipeline.write_once(output/"settings.json", settings)
    if args.workers == 1:
        for r in records:
            print(json.dumps(generate(r, args)), flush=True)
    else:
        study.execute(generate, [(r, args) for r in records], args.workers)
    results = [collect(r, args, scale, tag) for r in records for scale in args.scales for tag in names]
    for group in ("screened", "pending"):
        pipeline.write_once(output/(group+".json"), [r for r in results if bool(r["review"]) == (group == "pending")])
    counts = {}
    for item in results:
        group = counts.setdefault(item["method"], dict(evaluated=0, screened=0, pending=0))
        group["evaluated"] += 1
        group["pending" if item["review"] else "screened"] += 1
    print(json.dumps(dict(profile=args.profile, recordings=len(records), methods=counts, out=str(output))), flush=True)


if __name__ == "__main__":
    main()
