"""R3 retargeting for Unitree G1. All exported candidates undergo independent review and 16-way replay.

python studies/g1-r3/retarget.py walk.bvh --dataset lafan --out out/one
python studies/g1-r3/retarget.py clips.json --split test --out out/paired --profile both --controls --workers 4
"""
import argparse
import json
import os
import subprocess
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from inspect_run import save
from r3_batch import ingest, prepare, primary
from r3_gate import AXIS, CUE, SEEDS, as_result, evaluate
from r3_metrics import checked, flat
from r3_release import finish, publish, receipt, validate
from r3_select import EXTRA
from r3_solver import HERE, ITERATIONS, PROFILES, SIGMA, WEIGHT, WRIST

from roto import _core
from roto.quality.files import clean, dump, load
from roto.quality.source import file_hash
from roto.scale import decision, pipeline, reference, study
from roto.scale.motion import COSTS

VERSION = "g1-r3-v1"
DEFAULT = "b40"
RESERVED = {"results", "complete", "robot", "settings.json", "summary.json", "recordings.csv", "timing.json",
            "complete.json", "source.json", "rehearsal.json"}
MODULES = ("retarget", "inspect_run", "r3_batch", "r3_solver", "r3_metrics", "r3_select", "r3_gate", "r3_repair",
           "r3_signals", "r3_release", "shoulder_trial")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False, epilog="""Input options
  source                       A BVH, SMPL-X stageii NPZ or manifest JSON
  --out PATH                   Fresh destination or a matching run to resume
  --dataset boneseed|lafan|amass   Use with a single file
  --start N --count N          Original frames for a LAFAN or AMASS recording
  --split dev|test|probe|blind Select a manifest split
  --ids ID [ID ...]            Restrict the selected split
  --rig PATH                   Matching SOMA-X rig for BONES-SEED
  --smplx PATH                 SMPL-X body models for AMASS
  --workers N                  Worker processes (default 1)
  --controls                   Also replay T (team hierarchy) and H (R3 hierarchy)

The output robot/PROFILE/screened and pending folders contain G1-only NPZ files.
Review the remaining alerts in robot/index.json. The 10 mm summaries never gate export.
""")
    parser.add_argument("--profile", choices=("b40", "q40", "both"), default=DEFAULT,
                        help=f"R3 with reduced near-target gradients or fixed quadratic precision (default {DEFAULT})")
    parser.add_argument("--benchmark", action="store_true",
                        help="include controls, matched team-scale refinements and budgeted continuation")
    parser.add_argument("--continuation", action="store_true",
                        help="also continue each triggered primary under the full retry time allowance")
    parser.add_argument("--prepare-only", action="store_true", help="record settings and input hashes, without solving")
    parser.add_argument("--expected", help="require this SHA-256 of settings.json before solving")
    opts, other = parser.parse_known_args(argv)
    args, records = pipeline.arguments(other)
    if args.scales != ["team"] or any(x.startswith("--scale") for x in other):
        parser.error("this command implements R3, use --profile to choose the objective")
    if any(r["id"] in RESERVED for r in records):
        parser.error("a recording ID conflicts with an output name")
    args.dense = True
    args.controls |= opts.benchmark
    args.benchmark = opts.benchmark
    args.continuation = opts.continuation or args.benchmark
    args.profiles = list(PROFILES) if opts.profile == "both" else [opts.profile.upper()]
    args.prepare_only = opts.prepare_only
    args.expected = opts.expected
    return args, records


def provenance():
    def git(*params):
        return subprocess.check_output(["git", "-C", str(HERE), *params], text=True).strip()
    revision = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise RuntimeError("commit study changes before recording a run")
    files = [HERE/(m+".py") for m in MODULES] + [WRIST.with_name(m+".py") for m in ("wrist", "gesture", "experiment")]
    source = Path(study.__file__).resolve().parents[1]
    impl = {path.relative_to(HERE.parent).as_posix(): file_hash(path) for path in files}
    lib = {path.relative_to(source).as_posix(): file_hash(path) for path in sorted(source.rglob("*.py"))}
    return dict(revision=revision, implementation=impl, source=study.fingerprint(lib),
                core=file_hash(Path(_core.__file__)))


def settings(args, records):
    provenance_ = provenance()
    return clean(dict(release=VERSION, engine=provenance_, input=args.input_protocol, split=args.split,
                      ids=[r["id"] for r in records], manifest_sha256=file_hash(args.manifest),
                      manifest=os.path.relpath(args.manifest.resolve(), args.out.resolve()),
                      reference=asdict(reference.Settings()), iterations=ITERATIONS, wrist_rate=WEIGHT,
                      wrist_sigma_s=SIGMA, profiles={p: asdict(COSTS[PROFILES[p][1]]) for p in args.profiles},
                      seeds=SEEDS, correction=asdict(CUE), axis=AXIS, regular=asdict(pipeline.REGULAR),
                      dense=asdict(pipeline.DENSE), score={**decision.SCALES, **EXTRA},
                      controls=args.controls, benchmark=args.benchmark, continuation=args.continuation))


def alias(folder, name, reading):
    key = reading.row["trace_key"]
    source = load(folder/(key+".json"))
    row = source["row"]
    if row["exported"] != reading.row["exported"] or row["method"] != reading.row["method"]:
        raise ValueError("selection differs from inspected export")
    source["row"] = dict(flat(reading.row), code=name, evidence_hash=row["evidence_hash"])
    dump(folder/(name+".json"), source)


def run(record, args):
    begin = perf_counter()
    clip = record["id"]
    folder = args.out/"results"/clip
    if (args.out/"complete"/(clip+".json")).exists():
        previous = validate(args.out, clip, args.signature)
        return dict(clip=clip, reused=True, alerts=previous["alerts"])
    resumed = (args.out/clip/"input.json").is_file()
    ctx = ingest(record, args)
    ready = perf_counter()
    pairs = primary(ctx, args)
    base = {}
    for k, (scale, name) in pairs.items():
        reading = as_result(checked(ctx, scale, name), code=k)
        save(folder, k, reading)
        if k in PROFILES:
            base[k] = reading
    observed = perf_counter()
    codes = list(pairs)
    published, alerts, changed = [], {}, []
    for profile in args.profiles:
        results, report = evaluate(ctx, args, profile, base[profile], folder)
        for code, result in results.items():
            alias(folder, code, result)
            codes.append(code)
        choice = results[profile+"_full"]
        published.append(publish(args.out, profile, choice))
        alerts[profile] = list(choice.row["alerts"])
        if report["selected"]["full"] != "base":
            changed.append(profile)
    finished = perf_counter()
    entry = dict(clip=clip, settings_sha256=args.signature, codes=codes, alerts=alerts, published=published,
                 frames=len(ctx.motion.time), resumed=resumed, ingest_s=ready-begin, primary_s=observed-ready,
                 retry_publish_s=finished-observed, total_s=finished-begin)
    receipt(args.out, entry)
    return dict(clip=clip, seconds=round(entry["total_s"], 2), changed=changed, alerts=alerts, reused=False)


def main(argv=None):
    start = perf_counter()
    args, records = arguments(argv)
    prepare(args, records)
    config = settings(args, records)
    path = args.out/"settings.json"
    pipeline.write_once(path, config)
    args.signature = file_hash(path)
    if args.expected and args.expected != args.signature:
        raise ValueError("the run differs from the preregistered settings")
    print(json.dumps(dict(protocol_sha256=args.signature, recordings=len(records), profiles=args.profiles)), flush=True)
    if args.prepare_only:
        return
    ids = config["ids"]
    cold = not any((args.out/i/"input.json").exists() for i in ids)
    if args.workers == 1:
        for r in records:
            print(json.dumps(run(r, args)), flush=True)
    else:
        study.execute(run, [(r, args) for r in records], args.workers)
    if (provenance() != config["engine"] or file_hash(path) != args.signature
            or file_hash(args.manifest) != config["manifest_sha256"]
            or dict(**args.control_protocol, **pipeline.verify_sources(args, records)) != args.input_protocol):
        raise ValueError("motion, model or study changed during execution")
    summary = finish(args.out, args.signature, ids)
    timing = args.out/"timing.json"
    if not timing.exists():
        dump(timing, dict(invocation="cold" if cold else "resumed", wall_s=perf_counter()-start, workers=args.workers,
                          signature=args.signature, completed=file_hash(args.out/"complete.json")))
    elif load(timing)["completed"] != file_hash(args.out/"complete.json"):
        raise ValueError("time record belongs to another run")
    for code, values in summary.items():
        print(json.dumps(dict(code=code, **values)), flush=True)


if __name__ == "__main__":
    main()
