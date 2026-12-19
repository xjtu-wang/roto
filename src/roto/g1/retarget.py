"""Run the verified trajectory pipeline shared by the G1 CLI and archived comparisons."""
import json
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from roto import _core
from roto.g1 import VERSION
from roto.g1.r3_batch import ingest, prepare, primary
from roto.g1.r3_gate import AXIS, CUE, SEEDS, as_result, evaluate
from roto.g1.r3_metrics import checked, flat, save
from roto.g1.r3_release import finish, publish, receipt, validate
from roto.g1.r3_select import EXTRA
from roto.g1.r3_solver import ITERATIONS, PROFILES, SIGMA, WEIGHT
from roto.quality.files import clean, dump, load
from roto.quality.source import file_hash
from roto.scale import decision, pipeline, reference, study
from roto.scale.motion import COSTS

RESERVED = {"results", "complete", "robot", "settings.json", "summary.json", "recordings.csv", "timing.json",
            "complete.json", "source.json", "rehearsal.json"}


def provenance():
    """Bind every run to the actual Python sources and native binary, including local builds."""
    source = Path(__file__).resolve().parents[1]
    lib = {path.relative_to(source).as_posix(): file_hash(path) for path in sorted(source.rglob("*.py"))}
    return dict(source=study.fingerprint(lib), core=file_hash(Path(_core.__file__)))


def settings(args, records, engine):
    return clean(dict(release=VERSION, engine=engine, research=args.research, input=args.input_protocol,
                      split=args.split, ids=[r["id"] for r in records], manifest_sha256=file_hash(args.manifest),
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
    codes = list(pairs) if args.research else []
    published, alerts, changed = [], {}, []
    for profile in args.profiles:
        results, report = evaluate(ctx, args, profile, base[profile], folder)
        for code, result in results.items():
            if not args.research and code != profile+"_full":
                continue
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


def execute(args, records, *, identify=provenance, research=False):
    start = perf_counter()
    args.research = research
    prepare(args, records, require_commit=research)
    config = settings(args, records, identify())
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
    if (identify() != config["engine"] or file_hash(path) != args.signature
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
    return summary
