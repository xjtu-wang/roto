"""Development-only sensitivity to signal correction, evaluated separately from multiple starts."""
import argparse
from pathlib import Path

from inspect_run import save
from r3_metrics import Context, checked
from r3_repair import Assist, trial
from r3_solver import PROFILES, identify, replay, trigger

from roto.quality.files import dump
from roto.retarget.clip import versions
from roto.scale import study

REPAIRS = {"half": Assist(gain=.5), "guide": Assist(), "double": Assist(gain=2.)}


def job(record, profile, args):
    clip = record["id"]
    ctx = Context.read(args.out/clip)
    base = checked(ctx, "r3", PROFILES[profile][0])
    if not trigger(base.row):
        return dict(clip=clip, profile=profile, skipped=True)
    identify(ctx, profile)
    pairs = []
    for tag in args.variants:
        result = trial(ctx, args, profile, base, REPAIRS[tag], tag)
        if result is not None:
            pairs.append(("r3", result[0]))
    replay(record, args, pairs)
    stats = [save(args.dest/clip, name, checked(ctx, scale, name)) for scale, name in pairs]
    return dict(clip=clip, profile=profile, remaining={r["code"]: list(trigger(r)) for r in stats})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--ids", nargs="+")
    p.add_argument("--variants", nargs="+", choices=REPAIRS, default=list(REPAIRS))
    args = p.parse_args()
    args.manifest, args.split = args.out/"manifest.json", "test"
    records = study.records(args)
    args.version = versions(study.robot())
    if args.version["git_dirty"] is not False or not args.version.get("git_commit"):
        raise ValueError("expected a clean ROTO installation")
    args.dest.mkdir(exist_ok=False, parents=True)
    for r in records:
        if not (args.out/r["id"]/"scale_components.npz").is_file():
            raise ValueError("finish initial audit first")
    jobs = [(r, key, args) for r in records for key in PROFILES]
    if args.workers > 1:
        results = study.execute(job, jobs, args.workers)
    else:
        results = [job(*params) for params in jobs]
    dump(args.dest/"index.json", results)


if __name__ == "__main__":
    main()
