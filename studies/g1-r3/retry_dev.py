"""Replay and retry archived B40 and Q40 controls. Use only on a writable copy of the development exports."""
import argparse
from pathlib import Path

from inspect_run import save
from r3_metrics import Context, checked
from r3_solver import PROFILES, retries, trigger

from roto.quality.files import dump, load
from roto.retarget.clip import versions
from roto.scale import study


def job(record, profile, args):
    clip = record["id"]
    ctx = Context.read(args.out/clip)
    base = checked(ctx, "r3", PROFILES[profile][0])
    why = trigger(base.row)
    if not why:
        return dict(clip=clip, profile=profile, skipped=True)
    pairs, receipts, spent = retries(ctx, args, profile, args.seeds, continuation=args.continuation)
    folder = args.dest/clip
    stats = [save(folder, name, checked(ctx, scale, name)) for scale, name in pairs]
    dump(folder/(profile+"-retries.json"), dict(profile=profile, clip=clip, reasons=why, results=receipts,
                                                extra_work_s=spent, primary=base.row["exported"]))
    return dict(clip=clip, profile=profile, reasons=list(why), work_s=round(spent, 2),
                remaining={r["code"]: list(trigger(r)) for r in stats})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="run directory with manifest.json and archived primary exports")
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--ids", nargs="+")
    p.add_argument("--continuation", action="store_true")
    p.add_argument("--seeds", nargs="+", choices=("firm", "sequential", "arms"), default=["firm", "arms"])
    p.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.profiles)) != len(args.profiles):
        p.error("duplicate seeds or profiles")
    args.manifest, args.split = args.out/"manifest.json", "test"
    records = study.records(args)
    args.version = versions(study.robot())
    if args.version["git_dirty"] is not False or not args.version.get("git_commit"):
        raise ValueError("expected a clean ROTO installation")
    args.control_protocol = dict(version=args.version, fps=120, max_iter=30)
    args.dest.mkdir(exist_ok=False, parents=True)
    # A shared source-component cache may be read in parallel only after the controls populate it.
    for r in records:
        if not (args.out/r["id"]/"scale_components.npz").is_file():
            raise ValueError("finish initial audit first")
        for scale, filename in (("r3", "warm"), ("r3", "firm"), ("team", "hierarchy")):
            load(args.out/r["id"]/scale/(filename+".json"))
    jobs = [(r, key, args) for r in records for key in args.profiles]
    if args.workers > 1:
        results = study.execute(job, jobs, args.workers)
    else:
        results = [job(*params) for params in jobs]
    dump(args.dest/"index.json", results)


if __name__ == "__main__":
    main()
