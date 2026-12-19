"""Development ablation for nearly parallel shoulder pitch/yaw axes on R3 exports.

The weak direction of the two-axis angular Jacobian has one non-zero coefficient of either sign.
Estimate it at the unchanged primary trajectory and keep that direction fixed during the trial.
"""
import argparse
from pathlib import Path
from shutil import copyfile

from roto.g1.r3_metrics import Context, checked, flat
from roto.g1.r3_select import decide
from roto.g1.r3_solver import PROFILES, replay
from roto.g1.shoulder_trial import refine, windows
from roto.quality.files import dump, load
from roto.quality.source import file_hash
from roto.retarget.clip import versions
from roto.scale import local, study

SIDES = ("left", "right")
GAINS = {"zero": 0., "weak": .35, "strong": 1.4}



def job(record, profile, gain, args):
    source = args.run/record["id"]
    base = checked(Context.read(source), "r3", PROFILES[profile][0])
    events = windows(base)
    if not events:
        return dict(clip=record["id"], profile=profile, skipped=True)
    args = argparse.Namespace(**vars(args), out=args.dest/profile/gain)
    dest = args.out/record["id"]
    (dest/"r3").mkdir(parents=True, exist_ok=True)
    for f in ("input.json", "human.npz", "targets.npz", "r3/"+PROFILES[profile][0]+".npz"):
        if not (dest/f).is_file():
            copyfile(source/f, dest/f)
        if file_hash(source/f) != file_hash(dest/f):
            raise ValueError("changed control")
    ctx = Context.read(dest)
    name, meta = refine(ctx, args, profile, base, events, gain, GAINS[gain])
    replay(record, args, [("r3", name)])
    trial = checked(ctx, "r3", name)
    best, comparison = decide(base, [trial], ctx.allowance)
    dump(dest/"comparison.json", dict(before=flat(base.row), after=flat(trial.row), decision=comparison,
                                      pre=meta["pre"], post=meta["post"], events=events))
    return dict(clip=record["id"], profile=profile, gain=gain, eligible=best is trial,
                reasons=comparison["scores"][1]["reasons"], remaining=trial.row["flagged"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.version = versions(study.robot())
    if args.version["git_dirty"] or not args.version["git_commit"]:
        raise RuntimeError("clean checkout required")
    pairs = []
    for f in sorted((args.run/"results").glob("*/?40.json")):
        src = load(f)
        if (any(s["reason"] in local.REVIEW and s["part"].endswith("_arm") for s in src["local"]["events"])
                or any(s["part"].endswith("_arm") for s in src["local"]["long"])):
            pairs.append((load(args.run/f.parent.name/"input.json")["input_record"], f.stem))
    if not pairs:
        raise ValueError("no paired shoulder observations")
    jobs = [(r, p, k, args) for r, p in pairs for k in GAINS]
    out = study.execute(job, jobs, args.workers)
    dump(args.dest/"index.json", out)


if __name__ == "__main__":
    main()
