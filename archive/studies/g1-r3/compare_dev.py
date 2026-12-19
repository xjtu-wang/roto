"""Report every development retry and every rejection. Never overwrite the archived primary runs."""
import argparse
from pathlib import Path

from roto.g1.r3_metrics import Context, checked, flat
from roto.g1.r3_select import decide
from roto.g1.r3_solver import PROFILES, identify, trigger
from roto.quality.files import dump, load
from roto.scale import study, tables


def panels():
    base = ["firm", "arms"]
    groups = dict(fixed=base, more=["more"], only_firm=["firm"], only_arms=["arms"])
    for method in ("half", "guide", "double"):
        groups[method] = [method]
        groups["with_"+method] = [*base, method]
    return groups


def job(record, profile, args):
    ctx = Context.read(args.out/record["id"])
    base = checked(ctx, "r3", PROFILES[profile][0])
    if not trigger(base.row):
        return dict(clip=record["id"], profile=profile, skip=True)
    identify(ctx, profile)
    control = load(args.retry/record["id"]/(profile+"-retries.json"))
    if control["primary"] != base.row["exported"] or control["reasons"] != trigger(base.row):
        raise ValueError("changed primary")
    test = ["firm", "arms", "more", "half", "guide", "double"]
    candidates = {}
    for k in test:
        name = profile.lower()+"-"+k
        meta = load(ctx.root/"r3"/(name+".json"))
        if (k == "more" and meta["budget_s"] != control["extra_work_s"]
                or k in control["results"] and control["results"][k] != meta):
            raise ValueError("changed trial")
        candidates[k] = checked(ctx, "r3", name)
    picked = {}
    everything, scored = decide(base, list(candidates.values()), ctx.allowance)
    # Reuse the exact same whole-export gates for all subsets. Ties retain the first candidate.
    scores = {s["method"]: s for s in scored["scores"]}
    for tag, ids in panels().items():
        included = [base] + [candidates[k] for k in ids]
        pool = [s for s in included if not scores[s.row["method"]]["reasons"]]
        best = min(pool, key=lambda s: (bool(trigger(s.row)), scores[s.row["method"]]["loss"]))
        picked[tag] = best.row["method"]
    row = dict(clip=record["id"], profile=profile, choices=picked, **{k: v for k, v in scored.items() if k != "clip"})
    row["trials"] = [flat(s.row) for s in (base, *candidates.values())]
    dump(args.dest/(record["id"]+"-"+profile+".json"), row)
    return dict(clip=record["id"], profile=profile, picks=picked, skip=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("retry", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    args.manifest, args.split, args.ids = args.out/"manifest.json", "test", None
    args.dest.mkdir(exist_ok=False, parents=True)
    jobs = [(r, key, args) for r in study.records(args) for key in PROFILES]
    results = study.execute(job, jobs, args.workers) if args.workers > 1 else [job(*p) for p in jobs]
    dump(args.dest/"index.json", results)
    out = []
    for f in sorted(args.dest.glob("*-?40.json")):
        data = load(f)
        for s, row in zip(data["scores"], data["trials"], strict=True):
            out.append(dict(**row, profile=data["profile"], rejected=s["reasons"], loss=s["loss"]))
    tables.csv_file(args.dest/"comparison.csv", out)


if __name__ == "__main__":
    main()
