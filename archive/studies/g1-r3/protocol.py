"""Predeclare the independent comparison, check the draw and rank *profiles* once on the entire held-out sample."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from roto.quality.files import clean, load
from roto.quality.source import file_hash
from roto.scale import pipeline

HERE = Path(__file__).resolve().parent
SAMPLE = "8b97bb78f91ec17ecd2228043bb58f7b58195735f5cd1d4c68edc49ed6d80439"
DRAWS = 10000
RNG = 197705
# Targets, motion fidelity and smoothness. A component votes by its paired median, a family by its majority.
FAMILIES = {
    "position": ("wrist95", "ankle95", "wrist99", "ankle99"),
    "posture": ("upper95", "forearm95", "leg95", "pelvisDeg95", "chestDeg95"),
    "foot": ("float95", "planted95", "slide95"),
    "hand": ("handRate", "handIncrement", "wristDeg95"),
    "amplitude_time": ("peakErrMean", "phase95"),
    "branch": ("elbowOffset95", "twistSigned", "returnRad"),
    "smoothness": ("jerk",),
}
CODES = ("T", "H", "B40", "TB40", "Q40", "TQ40", "B40_seed", "B40_cue", "B40_axis", "B40_noaxis",
         "B40_full", "B40_more",
         "Q40_seed", "Q40_cue", "Q40_axis", "Q40_noaxis", "Q40_full", "Q40_more")


def screen(r):
    return int(any(r.get(k) is None or r[k] > lim for k, lim in (
        ("ground", pipeline.DENSE.ground_mm), ("self", pipeline.DENSE.collision_mm),
        ("velocity", pipeline.DENSE.speed_tol), ("limit", pipeline.DENSE.limit_rad),
        ("tendon", pipeline.DENSE.limit_rad))))


def over(r):
    return max(0., max(r["wrist95"], r["ankle95"])-10.)


def choose(b, q):
    """Use all paired recordings, before any conditioning on endpoint estimates or screen results."""
    if not b or len(b) != len(q) or len({r["clip"] for r in b}) != len(b):
        raise ValueError("missing or repeated recordings")
    for a, c in zip(b, q, strict=True):
        if (a["scale"] != "r3" or c["scale"] != "r3"
                or any(a[k] != c[k] for k in ("clip", "source", "goal_hash", "frames", "policy"))):
            raise ValueError("different target, clip, policy or clock")
    metrics, votes = {}, {}
    for family, fields in FAMILIES.items():
        wins = 0
        for k in fields:
            values = [max(0., x[k])-max(0., y[k]) for x, y in zip(b, q)
                      if x[k] is not None and y[k] is not None]
            d = np.median(values) if values else None
            sign = 0 if d is None or abs(d) <= 1.e-8 else int(np.sign(d))
            metrics[k] = dict(n=len(values), median_b_minus_q=d, sign=sign)
            wins += sign
        votes[family] = int(np.sign(wins))
    hard = [sum(map(screen, g)) for g in (b, q)]
    usable = [sum(r["released"] for r in g) for g in (b, q)]
    excess = [np.mean([over(r) for r in g]) for g in (b, q)]
    if hard[0] != hard[1]:
        index, reason = int(np.argmin(hard)), "physical_checks"
    elif abs(usable[0]-usable[1]) >= 3:
        index, reason = int(np.argmax(usable)), "screen_count"
    elif abs(excess[0]-excess[1]) > 2.:
        index, reason = int(np.argmin(excess)), "mean_excess"
    elif sum(votes.values()):
        index, reason = int(sum(votes.values()) > 0), "motion_families"
    else:
        index, reason = 0, "default_on_tie"
    return clean(dict(selected=["B40", "Q40"][index], reason=reason, order=["B40", "Q40"], n=len(b),
                      physical=hard, released=usable, mean_excess_mm=excess, votes=votes, components=metrics))


def draw(folder):
    path = folder/"seal.json"
    if file_hash(path) != SAMPLE:
        raise ValueError("different sample")
    files = load(path)
    if any(file_hash(folder/k) != v for k, v in files.items()):
        raise ValueError("changed sampling evidence")
    spec, selected, rows = [load(folder/f) for f in ("draw.json", "selection.json", "manifest.json")]
    ids = [r["id"] for r in rows]
    keep = [r for r in selected if r["accepted"]]
    if ([r["id"] for r in keep] != ids or not all(len({r[k] for r in rows}) == 96
                                               for k in ("id", "member", "sha256"))
            or spec["draw"] != file_hash(HERE/"draw.py") or spec["previous"] != 185
            or any(r["history"]["rms_m"] < .012 or (r["earlier"] and r["earlier"]["rms_m"] < .012) for r in keep)
            or sum(r["frames"] for r in keep) != 64845):
        raise ValueError("unverified or overlapping recordings")
    return dict(ids=ids, frames={r["id"]: r["frames"] for r in keep}, seal=SAMPLE, history=spec["history"],
                rig=spec["rig"], manifest=files["manifest.json"], groups=dict(Counter(r["group"] for r in rows)))


def seal(sample, run):
    evidence = draw(sample)
    settings = load(run/"settings.json")
    if (settings["ids"] != evidence["ids"] or settings["manifest_sha256"] != evidence["manifest"]
            or evidence["rig"] != settings["input"]["rig"] or not settings["controls"]
            or not settings["benchmark"] or not settings["continuation"] or settings["split"] != "test"
            or list(settings["profiles"]) != ["B40", "Q40"]):
        raise ValueError("study does not implement the complete predeclared comparison")
    declaration = dict(evidence=evidence, script=file_hash(Path(__file__)), text=file_hash(HERE/"PROTOCOL.md"),
                       settings=file_hash(run/"settings.json"), methods=CODES, families=FAMILIES,
                       iterations=DRAWS, seed=RNG)
    target = run/"preregistered.json"
    if not target.exists() and any((run/i).exists() for i in evidence["ids"]):
        raise FileExistsError("cannot preregister after processing inputs")
    pipeline.write_once(target, declaration)
    return declaration


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("draw", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--rank", action="store_true")
    args = ap.parse_args()
    record = seal(args.draw, args.run)
    print("settings", record["settings"], "plan", file_hash(args.run/"preregistered.json"), flush=True)
    if args.rank:
        seals = load(args.run/"complete.json")
        for rel, value in seals.items():
            if file_hash(args.run/rel) != value:
                raise ValueError("changed archive: "+rel)
        all_data = {k: [] for k in CODES}
        for clip in record["evidence"]["ids"]:
            entry = load(args.run/"complete"/(clip+".json"))
            if (entry["codes"] != list(CODES) or entry["settings_sha256"] != record["settings"]
                    or entry["frames"] != record["evidence"]["frames"][clip]):
                raise ValueError("unpaired study")
            for m in CODES:
                file = "results/"+clip+"/"+m+".json"
                if file_hash(args.run/file) != entry["files"][file]:
                    raise ValueError("changed evidence")
                all_data[m].append(load(args.run/file)["row"])
        verdict = choose(all_data["B40_full"], all_data["Q40_full"])
        pipeline.write_once(args.run/"choice.json", verdict)
        print(verdict["selected"], verdict["reason"], verdict["votes"])


if __name__ == "__main__":
    main()
