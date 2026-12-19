"""Seal a new set of G1 paired recordings before any optimization on those recordings.

Run from the repository root with PYTHONPATH pointing at archive/scripts. Only human kinematics
are used in selection. Archived body models and original clips stay in the dataset environment.
"""

import argparse
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from experiment import configuration
from quality_freeze import windows
from quality_sample import digest, extract, members
from scale_freeze import freeze, nearest
from scale_sample import check_disjoint

from roto.g1 import wrist
from roto.quality.files import dump, load
from roto.quality.source import file_hash, read
from roto.scale import study
from roto.scale.motion import COSTS

SEED = 197704
MIN_RMS = .012
POOLS = {
    "bones": (
        "body_stretch_.*", "clap_.*", "idle_hands_on_back_.*", ".*dust.*|freezing_cold",
        "don_t_know_.*|i_got_this|eureka_R", "jog_.*", "walk_.*", ".*turn_.*",
    ),
    "SSM": (
        "wrists_up_down|ankles", "jumping_jacks_sync|side_hopping|hop_on_one_leg_sync",
        "punching|chicken_wings|shake_shoulders", "clap_sync|dance_sync|special_move_sync",
    ),
    "Transitions": ("airkick_.*", "crouchwalk_.*", "dance_.*", "JOOF_.*"),
    "lafan": (
        r"aiming[12]_subject\d+", r"dance1_subject\d+", r"dance2_subject\d+",
        r"fight(AndSports)?1_subject\d+", r"jumps1_subject\d+", r"multipleActions1_subject\d+",
        r"(run2|sprint1)_subject\d+", r"walk[123]_subject\d+",
    ),
}


def ranked(index, history):
    used = {r["member"] for r in history}
    out = []
    for archive, patterns in POOLS.items():
        dataset = {"bones": "boneseed", "lafan": "lafan"}.get(archive, "amass")
        for i, pattern in enumerate(patterns, 1):
            pool = f"confirm-{archive.lower()}-{i:02d}"
            avail = [name for name, action in index[archive].items()
                     if name not in used and re.fullmatch(pattern, action)]
            if not avail:
                raise ValueError(f"empty candidate set: {pool}")
            candidates = sorted(avail, key=lambda name: digest(f"{SEED}:{name}".encode()))[:4]
            for j, member in enumerate(candidates, 1):
                used.add(member)
                out.append(dict(id=f"{pool}-{j}", group=pool, rank=j, dataset=dataset, archive=archive,
                                member=member, action=index[archive][member], seed=SEED, split="test",
                                start=240 if dataset == "lafan" else 0, count=240 if dataset == "lafan" else None,
                                scene="flat"))
    return out


def protocol():
    methods = {}
    for control in ("glide", "glide-no-soft"):
        methods[control+"-lm"] = dict(cost=asdict(COSTS[control]), precision=0.)
        for variant in ("track", "track40"):
            mode, cost, weight, track, sigma = configuration(control, variant)
            methods[mode] = dict(cost=asdict(cost), precision=weight, tracking=track, sigma_s=sigma)
    return dict(seed=SEED, minimum_rms_m=MIN_RMS, pools=POOLS, primary="team/quadratic-track40",
                baseline="team/hierarchy", established="team/selected", grid=methods, scale="team",
                fps=120, iterations=16, filtered_matrix_s=.040, incremental_intervals=12, fast_rad_s=4.,
                min_coherence=.8, coherence_intervals=7, precision_mm=2., band_mm=10., dense=16,
                bootstraps=10000, bootstrap_seed=197703,
                primary_measures=["wrist95", "ankle95", "float95", "extraMean", "upper95", "forearm95", "base95",
                                  "jerk", "hand_rate_mae", "hand_increment_deg", "screened"],
                groups=["all", "hierarchy_screened", "common10", "pair_diff2"],
                code={k: file_hash(Path(wrist.__file__) if k == "wrist.py" else Path(__file__).with_name(k))
                      for k in ("confirmation.py", "experiment.py", "wrist.py", "PROTOCOL.md")})


def isolate(opts, pool):
    r = study.robot()
    known = {}
    for path in opts.history:
        for row in load(path):
            if row["id"] in known:
                raise ValueError("duplicate history ID")
            m = read(row, path.parent, r, rig=opts.rig, smplx=opts.smplx, realtime_fps=120)
            known[row["id"]] = windows(m.joints, m.source.fps)
        print(f"history {len(known)}", flush=True)
    attempts, accepted = [], {}
    for row in pool:
        if row["group"] in accepted:
            continue
        if row["dataset"] == "amass":
            with np.load(opts.out/"pool"/row["path"], allow_pickle=False) as z:
                row["count"] = min(len(z["trans"]), round(float(z["mocap_frame_rate"])*8))
        m = read(row, opts.out/"pool", r, rig=opts.rig, smplx=opts.smplx, realtime_fps=120)
        f = windows(m.joints, m.source.fps)
        evidence = nearest(f, known)
        keep = evidence["rms_m"] >= MIN_RMS
        attempts.append(dict(id=row["id"], keep=keep, **evidence))
        if keep:
            accepted[row["group"]] = dict(row, path="pool/"+row["path"])
            known[row["id"]] = f
    dump(opts.out/"selection.json", attempts)
    if len(accepted) != sum(map(len, POOLS.values())):
        raise ValueError("insufficient isolated records")
    return list(accepted.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset_root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--history", type=Path, nargs="+", required=True)
    p.add_argument("--rig", type=Path, required=True)
    p.add_argument("--smplx", type=Path, required=True)
    opts = p.parse_args()
    opts.out.mkdir(parents=True, exist_ok=False)
    dump(opts.out/"protocol.json", protocol())
    past = [r for path in opts.history for r in load(path)]
    check_disjoint([], past)
    pool = ranked({a: members(opts.dataset_root, a) for a in POOLS}, past)
    extract(opts.dataset_root, opts.out/"pool", pool)
    check_disjoint(past, pool)
    rows = isolate(opts, pool)
    if Counter(r["dataset"] for r in rows) != {"boneseed": 8, "amass": 8, "lafan": 8}:
        raise ValueError("unexpected group sizes")
    check_disjoint(past, rows)
    manifest = opts.out/"manifest.json"
    dump(manifest, rows)
    freeze(argparse.Namespace(manifest=manifest, ids=None, split="test", history=opts.history, rig=opts.rig,
                              smplx=opts.smplx, cohorts=None, out=opts.out/"freeze.json",
                              extra=["glide", "glide-no-soft"]))
    report = load(opts.out/"freeze.json")
    if report["flags"] or any(v["previous"] and v["previous"]["rms_m"] < MIN_RMS for v in report["nearest"].values()):
        raise RuntimeError("repeat motion in verification")
    dump(opts.out/"seal.json", {k: file_hash(opts.out/k) for k in (
        "protocol.json", "manifest.json", "freeze.json", "pool/manifest.json", "selection.json")})
    print("seal", file_hash(opts.out/"seal.json"), flush=True)


if __name__ == "__main__":
    main()
