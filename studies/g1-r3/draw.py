"""Source-only, recording-disjoint draw for the G1 R3 comparison. This program never reads robot exports."""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from roto.quality.files import dump, load
from roto.quality.source import file_hash, read
from roto.scale.study import robot

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts"))
try:
    from quality_freeze import windows
    from quality_sample import digest, extract, members
    from scale_freeze import nearest
    from scale_sample import check_disjoint
finally:
    sys.path.pop(0)

SEED = 197705
MIN_RMS = .012
# Strata reflect metadata, not labels inferred from acceptance or from motion quality.
# Each row is (archive, stratum, number of recordings, action regexp). Reserve names are sampled at the same time.
POOLS = (
    ("bones", "ordinary", 5, "walk_(ff|arc).*"),
    ("bones", "ordinary", 3, "jog_(ff|arc).*"),
    ("bones", "ordinary", 4, "checking_time_R|thinking_R|looking_around_horizontally|welcoming|greetings_hat_R|yawn_R"),
    ("bones", "branch", 3, "body_stretch_.*"),
    ("bones", "branch", 3, "(idle|walk)_hands_on_back.*"),
    ("bones", "branch", 3, "reaching_.*|triumph_.*|show_bicep_R"),
    ("bones", "branch", 3, "jumping_jack|tarzan_R|lasso_.*|egypt_dance_R"),
    ("bones", "contact", 3, "clap_.*|shoulder_clap_R"),
    ("bones", "contact", 4, "itching_(left|head|neck).*|.*dust.*|salute_R|freezing_cold"),
    ("bones", "contact", 3, "injured_R_leg_walk_ff.*|injured_R_leg_idle_turn_.*"),
    ("bones", "fast", 4, "jump_ff_.*|reach_jump_R|jog_high_knees_in_place|turn_jump_.*"),
    ("bones", "fast", 3, "turn_jog_.*|turn_walk_.*|idle_turn_.*"),
    ("bones", "fast", 3, "crowd_cheer|sneeze_R|eureka_R|don_t_know_with_hands|omg_R"),
    ("ACCAD", "ordinary", 4, "([BC][0-9]+.*(walk|run).*|QkWalk1)"),
    ("ACCAD", "branch", 3, "E[0-9]+.*(block|cross|dodg|hook).*"),
    ("ACCAD", "fast", 3, "G[0-9]+.*(kick|spin).*"),
    ("ACCAD", "contact", 2, "D[0-9]+.*(stance|ready|crouch).*"),
    ("Transitions", "branch", 4, "(jumpingjacks|punchkarate|punchboxing)_.*"),
    ("Transitions", "fast", 4, "(dance|jumpingtwist|turntwist|airkick|devishdance)_.*"),
    ("Transitions", "contact", 3, "(crouchwalk|walksideways|walkbackwards)_.*"),
    ("SSM", "fast", 2, ".*(kick|hopping).*"),
    ("SSM", "contact", 2, "jiggle_on_toes|ATUSquat_sync|shake_hips|knees"),
    ("SSM", "ordinary", 1, "walking.*|shoulders"),
    ("SFU", "ordinary", 3, ".*(Walking|Catwalk|Jogging|BackwardsWalk).*"),
    ("SFU", "fast", 2, ".*(WushuKicks|DanceTurns|XinJiang|ChaCha).*"),
    ("SFU", "contact", 2, ".*(Balance|TipToe|SideSkip|Skipping|2FeetJump).*"),
    ("TotalCapture", "ordinary", 3, "walking.*"),
    ("TotalCapture", "branch", 3, "rom.*"),
    ("HumanEva", "ordinary", 2, "(Walking|Jog)_.*"),
    ("HumanEva", "fast", 2, "(Gestures|Box)_.*"),
    ("lafan", "ordinary", 3, r"walk[123]_subject\d+"),
    ("lafan", "contact", 4, r"(push1|pushAndStumble1)_subject\d+"),
)


def candidates(index, used):
    """Prioritize action diversity before drawing additional takes, with a deterministic content-independent rank."""
    banned = {r["member"] for r in used}
    rows = []
    for i, (archive, group, count, pattern) in enumerate(POOLS, 1):
        avail = {name: action for name, action in index[archive].items()
                 if name not in banned and re.fullmatch(pattern, action, re.I)
                 and not (archive == "ACCAD" and re.search("box|bench|stairs|obstacle", action, re.I))}
        if len(avail) < count:
            raise ValueError(f"not enough recordings for slot {i} ({archive}, {group})")
        seen, order = Counter(), []
        for name in sorted(avail, key=lambda k: digest(f"{SEED}:{k}".encode())):
            order.append((seen[avail[name]], len(order), name))
            seen[avail[name]] += 1
        for j, (_, _, name) in enumerate(sorted(order)[:2*count+1], 1):
            dataset = {"bones": "boneseed", "lafan": "lafan"}.get(archive, "amass")
            rows.append(dict(id=f"r3-{archive.lower()}-{i:02d}-{j:02d}", pool=i, rank=j, quota=count,
                             group=group, action=avail[name], archive=archive, dataset=dataset, member=name,
                             seed=SEED, scene="flat", split="test", start=240 if dataset == "lafan" else 0,
                             count=240 if dataset == "lafan" else None))
            banned.add(name)
    return rows


def compare(opts, pool):
    r = robot()
    def motion(row, folder):
        return read(row, folder, r, rig=opts.rig, smplx=opts.smplx, realtime_fps=120)
    old, earlier = {}, {}
    for path in opts.history:
        for row in load(path):
            m = motion(row, path.parent)
            old[row["id"]] = windows(m.joints, m.source.fps)
        print(f"previous recordings {len(old)}", flush=True)
    results, rows, allocated = [], [], Counter()
    for raw in pool:
        i = raw["pool"]
        if allocated[i] >= raw["quota"]:
            continue
        row = raw.copy()
        if row["dataset"] == "amass":
            with np.load(opts.out/"pool"/raw["path"], allow_pickle=False) as z:
                row["count"] = min(len(z["trans"]), round(8.*float(z["mocap_frame_rate"])))
        m = motion(row, opts.out/"pool")
        if len(m.time) < 145:
            results.append(dict(id=row["id"], accepted=False, reason="less than 1.2 s"))
            continue
        seq = windows(m.joints, m.source.fps)
        history = nearest(seq, old)
        candidate = nearest(seq, earlier) if earlier else None
        ok = history["rms_m"] >= MIN_RMS and (not candidate or candidate["rms_m"] >= MIN_RMS)
        results.append(dict(id=row["id"], accepted=ok, history=history, earlier=candidate,
                            frames=len(m.time), raw_fps=m.meta["raw_fps"]))
        if ok:
            earlier[row["id"]] = seq
            rows.append(dict(row, path="pool/"+row["path"]))
            allocated[i] += 1
    dump(opts.out/"selection.json", results)
    shortage = {i: count-allocated[i] for i, (_, _, count, _) in enumerate(POOLS, 1) if count != allocated[i]}
    print("shortfalls", shortage, flush=True)
    if shortage:
        raise ValueError(f"not enough independent recordings: {shortage}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rig", type=Path, required=True)
    p.add_argument("--smplx", type=Path, required=True)
    p.add_argument("--history", type=Path, nargs="+", required=True, help="recordings evaluated in earlier studies")
    p.add_argument("--exclude", type=Path, nargs="*", default=[], help="also exclude unused candidate members")
    opts = p.parse_args()
    past = [r for f in opts.history for r in load(f)]
    check_disjoint([], past)
    extra = [r for f in opts.exclude for r in load(f)]
    opts.out.mkdir(parents=True, exist_ok=False)
    spec = dict(seed=SEED, pools=POOLS, threshold_m=MIN_RMS, window_s=1.2, stride_s=.2, mirror=True,
                previous=len(past), excluded=len({r["member"] for r in past+extra}),
                history=[file_hash(f) for f in opts.history], exclusions=[file_hash(f) for f in opts.exclude],
                draw=file_hash(Path(__file__)), rig=file_hash(opts.rig))
    dump(opts.out/"draw.json", spec)
    index = {k: members(opts.data, k) for k in dict.fromkeys(x[0] for x in POOLS)}
    pool = candidates(index, past+extra)
    extract(opts.data, opts.out/"pool", pool)
    check_disjoint(past+extra, pool)
    rows = compare(opts, pool)
    check_disjoint(past+extra, rows)
    dump(opts.out/"manifest.json", rows)
    seal = {k: file_hash(opts.out/k) for k in ("draw.json", "selection.json", "manifest.json", "pool/manifest.json")}
    dump(opts.out/"seal.json", seal)
    print(f"{len(rows)} selected", Counter(r["dataset"] for r in rows), file_hash(opts.out/"seal.json"))


if __name__ == "__main__":
    main()
