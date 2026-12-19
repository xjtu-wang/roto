"""Select recording-disjoint G1 scale tests, without looking at any retargeting outputs.

Reuses the development split. Never sample the previous blind set, branch probes or long stress recordings again.
"""
import argparse
import json
import re
from pathlib import Path

from quality_sample import digest, extract, members

# Each pattern selects a different recording. The last six are additional subjects doing known LAFAN actions.
POOLS = {
    "bones": (
        "walk_arc_cw_loop_R", "walk_hands_on_back_180_loop_R", "jog_ff_loop_270_R",
        "turn_walk_270_R", "idle_turn_270_R", "injured_R_leg_walk_ff_loop_180_R",
        "jump_ff_180_R", "turn_jump_360_R", "turn_jog_270_R", "legs_shake_relax",
        "reaching_down_R", "wiping_shoes_R", "itching_right_thigh_R", "clap_forced",
        "alone_R", "chefs_kiss_R", "sneeze_R", "eureka_R"),
    "ACCAD": ("G18-__push_kick_right", "G15-__roundhouse_body_right", "C26_.*run_to_crouch",
              "B5_.*[Ww]alk_backwards", "General_A3_.*Swing_Arms_While_Stand", "D7_.*walk_to_bow"),
    "Transitions": ("punchboxing_jumpinplace", "walksideways_stand", "twistdance_kick",
                    "dance_walk", "airkick_running", "run_longjump"),
    "SSM": ("ATUSquat_sync", "clap_sync", "dribble_shoot_sync", "light_hopping_loose_sync",
            "punch_kick_sync", "running_on_the_spot_sync"),
    "lafan": ("aiming1_subject[14]", "aiming2_subject[235]", "fightAndSports1_subject[14]",
              "multipleActions1_subject[1234]", "sprint1_subject[24]", "walk4_subject1",
              "dance1_subject[123]", "dance2_subject[12345]", "jumps1_subject[125]",
              "fight1_subject[235]", "walk2_subject[134]", "run1_subject[25]"),
}


def select(index, history, seed):
    used = {r["member"] for r in history}
    known = {r["action"].split("_subject")[0] for r in history if r["dataset"] == "lafan"}
    rows = []
    for key, pools in POOLS.items():
        dataset = {"bones": "boneseed", "lafan": "lafan"}.get(key, "amass")
        for i, pattern in enumerate(pools, 1):
            paths = [p for p, name in index[key].items() if p not in used and re.fullmatch(pattern, name)]
            if not paths:
                raise ValueError(f"empty pool: {key}/{pattern}")
            member = min(paths, key=lambda s: digest(f"{seed}:{s}".encode()))
            used.add(member)
            action = index[key][member]
            cohort = "repeat-action" if key == "lafan" and action.split("_subject")[0] in known else "new"
            # Eight seconds starting eight seconds into a LAFAN recording, as in the development set.
            rows.append(dict(id=f"test-{key.lower()}-{i:02d}", split="test", group=cohort, dataset=dataset,
                             archive=key, member=member, action=action, start=240 if key == "lafan" else 0,
                             count=240 if key == "lafan" else None, scene="flat", seed=seed, pool_size=len(paths)))
    return rows


def check_disjoint(history, rows):
    for key in ("id", "sha256", "member"):
        old = {r[key] for r in history}
        new = {r[key] for r in rows}
        if old & new or len(new) != len(rows):
            raise ValueError(f"duplicate recording or key: {key}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset_root", type=Path)
    p.add_argument("--history", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=197703)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("choose a fresh path")
    history = [r for f in args.history for r in json.loads(f.read_text())]
    index = {k: members(args.dataset_root, k) for k in POOLS}
    rows = select(index, history, args.seed)
    extract(args.dataset_root, args.out, rows)
    check_disjoint(history, rows)
    print(f"{len(rows)} recordings disjoint from all {len(history)} previous recordings")


if __name__ == "__main__":
    main()
