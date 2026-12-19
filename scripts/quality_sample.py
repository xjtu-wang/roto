"""Prepare small, deterministic, recording-disjoint quality sets directly from the three archives.

No full extraction. All paths inside archives are used for reading only. The manifest and the raw clips stay private.
"""
import argparse
import csv
import hashlib
import json
import re
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

# Each tuple is (dataset, action pool). Select a recording independently within each pool, without looking at results.
POOLS = {
    "dev/branch": [
        ("bones", "reaching_up_R"), ("bones", "body_stretch_opt_3"), ("bones", "jumping_jack"),
        ("ACCAD", "E2_-__Jab_right"), ("Transitions", "punchkarate_walk"), ("lafan", "dance1_subject[123]")],
    "dev/contact": [
        ("bones", "idle_turn_360_R"), ("bones", "reach_jump_R"), ("ACCAD", "General_A1_-_Stand"),
        ("SFU", "0018_Moonwalk001"), ("lafan", "jumps1_subject[125]"), ("lafan", "walk1_subject[125]")],
    "dev/amplitude": [
        ("bones", "itching_head_R"), ("bones", "itching_left_arm_R"), ("bones", "jog_high_knees_in_place"),
        ("ACCAD", "General_A7_-_Crouch"), ("ACCAD", "G3_-_front_kick"), ("lafan", "fight1_subject[235]")],
    "dev/ordinary": [
        ("bones", "walk_ff_loop_.*"), ("bones", "looking_around_horizontally|thinking_R|yawn_R|stinky_1_R"),
        ("ACCAD", "B[12]_-_.*[Ww]alk.*"), ("SFU", "0005_(Jogging|SlowTrot|BackwardsWalk)001"),
        ("lafan", "walk2_subject[134]"), ("lafan", "run1_subject[25]")],
    "blind/difficult": [
        ("bones", "triumph_two_handed"), ("bones", "clap_enthusiastic"), ("ACCAD", "G4_-spinning_back_kick"),
        ("ACCAD", "E8_-_uppercut_right"), ("SFU", "0018_DanceTurns00[12]"), ("lafan", "dance2_subject[12345]")],
    "blind/ordinary": [
        ("bones", "jog_arc_cw_loop_R|jog_ff_start_.*"), ("bones", "greetings_hat_R|salute_R|checking_time_R"),
        ("ACCAD", "C[12]_-_.*[Rr]un.*"), ("SFU", "0005_(SideSkip|Stomping|2FeetJump)001"),
        ("lafan", "walk3_subject[12345]"), ("lafan", "run2_subject[14]")],
    # Development-only probes for scarce branch failures, excluded from the primary and blind denominators.
    "probe/branch": [("bones", s) for s in (
        "triumph_one_handed_R", "crowd_cheer", "body_stretch_opt_1", "body_stretch_opt_2", "body_stretch_opt_4",
        "shoulder_clap_R", "egypt_dance_R", "itching_neck_R", "itching_left_forearm_R", "omg_R", "show_bicep_R",
        "reaching_far_R", "don_t_know_with_hands", "welcoming", "screaming", "brush_off_dust", "freezing_cold",
        "tarzan_R", "lasso_dance_R", "lamenting")] + [
        ("SFU", "0018_TraditionalChineseDance001"), ("SFU", "0018_XinJiang00[23]"),
        ("SFU", "0007_Cartwheel001"), ("Transitions", "jumpinplace_jumpingtwist360")],
}


def digest(x: bytes) -> str:
    return hashlib.sha256(x).hexdigest()


def archive(root, key):
    if key == "bones":
        return root / "boneseed/soma_uniform.tar.gz"
    if key == "lafan":
        return root / "lafan/lafan1.zip"
    return root / "amass" / (key + ".tar.bz2")


def members(root, key):
    path = archive(root, key)
    if key == "lafan":
        with zipfile.ZipFile(path) as z:
            return {name: Path(name).stem for name in z.namelist() if name.endswith(".bvh")}
    with tarfile.open(path, mode="r|*") as tf:
        names = {}
        for m in tf:
            if not m.isfile():
                continue
            if key == "bones" and m.name.endswith(".bvh"):
                names[m.name] = None
                if len(names) == 3000:  # bounded archive prefix, not a random draw from the full release
                    break
            elif m.name.endswith("_stageii.npz"):
                names[m.name] = Path(m.name).name.removesuffix("_stageii.npz")
    if key != "bones":
        return names
    approved = {}
    with (root / "boneseed/metadata/seed_metadata_v004.csv").open() as f:
        for r in csv.DictReader(f):
            name = r["move_soma_uniform_path"]
            if (name in names and r["is_mirror"] == "False" and r["content_props"] == "0"
                    and 260 <= int(r["move_duration_frames"]) <= 1100):
                approved[name] = r["content_name"]
    return approved


def select(index, seed):
    selected, seen = [], set()
    for label, pools in POOLS.items():
        split, group = label.split("/")
        for i, (key, pattern) in enumerate(pools):
            slug = f"{split}-{group}-{i + 1:02d}"
            matches = [p for p, name in index[key].items() if re.fullmatch(pattern, name)]
            if not matches:
                raise ValueError(f"{slug}: no match for {key}/{pattern}")
            path = min(matches, key=lambda s: digest(f"{seed}:{s}".encode()))
            family = (key, index[key][path].split("_subject")[0])
            if family in seen:
                raise ValueError(f"repeated recording family {family}")
            seen.add(family)
            dataset = {"bones": "boneseed", "lafan": "lafan"}.get(key, "amass")
            # LAFAN recordings span minutes. Define independent 8 s clips before any solve, retaining the frame index.
            start = 240 if key == "lafan" else 0
            selected.append(dict(id=slug, split=split, group=group, dataset=dataset, archive=key, member=path,
                                 action=index[key][path], start=start, count=240 if key == "lafan" else None,
                                 scene="flat", seed=seed, pool_size=len(matches)))
    return selected


def extract(root, out, rows):
    out.mkdir(parents=True, exist_ok=True)
    by_archive = defaultdict(dict)
    for r in rows:
        by_archive[r["archive"]][r["member"]] = r

    def save(row, raw):
        path = out / (row["id"] + Path(row["member"]).suffix)
        if path.exists() and digest(path.read_bytes()) != digest(raw):
            raise FileExistsError(f"conflicting sample {path}")
        path.write_bytes(raw)
        row.update(sha256=digest(raw), path=path.name)

    for key, wanted in by_archive.items():
        path = archive(root, key)
        print(f"Reading {len(wanted)} clips in {path.name}", flush=True)
        if key == "lafan":
            with zipfile.ZipFile(path) as z:
                for name, row in wanted.items():
                    save(row, z.read(name))
        else:
            with tarfile.open(path, mode="r|*") as tf:
                for m in tf:
                    if m.isfile() and m.name in wanted:
                        save(wanted.pop(m.name), tf.extractfile(m).read())
                        if not wanted:
                            break
            if wanted:
                raise ValueError(f"{key}: missing {list(wanted)}")
    if len(set(r["sha256"] for r in rows)) != len(rows):
        raise ValueError("identical recordings in manifest")
    payload = json.dumps(rows, indent=2, sort_keys=True) + "\n"
    target = out / "manifest.json"
    if target.exists() and target.read_text() != payload:
        raise FileExistsError("choose a new output directory for a different split")
    target.write_text(payload)
    print(len(rows), digest(payload.encode()), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset_root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261219)
    args = p.parse_args()
    keys = sorted({k for group in POOLS.values() for k, _ in group})
    index = {k: members(args.dataset_root, k) for k in keys}
    extract(args.dataset_root, args.out, select(index, args.seed))


if __name__ == "__main__":
    main()
