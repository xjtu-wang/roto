"""Seal source, recording split and decision rules before examining any held-out retarget."""
import argparse
import json
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from roto import load_robot
from roto.quality.audit import fingerprint
from roto.quality.evidence import Policy
from roto.quality.files import dump, load
from roto.quality.source import Motion, file_hash
from roto.retarget.clip import versions
from roto.retarget.problem import REPO_ROOT

LIMBS = [1, 2, 4, 5, 7, 8, 10, 11, 16, 17, 18, 19, 20, 21]


def windows(joints, fps):
    """Overlapping 1.2 s windows in a pelvis-centred, yaw-aligned frame. Compare both handednesses."""
    length = min(len(joints), round(fps * 1.2))
    starts = np.unique(np.r_[np.arange(0, len(joints) - length + 1, max(1, round(.2 * fps))),
                             len(joints) - length])
    indices = starts[:, None] + np.rint(np.linspace(0, length - 1, 9)).astype(int)
    seq = joints[indices]
    y = seq[:, 0, 16, :2] - seq[:, 0, 17, :2]
    y /= np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1.e-9)
    x = np.column_stack((y[:, 1], -y[:, 0]))
    p = seq[:, :, LIMBS] - seq[:, :1, :1]
    p[..., :2] = p[..., :2] @ np.stack([x, y], axis=-1)[:, None]
    mirror = p[:, :, np.arange(len(LIMBS)) ^ 1] * [1., -1., 1.]
    # Euclidean distance on these features is RMS 3-D point error in metres.
    return tuple(f.reshape(len(f), -1) / np.sqrt(f.shape[1] * f.shape[2]) for f in (p, mirror))


def check_split(sources):
    seen, families, features, records = set(), {}, {}, {}
    for manifest, inputs in sources:
        for row in load(manifest):
            name = row["id"]
            family = (row.get("archive", row["dataset"]), row["action"].split("_subject")[0])
            side = row["split"] == "blind"
            if name in records or row["sha256"] in seen or families.get(family, side) != side:
                raise ValueError(f"duplicate recording or family at {name}")
            seen.add(row["sha256"])
            families[family] = side
            path = inputs / name / "human.npz"
            m = Motion.load(path)
            if m.meta["record"] != row or file_hash(manifest.parent / row["path"]) != row["sha256"]:
                raise ValueError(f"recording does not match {name}")
            features[name] = windows(m.joints, m.source.fps)
            records[name] = dict(split=row["split"], frames=len(m.time), source=row["sha256"],
                                 human=file_hash(path), group=row["group"], dataset=row["dataset"])
    held = [i for i, x in records.items() if x["split"] == "blind"]
    if not held or len(held) == len(records):
        raise ValueError("requires both held-out and development recordings")
    nearest = {}
    for target in held:
        d, left, right = min((float(cdist(features[target][0], f).min()), ref, bool(j))
                             for ref in features if ref not in held for j, f in enumerate(features[ref]))
        nearest[target] = dict(rms_m=d, other=left, mirror=right)
    return records, nearest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", nargs=2, type=Path, metavar=("MANIFEST", "INPUTS"), action="append", required=True)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=45.)
    p.add_argument("--start", choices=("v0", "v1a", "v1b"), default="v0")
    args = p.parse_args()
    provenance = versions(load_robot("unitree_g1"))
    if provenance["git_dirty"] is not False:
        raise RuntimeError("seal experiments in a clean checkout")
    policy = load(args.policy)
    if policy != fingerprint(Policy(**policy["policy"])):
        raise ValueError("policy and replay implementation mismatch")
    records, nearest = check_split(args.source)
    threshold = .012
    flagged = [n for n, x in nearest.items() if x["rms_m"] < threshold]
    modules = ("accept", "constraints", "refine", "repair", "run", "search", "selection", "files", "prepare")
    rules = {k: file_hash(REPO_ROOT / "src/roto/quality" / (k + ".py")) for k in modules}
    data = dict(manifests=[file_hash(m) for m, _ in args.source], records=records, nearest=nearest,
                flags=flagged, rms_limit_m=threshold, counts=Counter(x["split"] for x in records.values()),
                versions=provenance, policy=policy, rules=rules, start=args.start, budget_s=args.seconds,
                packages={n: version(n) for n in ("numpy", "scipy", "mujoco-core", "clarabel")},
                python=platform.python_version(), promotion_substeps=16)
    if args.out.exists() and load(args.out) != data:
        raise FileExistsError("a different split or experiment is already frozen")
    dump(args.out, data)
    print(json.dumps(dict(counts=data["counts"], minimum_m=min(s["rms_m"] for s in nearest.values()),
                          flags=flagged, sha256=file_hash(args.out))))
    if flagged:
        raise SystemExit("review potential split leakage before using the held-out set")


if __name__ == "__main__":
    main()
