"""Freeze inputs once. Source recording hashes, frames and clocks are preserved in each human.npz."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..retarget import load_robot
from .source import Motion, file_hash, read


def prepare(manifest, out, split, rig, smplx):
    robot = load_robot("unitree_g1")
    records = json.loads(manifest.read_text())
    if len({r["id"] for r in records}) != len(records) or len({r["sha256"] for r in records}) != len(records):
        raise ValueError("duplicate clip or recording")
    for row in records:
        if row["split"] != split:
            continue
        name = row["id"]
        if not name or name in (".", "..") or Path(name).name != name:
            raise ValueError("invalid clip id")
        dest = out / name / "human.npz"
        m = read(row, manifest.parent, robot, rig=rig, smplx=smplx)
        if dest.exists():
            previous = Motion.load(dest)
            if (previous.meta != m.meta or not np.array_equal(previous.joints, m.joints)
                    or not np.array_equal(previous.source.targets, m.source.targets)
                    or not np.array_equal(previous.source.normal_targets, m.source.normal_targets)):
                raise FileExistsError(f"frozen input differs at {dest}")
        else:
            m.save(dest)
        residual = np.linalg.norm(m.joints[:, 7:9] - m.source.heel, axis=-1)
        print(json.dumps(dict(id=name, source=row["dataset"], frames=len(m.time), scale=m.meta["scale"],
                              seconds=m.time[-1], floor=m.meta["floor"], ankle_median_mm=1e3 * np.median(residual),
                              human_sha256=file_hash(dest))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rig", type=Path, help="Explicit SOMA rig for BONES-SEED")
    parser.add_argument("--smplx", type=Path, help="Folder of SMPLX_{GENDER}.npz")
    parser.add_argument("--split", required=True, choices=("dev", "probe", "blind"))
    args = parser.parse_args()
    prepare(**vars(args))


if __name__ == "__main__":
    main()
