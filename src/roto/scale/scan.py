"""Full-rate local branch diagnostics, keeping rapid source motion as controls."""
from collections import Counter

import numpy as np

from ..quality.files import dump, load
from ..quality.source import file_hash
from ..retarget.clip import versions
from .local import inspect
from .review import pairs
from .study import execute, input_motion, parser, records, robot


def scan(record, args):
    tag = record["id"]
    root = args.out / tag
    if record != load(root / "input.json")["input_record"]:
        raise ValueError("invalid clip")
    m = input_motion(root)
    result = Counter()
    for scale, method in args.pairs:
        folder = root / scale
        pose = folder / f"{method}.npz"
        digest = file_hash(pose)
        file = folder / args.label / f"{method}.json"
        if file.exists():
            data = load(file)
            if (data["sha256"] != digest or data["version"] != args.version or data["clip"] != tag):
                raise FileExistsError(f"choose another label: {file}")
        else:
            with np.load(pose, allow_pickle=False) as z:
                q = z["qpos"].astype(float)
                if len(q) != len(m.time) or ("time" in z and not np.array_equal(m.time, z["time"])):
                    raise ValueError("different clocks")
            events = inspect(m, robot(), q)
            data = dict(clip=tag, version=args.version, sha256=digest, scale=scale, method=method, events=events)
            dump(file, data)
        result.update(e["reason"] for e in data["events"])
    return dict(clip=tag, counts=dict(result))


def main():
    p = parser()
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--label", default="local")
    args = p.parse_args()
    if not args.label.isidentifier():
        p.error("choose a single folder")
    args.pairs = pairs(args.methods, args.scales)
    args.version = versions(robot())
    if args.version["git_dirty"]:
        p.error("use a clean commit")
    execute(scan, [(r, args) for r in records(args)], args.workers)


if __name__ == "__main__":
    main()
