"""Record a G1 study before solving any test recording. Inspect only the human input and implementation."""
import argparse
import json
import platform
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
from quality_freeze import windows
from scale_sample import check_disjoint
from scipy.spatial.distance import cdist

from roto import _core
from roto.quality.files import dump, load
from roto.quality.source import file_hash, read
from roto.retarget.clip import versions
from roto.retarget.problem import REPO_ROOT
from roto.scale import decision, masked, matched, pipeline, reference, study, tables
from roto.scale.motion import COSTS


def nearest(target, old):
    """Nearest aligned or mirrored source-only window. Preserve the exact witnesses."""
    best = None
    for name, pair in old.items():
        for flip, y in enumerate(pair):
            matrix = cdist(target[0], y)
            i, j = np.unravel_index(matrix.argmin(), matrix.shape)
            item = float(matrix[i, j]), name, bool(flip), int(i), int(j)
            best = item if best is None else min(best, item)
    if best is None:
        raise ValueError("empty comparison history")
    return dict(zip(("rms_m", "other", "mirrored", "test_window", "other_window"), best))


def source_only(args, rows):
    r = study.robot()
    seen = {}
    for path in args.history:
        for x in load(path):
            if x["id"] in seen:
                raise ValueError("duplicate history ID")
            m = read(x, path.parent, r, rig=args.rig, smplx=args.smplx, realtime_fps=pipeline.FPS)
            seen[x["id"]] = windows(m.joints, m.source.fps)
        print(json.dumps(dict(history=len(seen))), flush=True)
    test, comparisons = {}, {}
    for x in rows:
        m = read(x, args.manifest.parent, r, rig=args.rig, smplx=args.smplx, realtime_fps=pipeline.FPS)
        tag = x["id"]
        features = windows(m.joints, m.source.fps)
        comparisons[tag] = dict(history=nearest(features, seen), previous=nearest(features, test) if test else None,
                                dataset=x["dataset"], frames=len(m.time), raw_fps=m.meta["raw_fps"],
                                duration_s=m.time[-1], source=x["sha256"], group=x.get("group"))
        test[tag] = features
    return comparisons


def freeze(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = study.records(args)
    history = [r for path in args.history for r in load(path)]
    check_disjoint(history, rows)
    provenance = versions(study.robot())
    if provenance["git_dirty"] or not provenance["git_commit"]:
        raise RuntimeError("use a clean source revision for the recorded split")
    assets = pipeline.verify_sources(args, rows)
    files = [p for p in (REPO_ROOT/"src"/"roto").rglob("*.py")]
    files += [Path(__file__).resolve(), *(REPO_ROOT/"archive/scripts"/p for p in (
        "scale_sample.py", "quality_sample.py", "quality_freeze.py", "scale_replacements.py"))]
    source_hashes = {str(f.relative_to(REPO_ROOT)): file_hash(f) for f in sorted(files)}
    if args.cohorts:
        cohorts = load(args.cohorts)
        tables.subsets(rows, cohorts)
    tag = pipeline.PROFILE
    comparisons = source_only(args, rows)
    threshold = .012
    flagged = [key for key, v in comparisons.items() if v["history"]["rms_m"] < threshold]
    report = dict(version=provenance, implementation=source_hashes, core_sha256=file_hash(Path(_core.__file__)),
                  python=platform.python_version(), platform=platform.platform(),
                  packages={n: version(n) for n in ("numpy", "scipy", "mujoco-core", "clarabel")},
                  source_models=assets, split=args.split, manifest_sha256=file_hash(args.manifest),
                  history_sha256=[file_hash(m) for m in args.history], history_count=len(history),
                  counts=Counter(x["dataset"] for x in rows), nearest=comparisons, flags=flagged,
                  window_seconds=1.2, stride_seconds=.2, rms_limit_m=threshold, fps=pipeline.FPS,
                  profile=tag, cost=asdict(COSTS[tag]), reference=asdict(reference.Settings()),
                  variants={s: asdict(COSTS[s]) for s in args.extra}, trigger_candidates=pipeline.RETRIES,
                  controls=pipeline.CONTROLS, max_iterations=30, extra_iterations=16,
                  regular=asdict(pipeline.REGULAR), dense=asdict(pipeline.DENSE), selection=decision.SCALES,
                  pairing="team/hierarchy", slack_mm=matched.SLACK_MM, bootstrap_seed=197703, iterations=10000)
    if args.cohorts:
        report.update(cohorts=cohorts, cohorts_sha256=file_hash(args.cohorts))
    report.update(masked_order_sha256=study.fingerprint(masked.ordering(rows)), masked_seed=197703)
    if versions(study.robot()) != provenance:
        raise RuntimeError("implementation changed during source verification")
    dump(args.out, report)
    print(json.dumps(dict(revision=provenance["git_commit"], profile=tag, counts=report["counts"],
                          frames=sum(x["frames"] for x in comparisons.values()), sha256=file_hash(args.out),
                          minimum_m=min(x["history"]["rms_m"] for x in comparisons.values()), flags=flagged)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--split", default="test")
    p.add_argument("--history", nargs="+", required=True, type=Path)
    p.add_argument("--rig", type=Path)
    p.add_argument("--smplx", type=Path)
    p.add_argument("--cohorts", type=Path, help="optional JSON mapping from each ID to a prespecified group")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extra", nargs="+", default=["position", pipeline.PROFILE+"-no-soft"], choices=COSTS)
    p.set_defaults(ids=None)
    freeze(p.parse_args())


if __name__ == "__main__":
    main()
