"""Re-read retained exports, bind them to the frozen experiment, and assemble a local, kinematic-only library."""
import argparse
import json
import os
import shutil
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..retarget.clip import versions, write_npz
from .accept import guard
from .audit import fingerprint, geometry
from .evidence import Policy
from .files import dump, load
from .source import Motion, file_hash
from .verify import Verifier


def checked(path, digest):
    if file_hash(path) != digest:
        raise ValueError(f"hash mismatch at {path}")
    return path


def lock_policy(audit, frozen=None):
    policy = load(audit / "policy.json")
    cfg = Policy(**policy["policy"])
    if policy != fingerprint(cfg):
        raise ValueError("the current replay implementation differs from the audit")
    if frozen is not None:
        if policy != frozen["policy"]:
            raise ValueError("the frozen and evaluated policies differ")
        for name, sha in frozen["rules"].items():
            checked(Path(__file__).with_name(name + ".py"), sha)
    return cfg


def check_record(verifier, export, expected):
    """A saved report, solver QA, or a status in a candidate's metadata cannot authorize admission."""
    record = verifier.check(checked(export, expected["export_sha256"]))
    if any(expected[k] != v for k, v in record.items()):
        raise ValueError(f"independent replay disagrees with {export}")
    return record


def admitted(original, retained, dense, fallback):
    if fallback or not retained["source_floor_known"]:
        return False
    if retained["status"] != "pass" or dense["status"] != "pass":
        return False
    if original["status"] == "unresolved" or any(e["kind"] == "branch" for e in original["events"]):
        return False  # Diagnosis and confirmation of branch changes require a separate review.
    return not guard(original, retained)


def check_history(first, folder, selection):
    """Verify accepted parents and frozen poses, including the final handoff to best.npz."""
    parent = first
    for step in selection["attempts"]:
        if not step["accepted"]:
            continue
        child = checked(folder / step["file"], step["sha256"])
        lo, hi = step["first"], step["last"]
        with np.load(parent, allow_pickle=False) as a, np.load(child, allow_pickle=False) as b:
            before, after, info = a["qpos"], b["qpos"], json.loads(str(b["info"]))
        if (info["parent_sha256"] != file_hash(parent) or not 0 <= lo <= hi < len(after)
                or info["window"] != [lo, hi] or not np.array_equal(before[:lo], after[:lo])
                or not np.array_equal(before[hi + 1:], after[hi + 1:])):
            raise ValueError(f"parent or exterior changed for {child}")
        parent = child
    if parent.name != selection["retained"]:
        raise ValueError("retained export differs from the last accepted candidate")
    checked(parent, selection["final_hash"])


def inspect_clip(job):
    name, src, cfg, opts, freeze = job
    out = opts.out / "checks" / name
    try:
        run, audit, repair = opts.runs / name, opts.audit / name, opts.repairs / name
        initial = freeze["start"]
        original = load(audit / (initial + ".json"))
        solved = load(run / "solve.json")
        if solved["versions"]["assets"] != freeze["versions"]["assets"]:
            raise ValueError("solver used different assets")
        if solved["versions"]["git_dirty"] or solved["versions"]["git_commit"] != freeze["versions"]["git_commit"]:
            raise ValueError("solver revision differs from the frozen one")
        if not solved.get("baseline_check", {}).get("exact"):
            raise ValueError("missing exact upstream reference check")
        human = checked(opts.inputs / name / "human.npz", src["human"])
        if src["human"] != original["input_sha256"] or src["human"] != solved["input_sha256"]:
            raise ValueError("mismatched human source")
        if original["fallback"] or solved["methods"][initial]["fallback"]:
            return dict(id=name, status="unresolved", reason="fallback", admitted=False)
        geo, motion = geometry(), Motion.load(human)
        if versions(geo.robot)["assets"] != freeze["versions"]["assets"]:
            raise ValueError("robot assets have changed")
        if motion.meta["record"]["id"] != name or motion.meta["record"]["sha256"] != src["source"]:
            raise ValueError("different source recording")
        v = Verifier(geo.robot, motion, cfg, geo)
        first = run / (initial + ".npz")
        checked(first, solved["files"][first.name])
        current = check_record(v, first, original)
        selected = first
        arms = {}
        count = freeze["promotion_substeps"]
        strict = replace(cfg, min_substeps=count, max_substeps=count)
        dense_verifier = Verifier(geo.robot, motion, strict, geo)
        if original["events"]:
            config = load(repair / "config.json")
            if (config["start"] != initial or config["mode"] != "paired" or config["budget_s"] != freeze["budget_s"]
                    or config["versions"] != freeze["versions"] or config["source"] != src["human"]
                    or config["original"] != original["export_sha256"] or config["policy"] != cfg.fingerprint):
                raise ValueError("mismatched repair experiment")
            checked(repair / "original.npz", original["export_sha256"])
            for arm in ("continue", "targeted"):
                folder = repair / arm
                selection = load(folder / "attempts.json")
                candidate = checked(folder / "best.npz", selection["final_hash"])
                if selection["clip"] != name or selection["mode"] != arm or selection["budget_s"] != freeze["budget_s"]:
                    raise ValueError("incorrect time budget, repair arm or recording")
                check_history(first, folder, selection)
                current = check_record(v, candidate, load(folder / "best.json"))
                if guard(original, current) or current["status"] != selection["status"]:
                    raise ValueError("retained solution failed its original guard")
                trace = out / (arm + ".npz")
                write_npz(trace, **v.traces)
                current.update(input_sha256=src["human"], trace_sha256=file_hash(trace), fallback=False)
                dump(trace.with_suffix(".json"), current)
                arms[arm] = current["export_sha256"]
                if arm == "targeted":
                    selected = candidate
                elif current["export_sha256"] != original["export_sha256"]:
                    dump(out / "dense-continue.json", dense_verifier.check(candidate))
        dense = dense_verifier.check(selected)
        dump(out / "dense.json", dense)
        ok = admitted(original, current, dense, original["fallback"])
        record = dict(id=name, status=current["status"], dense_status=dense["status"], admitted=ok, arms=arms,
                      selected_sha256=current["export_sha256"], selected="targeted" if arms else initial,
                      dense_ground_mm=dense["metrics"]["ground_max_mm"], dense_self_mm=dense["metrics"]["self_max_mm"],
                      input_sha256=src["human"])
        if ok:
            dst = opts.out / "library" / (name + ".npz")
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(f".tmp{os.getpid()}")
            shutil.copyfile(selected, tmp)
            checked(tmp, current["export_sha256"]).replace(dst)
        return record
    except Exception:
        return dict(id=name, status="error", admitted=False, error=traceback.format_exc())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("inputs", "runs", "audit", "repairs", "freeze"):
        p.add_argument(field, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--manifest", type=Path, help="select one manifest when multiple panels use the same split")
    p.add_argument("--split", choices=("dev", "blind", "probe"), required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    freeze = load(args.freeze)
    if freeze["flags"] or args.workers < 1:
        p.error("resolve source overlaps and provide a positive worker count")
    cfg = lock_policy(args.audit, freeze)
    names = {k: v for k, v in freeze["records"].items() if v["split"] == args.split}
    if args.manifest:
        if file_hash(args.manifest) not in freeze["manifests"]:
            p.error("manifest not in the frozen split")
        names = {r["id"]: names[r["id"]] for r in load(args.manifest) if r["split"] == args.split}
    if not names or args.out.exists():
        p.error("need a non-empty split and a fresh output folder")
    args.out.mkdir(parents=True)
    jobs = [(n, r, cfg, args, freeze) for n, r in names.items()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(inspect_clip, jobs))
    errors = [r for r in rows if r["status"] == "error"]
    total = sum(r["admitted"] for r in rows)
    dump(args.out / "index.json", dict(freeze=file_hash(args.freeze), split=args.split, total=len(rows), admitted=total,
         policy=cfg.fingerprint, promotion_substeps=freeze["promotion_substeps"], clips=rows))
    print(json.dumps(dict(total=len(rows), admitted=total, errors=len(errors))))
    if errors:
        raise SystemExit(errors[0]["error"])


if __name__ == "__main__":
    main()
