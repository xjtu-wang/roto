"""Verify a finished G1 study and publish only the robot tracks and their indexes.

python -m roto.scale.package RUN DEST
Each Scale gets separate screened.zip and pending.zip archives, including empty cohorts.
Their adjacent CSV files also appear as index.csv inside the corresponding archive.
"""
import argparse
import csv
import hashlib
import io
import json
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo

import numpy as np

from .. import kin
from ..quality.files import clean, dump, load
from ..quality.replay import read_export
from ..quality.source import file_hash
from . import decision, pipeline, review, study
from .tables import read_record
from .targets import SCALES

GROUPS = ("screened", "pending")
ARRAYS = ("qpos", "qvel", "time", "source_frame", "fps", "stem", "joint_names")
COLUMNS = ("clip", "scale", "dataset", "group", "method", "file", "sha256", "export_sha256", "frames", "seconds",
           "retry", "changed", "primary_pass", "dense_checked", "review", "own_wrist_p95_mm", "own_ankle_p95_mm",
           "team_wrist_p95_mm", "team_ankle_p95_mm", "max_ground_mm", "max_self_mm", "dense_ground_mm", "dense_self_mm")


def _check(ok, where):
    if not ok:
        raise ValueError(f"inconsistent or damaged study: {where}")


def _match(data, where, **expected):
    for key, value in expected.items():
        _check(key in data and data[key] == clean(value), f"{where} / {key}")


def _settings(root):
    cfg = load(root/"settings.json")
    scales, controls, dense = cfg["scales"], cfg["controls"], cfg["dense"] is not None
    _check(scales and set(scales) <= set(SCALES) and len(scales) == len(set(scales)), "scales")
    _check(isinstance(controls, bool) and not cfg["input"]["version"]["git_dirty"], "unrecorded experiment")
    # Match the recorded cost and reference against each solver receipt below. New optional solver
    # fields must not alter an older, already-completed study's recorded settings.
    _match(cfg, "settings", profile=pipeline.PROFILE, policy=asdict(pipeline.REGULAR),
           dense=asdict(pipeline.DENSE) if dense else None,
           team_retries=pipeline.RETRIES, methods=pipeline.methods(scales, controls),
           refinement_iterations=16)
    _match(cfg["input"], "input settings", fps=pipeline.FPS, max_iter=30)
    manifest = root/cfg["manifest"]
    _check(file_hash(manifest) == cfg["manifest_sha256"], "manifest")
    records = study.records(SimpleNamespace(manifest=manifest, ids=cfg["ids"], split=cfg["split"]))
    _check([r["id"] for r in records] == cfg["ids"], "clip order")
    for record in records:
        _check(file_hash(manifest.parent/record["path"]) == record["sha256"], f"recording {record['id']}")
    return cfg, records


def _input(root, cfg, record):
    spec = load(root/"input.json")
    motion = study.input_motion(root)
    _match(spec, "input", stage="input", mapping="common", input_record=record, protocol=cfg["input"],
           targets_sha256=file_hash(root/"targets.npz"), frames=len(motion.time), duration_s=motion.time[-1],
           raw_fps=motion.meta["raw_fps"])
    _match(motion.meta, "source", record=record)
    _check(motion.source.fps == pipeline.FPS, "source clock")
    if record["dataset"] == "boneseed":
        _check(spec["rig_sha256"] == motion.meta["rig_sha256"] == cfg["input"]["rig"], "SOMA rig")
    elif record["dataset"] == "amass":
        model = cfg["input"]["models"][motion.meta["identity"].upper()]
        _check(spec["model_sha256"] == motion.meta["model_sha256"] == model, "SMPL-X model")
    with np.load(root/"targets.npz", allow_pickle=False) as z:
        _check(np.array_equal(z["time"], motion.time) and np.array_equal(z["source_frame"], motion.source_frame),
               "target clock")
    return motion, spec["human_sha256"]


def _review(folder, method, cfg, record, motion, source, digest, model_hash, *, dense=False):
    policy = pipeline.DENSE if dense else pipeline.REGULAR
    name = folder/("dense" if dense else "review")/method
    result = load(name.with_suffix(".json"))
    data = name.with_suffix(".npz")
    count = review.branch_counts(result)
    issues = Counter(e["kind"] for e in result["events"] if e["kind"] != "endpoint")
    if not result["source_floor_known"]:
        issues["floor_unknown"] += 1
    if count["world"]:
        issues["branch"] = count["world"]
    _match(result, name, version=cfg["input"]["version"], clip=record["id"], scale=folder.name, method=method,
           dataset=record["dataset"], split=record["split"], group=record["group"], settings=asdict(policy),
           policy=policy.fingerprint, source_hash=source, model_sha256=model_hash, export_sha256=digest,
           trace_sha256=file_hash(data), frames=len(motion.time), duration_s=motion.time[-1],
           branch_counts=count, issues=dict(issues), quality_pass=not issues)
    with np.load(data, allow_pickle=False) as z:
        _check(np.array_equal(z["time"], motion.time) and np.array_equal(z["source_frame"], motion.source_frame), name)
        samples = z["samples"]
        n = len(motion.time)
        _check(np.all(np.diff(samples) > 0.) and np.array_equal(samples[samples % 1 == 0], np.arange(n)), name)
        if dense:
            _check(np.array_equal(samples, np.arange(16*(n-1)+1)/16.), f"dense samples for {name}")
        ground, collision = z["ground"], z["collision"]
        _check(ground.shape == collision.shape == samples.shape, name)
        _match(result["metrics"], name, interpolated_checks=len(samples)-n,
               ground_max_mm=max(0., float(ground.max())), self_max_mm=max(0., float(collision.max())))
    return result


def _check_seed(folder, method, meta, cfg):
    seed, side = ("firm" if method == pipeline.RETRIES[0] else "hierarchy"), folder.name
    cross = method == pipeline.RETRIES[1]
    start = folder.parent/("r3" if cross else side)
    seed_meta = load(start/(seed+".json"))
    digest = file_hash(start/(seed+".npz"))
    _match(seed_meta, start/seed, method=seed, scale=start.name, input_record=meta["input_record"],
           source_hash=meta["source_hash"], version=meta["version"], output_sha256=digest)
    _match(meta, folder/method, seed=seed, seed_scale=start.name, initial_sha256=digest, config=cfg["cost"],
           max_iter=cfg["refinement_iterations"], trace_sha256=file_hash(folder/(method+"-stages.npz")))
    if seed == "hierarchy":
        _match(seed_meta, start/seed, config=cfg["reference"], initial_sha256=file_hash(start/"hierarchy-start.npz"))
    if cross:
        _match(meta, folder/method, seed_parts="arms", local_initial_sha256=file_hash(folder/"hierarchy.npz"))


def _verify_scale(run, cfg, record, scale, motion, source, model, model_hash):
    folder = run/record["id"]/scale
    final = pipeline.final_name(scale)
    dense = cfg["dense"] is not None

    def inspect(method):
        file = folder/(method+".npz")
        meta = load(folder/(method+".json"))
        digest = file_hash(file)
        _match(meta, file, version=cfg["input"]["version"], input_record=record, source_hash=source,
               method=method, scale=scale, output_sha256=digest)
        if method in (pipeline.PRIMARY, *pipeline.RETRIES):
            _check_seed(folder, method, meta, cfg)
        report = _review(folder, method, cfg, record, motion, source, digest, model_hash)
        row, _, audit = read_record(run, record, scale, method, "review", "checked")
        checked = folder/"checked"/(method+".json")
        _match(audit, checked, version=cfg["input"]["version"], source=digest)
        if dense and method in (final, "hierarchy"):
            _review(folder, method, cfg, record, motion, source, digest, model_hash, dense=True)
        return decision.enrich(row, report, audit, checked)

    primary = inspect(pipeline.PRIMARY)
    if cfg["controls"]:
        for control in pipeline.CONTROLS:
            inspect(control)
    if scale == "team":
        retry = decision.needs_retry(primary)
        candidates = [inspect(name) for name in pipeline.RETRIES] if retry else []
        chosen, history = decision.choose(primary, candidates)
        seen = [primary, *candidates]
        outputs = {r["method"]: r["exported"] for r in seen}
        selection = folder/"selected.json"
        _match(load(selection), selection, trigger=retry, primary=pipeline.PRIMARY, declared=pipeline.RETRIES,
               selected=chosen, history=history, inspected=outputs, audits={r["method"]: r["audit_hash"] for r in seen},
               output_sha256=outputs[chosen], changed=outputs[chosen] != primary["exported"])
        inspect(final)
    file = folder/(final+".npz")
    read_export(file, model, motion)
    return pipeline.index_record(record, scale, SimpleNamespace(out=run, dense=dense))


def verify(run):
    """Read-only provenance, metric, routing and split checks. Never re-solve or modify RUN."""
    run = Path(run)
    cfg, records = _settings(run)
    robot = study.robot()
    model, model_hash = kin.load_model(robot.model_path), file_hash(robot.model_path)
    groups = {group: [] for group in GROUPS}
    for record in records:
        motion, source = _input(run/record["id"], cfg, record)
        for scale in cfg["scales"]:
            row = _verify_scale(run, cfg, record, scale, motion, source, model, model_hash)
            groups["pending" if row["review"] else "screened"].append(row)
    for group, rows in groups.items():
        _check(rows == load(run/(group+".json")), group+" index")
    return cfg, groups


def _robot(row, source):
    """Allowlist replay arrays. The original solver info can contain recording paths and human metadata."""
    _check(hashlib.sha256(source).hexdigest() == row["sha256"], "export changed during packaging")
    with np.load(io.BytesIO(source), allow_pickle=False) as z:
        arrays = {k: z[k] for k in ARRAYS}
    metadata = {k: row[k] for k in ("clip", "scale", "method", "retry", "changed")}
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays, info=json.dumps(metadata, ensure_ascii=False))
    return stream.getvalue()


def _check_archive(run, file, rows, csv_bytes):
    with ZipFile(file) as archive:
        _check(archive.namelist() == [*[r["file"] for r in rows], "index.csv"], file)
        _check(archive.read("index.csv") == csv_bytes, file)
        for row in rows:
            blob = archive.read(row["file"])
            _check(hashlib.sha256(blob).hexdigest() == row["sha256"], row["file"])
            source = run/row["clip"]/row["scale"]/(pipeline.final_name(row["scale"])+".npz")
            _check(file_hash(source) == row["export_sha256"], source)
            with np.load(io.BytesIO(blob), allow_pickle=False) as new, np.load(source, allow_pickle=False) as old:
                _check(set(new.files) == {*ARRAYS, "info"}, row["file"])
                for key in ARRAYS:
                    x, y = new[key], old[key]
                    _check(x.dtype == y.dtype and np.array_equal(x, y), f"{row['clip']} / {key}")


def _bundle(run, folder, group, entries, dense):
    path, table = folder/(group+".zip"), folder/(group+".csv")
    rows = []
    with ZipFile(path, "x") as archive:
        for i, entry in enumerate(entries, 1):
            blob = _robot(entry, (run/entry["file"]).read_bytes())
            # Numeric members avoid using arbitrary recording identifiers as extracted file paths.
            name = f"trajectories/{i:06d}.npz"
            archive.writestr(ZipInfo(name), blob)
            row = {k: entry[k] for k in COLUMNS if k in entry}
            row.update(group=group, dense_checked=dense, file=name, sha256=hashlib.sha256(blob).hexdigest(),
                       export_sha256=entry["sha256"], review=json.dumps(entry["review"], sort_keys=True))
            rows.append(row)
        with table.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        csv_bytes = table.read_bytes()
        archive.writestr(ZipInfo("index.csv"), csv_bytes)
    _check_archive(run, path, rows, csv_bytes)
    return dict(count=len(rows), frames=sum(r["frames"] for r in rows), zip_sha256=file_hash(path),
                csv_sha256=file_hash(table))


def _files(folder):
    return {str(path.relative_to(folder)): file_hash(path) for path in folder.rglob("*") if path.is_file()}


def package(run, dest):
    """Publish only a fully checked directory. Repeating a run never overwrites changed files."""
    run, dest = Path(run), Path(dest)
    cfg, groups = verify(run)
    dense = cfg["dense"] is not None
    index = dict(robot="unitree_g1", fps=pipeline.FPS, revision=cfg["input"]["version"]["git_commit"],
                 profile=cfg["profile"], dense_checked=dense, settings_sha256=file_hash(run/"settings.json"),
                 manifest_sha256=cfg["manifest_sha256"], scales={})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".package-", dir=dest.parent) as temp:
        out = Path(temp)/"verified"
        for scale in cfg["scales"]:
            folder = out/scale
            folder.mkdir(parents=True)
            index["scales"][scale] = {
                group: _bundle(run, folder, group, [e for e in rows if e["scale"] == scale], dense)
                for group, rows in groups.items()}
        dump(out/"index.json", index)
        if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
            if not (dest/"index.json").is_file() or _files(dest) != _files(out):
                raise FileExistsError(f"different or damaged package at {dest}")
        else:
            out.rename(dest)
    return index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args(argv)
    index = package(args.run, args.dest)
    print(json.dumps(dict(dest=str(args.dest), dense_checked=index["dense_checked"],
                          counts={s: {g: r["count"] for g, r in rows.items()}
                                  for s, rows in index["scales"].items()})))


if __name__ == "__main__":
    main()
