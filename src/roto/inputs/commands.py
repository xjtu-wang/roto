"""Read-only discovery, validation and diagnostic reports before any robot optimisation."""
import argparse
import json
import os
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from ..quality.files import clean
from ..quality.replay import source_soles
from ..quality.source import JOINTS, file_hash, read
from ..scale import pipeline, study
from ..scale.targets import construct
from .bvh import header
from .config import FAMILIES, STANDARD, load_config

INPUT_ERRORS = (ValueError, OSError, BadZipFile, EOFError, KeyError, IndexError, TypeError, OverflowError)


def layout(path, names_key="joint_names"):
    if path.suffix.lower() == ".bvh":
        with path.open(encoding="utf-8-sig") as f:
            names, parents, offsets, channels, n, step = header(f)
        return dict(format="bvh", frames=n, header_fps=1./step, joint_names=names, parents=parents,
                    offsets=offsets, channels=channels)
    if path.suffix.lower() != ".npz":
        raise ValueError("inspect accepts BVH or NPZ. Export other formats with roto.inputs.save_motion")
    fields = {}
    result = dict(format="npz", fields=fields)
    with ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".npy"):
                continue
            with z.open(name) as f:
                version = np.lib.format.read_magic(f)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(f)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(f)
                else:
                    fields[name[:-4]] = {"npy_version": version}
                    continue
            key = name[:-4]
            if key in fields:
                raise ValueError(f"duplicate array {key!r}")
            fields[key] = dict(shape=shape, dtype=str(dtype), object_array=dtype.hasobject)
            if (not dtype.hasobject and z.getinfo(name).file_size <= 65536 and dtype.kind in "fiubUS"
                    and key in (names_key, "parents", "motion_version", "fps", "mocap_frame_rate")):
                with z.open(name) as f:
                    a = np.lib.format.read_array(f, allow_pickle=False)
                    result["joint_names" if key == names_key else key] = (
                        np.strings.decode(a, "utf-8").tolist() if a.dtype.kind == "S" else a.tolist())
    return result


def inspect(argv):
    p = argparse.ArgumentParser(prog="roto inspect", allow_abbrev=False,
                                description="Inspect a BVH header or NPZ fields without solving.")
    p.add_argument("source", type=Path)
    p.add_argument("--names", help="NPZ field to list as joint names (default joint_names)")
    p.add_argument("--template", type=Path, help="create a JSON adapter draft without guessing axes or units")
    args = p.parse_args(argv)
    info = layout(args.source, args.names or "joint_names")
    if args.names and (info["format"] != "npz" or "joint_names" not in info):
        p.error("--names requires a small, non-object NPZ field")
    if args.template:
        if args.template.suffix.lower() != ".json":
            p.error("the generated draft uses a .json extension")
        config = dict(version=1, format=info["format"], units="<m|cm|mm>", axes=["?", "?", "?"],
                      binding="<world|rest|lafan>")
        if info["format"] == "npz":
            config.update(rotation=STANDARD["rotation"], fields=dict(positions="positions", rotations="rotations"))
            if args.names:
                config["fields"]["joint_names"] = args.names
        names = info.get("joint_names", [])
        config["joints"] = {k: k if isinstance(names, list) and k in names else f"<{k}>" for k in JOINTS}
        with args.template.open("x") as f:
            json.dump(config, f, indent=2)
            f.write("\n")
        info["draft"] = str(args.template)
    print(json.dumps(clean(info), ensure_ascii=False, indent=2, allow_nan=False))


def manifest(argv):
    """Index one family of recordings without reading a pickle or writing to the source files."""
    from ..g1.retarget import RESERVED

    p = argparse.ArgumentParser(prog="roto manifest", allow_abbrev=False,
                                description="Index a folder of recordings. Run 'roto check' on the result.")
    p.add_argument("root", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--dataset", choices=pipeline.DATASETS)
    group.add_argument("--config", type=Path)
    p.add_argument("--pattern", default="*", help="relative glob, e.g. '**/*.bvh' for subdirectories")
    p.add_argument("--split", default="test", choices=pipeline.SPLITS)
    p.add_argument("--output", type=Path, required=True, help="new manifest JSON")
    args = p.parse_args(argv)
    root, dest = args.root, args.output
    if not root.is_dir() or dest.suffix.lower() != ".json":
        p.error("provide an input directory and an --output .json file")
    if not args.pattern or Path(args.pattern).is_absolute() or ".." in Path(args.pattern).parts:
        p.error("--pattern must be relative to the input folder")
    excluded = set()
    if args.config:
        config, _ = load_config(args.config)
        fmt = config["format"]
        base = args.config.resolve().parent
        if "file" in config.get("skeleton", {}):
            excluded.add((base/config["skeleton"]["file"]).resolve())
        if fmt in FAMILIES:
            for gender in ("MALE", "FEMALE", "NEUTRAL"):
                excluded.add((base/config["model"].replace("{gender}", gender)).resolve())
    else:
        fmt = "bvh" if args.dataset in ("lafan", "boneseed") else "npz"
    suffix = ".bvh" if fmt == "bvh" else ".npz"
    records = []
    ids = set()
    for path in sorted(root.glob(args.pattern)):
        if path.suffix.lower() != suffix or not path.is_file() or path.resolve() in excluded:
            continue
        # Keep identifiers deterministic, including for repeated basenames in separate subjects.
        clip = "--".join(path.relative_to(root).with_suffix("").parts)
        if clip in ids or clip in RESERVED or clip in ("", ".", "..") or len(os.fsencode(clip)) > 200:
            p.error(f"ambiguous, reserved or overlong clip ID {clip!r}, rename it or write a custom manifest")
        ids.add(clip)
        row = dict(id=clip, path=os.path.relpath(path.resolve(), dest.parent.resolve()),
                   dataset=args.dataset or "custom", split=args.split, sha256=file_hash(path), scene="flat")
        if args.config:
            row["config"] = os.path.relpath(args.config.resolve(), dest.parent.resolve())
        records.append(row)
    if not records:
        p.error(f"no matching {suffix} recordings")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(json.dumps(dict(manifest=str(dest), recordings=len(records), split=args.split)))


def check_one(args, record):
    robot = study.robot()
    assets = pipeline.verify_sources(args, [record])
    motion = read(record, args.manifest.parent, robot, rig=args.rig, smplx=args.smplx, realtime_fps=pipeline.FPS)
    if len(motion.time) < 4:
        raise ValueError("need at least four output samples")
    plan = construct(motion, robot)["r3"]
    soles = source_soles(motion, robot)
    if not all(np.isfinite(x).all() for x in (motion.frames, motion.source.targets, motion.source.normal_targets,
                                               plan.xyz, plan.rot, soles)):
        raise ValueError("motion or mapped targets contain non-finite values")
    meta = motion.meta
    adapter = meta.get("adapter")
    if adapter is not None:
        if any(adapter.get(k) != v for k, v in assets["adapters"][record["id"]].items()):
            raise ValueError("input fingerprint changed while reading")
        warnings = adapter["checks"]["warnings"]
    else:
        warnings = [] if meta["floor"]["n_stance_frames"] else ["unknown floor"]
    return dict(dataset=record["dataset"], sha256=record["sha256"], adapter=adapter, binding=meta["binding"],
                rig_sha256=meta.get("rig_sha256"), model_sha256=meta.get("model_sha256"),
                original_frames=[meta["start"], meta["stop"]], raw_fps=meta["raw_fps"],
                clock="timestamps" if "timestamps_s" in meta else "fps", seconds=motion.time[-1],
                original_seconds=motion.source_time[[0, -1]], frames=len(motion.time), fps=motion.source.fps,
                floor=meta["floor"], sole_min_m=soles[..., 2].min(), human_leg_m=plan.info["human_leg_m"],
                r3_scale=plan.info["scale"], reach_low=plan.info["clamped_low"], reach_high=plan.info["clamped_high"],
                warnings=warnings)


def check(argv):
    from ..g1.retarget import RESERVED

    p = argparse.ArgumentParser(prog="roto check", allow_abbrev=False,
                                description="Check recording bytes, skeleton, clock and R3 targets without solving.")
    pipeline.add_inputs(p, check=True)
    p.add_argument("--report", type=Path, help="also save a new JSON report")
    p.add_argument("--strict", action="store_true", help="return a nonzero status for input warnings too")
    args, records = pipeline.parse_inputs(p, argv)
    rows = []
    for record in records:
        try:
            if record["id"] in RESERVED:
                raise ValueError("recording ID conflicts with an output name")
            info = check_one(args, record)
            rows.append(dict(id=record["id"], ok=not (args.strict and info["warnings"]), **info))
        except INPUT_ERRORS as exc:
            rows.append(dict(id=record["id"], ok=False, error=str(exc)))
    passed = sum(row["ok"] for row in rows)
    report = dict(source_sha256=file_hash(args.source), total=len(rows), valid=passed, records=rows)
    serialized = json.dumps(clean(report), indent=2, ensure_ascii=False, allow_nan=False)
    if args.report:
        with args.report.open("x") as f:
            f.write(serialized+"\n")
    print(serialized)
    if passed != len(rows):
        raise SystemExit(2)
