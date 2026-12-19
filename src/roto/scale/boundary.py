"""Compare paired endpoint errors at the edges and in the interior of recorded clips.

python -m roto.scale.boundary RUN DEST --methods team/posture team/edge [--ids clip1 clip2]
The first method is the baseline. All methods use one archived target, by default team.
A position uses the faster of the adjacent target intervals. A displacement uses its own interval.
The first and last positions and first and last intervals are the default boundaries.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..quality.files import dump, load
from ..quality.source import file_hash
from ..retarget.clip import write_npz
from .doccheck import TIPS, inputs
from .tables import csv_file
from .targets import KEYS, SCALES

SPEED_M_S = 1.
REGIONS = ("first", "last", "boundary", "interior", "all")
SPEEDS = ("all", "fast", "slow")
MEASURES = {"position_mm": "frame", "displacement_mm": "interval", "velocity_m_s": "interval",
            "speed_abs_m_s": "interval", "speed_bias_m_s": "interval"}


def _regions(size, width):
    region = np.zeros(size, dtype=np.int8)
    region[:width], region[-width:] = -1, 1
    return region


def measure(time, target, actual, *, edge_frames=1):
    """Return aligned errors, with methods on axis 0 and four left/right wrist/ankle origins on the last.

    Positions are world metres. An interval i connects i to i+1. The velocity error uses the
    full vector difference. Speed bias is the signed difference of magnitudes, actual minus target.
    """
    time, target, actual = (np.asarray(x, dtype=float) for x in (time, target, actual))
    if time.ndim != 1 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0.):
        raise ValueError("expected an increasing finite frame clock")
    n = len(time)
    if not isinstance(edge_frames, int) or edge_frames < 1 or edge_frames*2 > n-1:
        raise ValueError("first and last interval groups must be nonempty and disjoint")
    if (target.shape != (n, 4, 3) or actual.ndim != 4 or actual.shape[1:] != target.shape or not len(actual)
            or not np.isfinite(target).all() or not np.isfinite(actual).all()):
        raise ValueError("expected aligned finite world positions for two wrists and two ankles")
    dt = np.diff(time)[:, None]
    expected = np.diff(target, axis=0)
    measured = np.diff(actual, axis=1)
    speed = np.linalg.norm(expected, axis=-1)/dt
    frame_speed = np.maximum(np.vstack((speed[:1], speed)), np.vstack((speed, speed[-1:])))
    travel = np.linalg.norm(measured-expected, axis=-1)
    bias = np.linalg.norm(measured, axis=-1)/dt-speed
    return dict(frame_region=_regions(n, edge_frames), interval_region=_regions(n-1, edge_frames),
                frame_speed=frame_speed, interval_speed=speed,
                position_mm=1000.*np.linalg.norm(actual-target, axis=-1), displacement_mm=1000.*travel,
                velocity_m_s=travel/dt, speed_abs_m_s=np.abs(bias), speed_bias_m_s=bias)


def _archive(root, method, motion, spec, reference, goal, label):
    scale, tag = method.split("/")
    folder = root/scale
    meta = load(folder/(tag+".json"))
    report = load(folder/label/(tag+".json"))
    archive = folder/label/(tag+".npz")
    if (meta["input_record"] != spec["input_record"] or report["clip"] != root.name
            or any(z["source_hash"] != spec["human_sha256"] or z["scale"] != scale or z["method"] != tag
                   for z in (meta, report)) or report["export_sha256"] != meta["output_sha256"]
            or report["export_sha256"] != file_hash(folder/(tag+".npz"))
            or report["trace_sha256"] != file_hash(archive)):
        raise ValueError(f"review provenance mismatch for {root.name} {method}")
    with np.load(archive, allow_pickle=False) as z:
        if not np.array_equal(z["time"], motion.time) or not np.array_equal(z["source_frame"], motion.source_frame):
            raise ValueError("review clock mismatch")
        actual = z["actual"]
        if (actual.shape != goal.shape or z[reference].shape != goal.shape[:2]
                or not np.allclose(z[reference], 1000.*np.linalg.norm(actual-goal, axis=-1), atol=1.e-8, rtol=0.)):
            raise ValueError("review positions disagree with the chosen target")
    return actual, dict(trace_sha256=report["trace_sha256"], export_sha256=report["export_sha256"])


def _masks(data, clock, channels):
    region = data[clock+"_region"]
    speed = data[clock+"_speed"][:, channels]
    # Avoid classifying an exact 1 m/s trajectory differently after a world translation.
    fast = speed > SPEED_M_S+1.e-12
    regions = (region < 0, region > 0, region != 0, region == 0, np.ones(len(region), bool))
    for name, mask in zip(REGIONS, regions):
        for label, band in zip(SPEEDS, (True, fast, ~fast)):
            yield name, label, np.broadcast_to(mask[:, None] & band, speed.shape)


def _rows(data, methods, groups, **identity):
    """P95 differences compare two percentiles of identical sample sets. Keep empty bins explicit."""
    for part, channels in groups.items():
        for clock in ("frame", "interval"):
            keys = [k for k, c in MEASURES.items() if c == clock]
            for region, speed, mask in _masks(data, clock, channels):
                n = int(mask.sum())
                samples = np.flatnonzero(mask.any(axis=1))
                props = dict(**identity, part=part, region=region, speed=speed, n=n, baseline=methods[0])
                if n:
                    arrays = np.stack([data[key][:, :, channels][:, mask] for key in keys])
                    stats = (arrays.mean(2), np.percentile(arrays, 95, axis=2), arrays.max(2))
                    if "clip" in identity:
                        # Each recording group here is exactly one anatomical endpoint.
                        peak = samples[arrays.argmax(2)]
                for j, key in enumerate(keys):
                    for i, method in enumerate(methods[1:], 1):
                        row = dict(**props, method=method, measure=key)
                        for k, name in enumerate(("mean", "p95", "max")):
                            before, after = (stats[k][j, [0, i]] if n else (None, None))
                            row.update({"baseline_"+name: before, "candidate_"+name: after,
                                        "delta_"+name: after-before if n else None})
                        if "clip" in identity:
                            row.update(baseline_peak_frame=peak[j, 0] if n else None,
                                       candidate_peak_frame=peak[j, i] if n else None)
                        yield row


def _name(value):
    return value not in ("", ".", "..") and Path(value).name == value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--ids", nargs="+")
    p.add_argument("--reference", choices=SCALES, default="team")
    p.add_argument("--label", default="review")
    p.add_argument("--edge-frames", type=int, default=1)
    args = p.parse_args(argv)
    methods = args.methods
    ids = args.ids or sorted(f.parent.name for f in args.run.glob("*/input.json"))
    if args.dest.exists():
        p.error("use a fresh destination outside existing evidence")
    if not _name(args.label) or not ids or not all(map(_name, ids)) or len(set(ids)) != len(ids):
        p.error("expected distinct recording identifiers and a review label")
    if len(methods) < 2 or len(set(methods)) != len(methods):
        p.error("provide a baseline followed by distinct candidate methods")
    for name in methods:
        scale, _, tag = name.partition("/")
        if scale not in SCALES or not _name(tag):
            p.error("expected scale/method")
    source, samples = {}, {}
    for clip in ids:
        root = args.run/clip
        spec, motion, goals = inputs(root)
        target = goals[args.reference][:, KEYS]
        measured, evidence = zip(*[_archive(root, method, motion, spec, args.reference, target, args.label)
                                   for method in methods])
        data = measure(motion.time, target, measured, edge_frames=args.edge_frames)
        samples[clip] = dict(time=motion.time, source_frame=motion.source_frame, **data)
        source[clip] = dict(dataset=spec["input_record"]["dataset"], targets_sha256=spec["targets_sha256"],
                            human_sha256=spec["human_sha256"], methods=dict(zip(methods, evidence)))

    args.dest.mkdir(parents=True, exist_ok=False)
    endpoints = {name: slice(i, i+1) for i, name in enumerate(TIPS)}
    with (args.dest/"pairs.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = None
        for clip, data in samples.items():
            write_npz(args.dest/"samples"/(clip+".npz"), methods=np.asarray(methods), tips=np.asarray(TIPS), **data)
            for row in _rows(data, methods, endpoints, clip=clip, dataset=source[clip]["dataset"]):
                if writer is None:
                    writer = csv.DictWriter(f, list(row))
                    writer.writeheader()
                writer.writerow(row)
    # Concatenate completed measurements, never raw positions. No fake step joins separate recordings.
    pooled = {key: np.concatenate([d[key] for d in samples.values()], axis=int(key in MEASURES))
              for key in data if key not in ("time", "source_frame")}
    groups = dict(wrist=slice(0, 2), ankle=slice(2, 4))
    rows = list(_rows(pooled, methods, groups))
    csv_file(args.dest/"pooled.csv", rows)
    dump(args.dest/"summary.json", dict(reference=args.reference, label=args.label, edge_frames=args.edge_frames,
                                        fast_above_m_s=SPEED_M_S, baseline=methods[0], methods=methods,
                                        recordings=len(ids), sources=source, measures=MEASURES, pooled=rows,
                                        frame_speed="maximum speed of adjacent target intervals",
                                        frame_index="zero-based, interval peaks refer to the earlier frame",
                                        delta="candidate minus baseline, speed bias is signed actual minus target"))
    print(json.dumps(dict(recordings=len(ids), methods=methods, reference=args.reference, dest=str(args.dest))))


if __name__ == "__main__":
    main()
