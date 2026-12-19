"""Independent forearm projection check. Uses continuous segments, including their end constraints."""
import os
from pathlib import Path

import numpy as np

from .. import kin
from ..quality.evidence import Evidence, Policy, chest_axes
from ..quality.files import dump, load
from ..quality.replay import read_export
from ..quality.source import file_hash
from ..retarget.clip import versions
from .local import body_poses
from .review import pairs
from .study import input_motion, parser, records, robot
from .tables import csv_file
from .targets import SCALES


def _cross(x, y):
    return x[..., 0]*y[..., 1]-x[..., 1]*y[..., 0]


def _project(d, v):
    return np.clip(np.sum(d*v, axis=1)/np.maximum(1.e-20, np.sum(v*v, axis=1)), 0., 1.)


def closest(a, b, c, d):
    """A-B and C-D in chest XYZ. Return YZ distance, signed X depth and interior crossing margin in metres.

    For a disjoint pair at least one nearest point is an endpoint. An intersection inside the two finite
    segments supplies the fifth candidate. A parallel or collapsed segment has no strict interior crossing.
    """
    u, v = (b-a)[:, 1:], (d-c)[:, 1:]
    w = (c-a)[:, 1:]
    det = _cross(u, v)
    nonparallel = np.abs(det) > 1.e-12
    denom = np.where(nonparallel, det, 1.)
    x, y = _cross(w, v)/denom, _cross(w, u)/denom
    inside = nonparallel & (x >= 0.) & (x <= 1.) & (y >= 0.) & (y <= 1.)
    zero, one = np.zeros(len(a)), np.ones(len(a))
    s = np.column_stack([zero, one, _project(w, u), _project(w+v, u), np.where(inside, x, 0.)])
    t = np.column_stack([_project(-w, v), _project(u-w, v), zero, one, np.where(inside, y, 0.)])
    delta = (a-c)[:, None] + s[..., None]*(b-a)[:, None] - t[..., None]*(d-c)[:, None]
    dist = np.linalg.norm(delta[:, :, 1:], axis=2)
    pick = np.argmin(dist, axis=1)
    row = np.arange(len(a))
    def straddle(vec, f, g):
        length = np.linalg.norm(vec, axis=1)
        h, k = _cross(vec, f), _cross(vec, g)
        return np.minimum(np.maximum(h, k), -np.minimum(h, k))/np.maximum(length, 1.e-12)
    margin = np.minimum(straddle(u, w, w+v), straddle(v, -w, u-w))
    return dist[row, pick], delta[row, pick, 0], margin


def project(points, *, human, lower=.12, upper=.95):
    """Measure the same forearm fractions on human joints, mapped anchors or G1 rigid body origins."""
    arms = points[:, 16:22] if human else points[:, 8:14]
    hip = points[:, 1:3] if human else points[:, 2:4]
    axes = chest_axes(arms[:, :2], hip.mean(1))
    if np.any(np.linalg.det(axes) < .99):
        raise ValueError("unobservable chest projection")
    elbow = arms[:, 2:4] @ axes
    segment = (arms[:, 4:6]-arms[:, 2:4]) @ axes
    a, c = (elbow+lower*segment).transpose(1, 0, 2)
    b, d = (elbow+upper*segment).transpose(1, 0, 2)
    return np.stack(closest(a, b, c, d), axis=1)*1.e3


def metrics(source, candidate, sign):
    s, c = source[:, 2], candidate[:, 2]
    hit, seen = s > 1.e-6, c > 1.e-6
    confident = s > 5.
    gap, signed = candidate[:, 0], candidate[:, 1]*sign
    def q(x, p=50):
        return float(np.percentile(x, p)) if len(x) else None
    return dict(n=len(s), positive=int(hit.sum()), negative=int((~hit).sum()), retained=int((hit & seen).sum()),
                strong=int(confident.sum()), strong_kept=int((confident & seen).sum()), added=int((~hit & seen).sum()),
                strong_both=int((confident & (c > 5.)).sum()), reversed=int(((s < -5.) & (c > 5.)).sum()),
                wrong=int((signed <= 0.).sum()), weak=int((signed <= 35.).sum()),
                ordered_kept=int((hit & seen & (signed > 0.)).sum()), gap95=q(gap, 95),
                at_source_gap50=q(gap[hit]), at_source_gap95=q(gap[hit], 95), at_source_margin50=q(c[hit]),
                at_source_margin05=q(c[hit], 5), worst_depth=float(signed.min()))


def coverage(source, candidate, mask):
    """Count all projected crossings, including brief ones outside confident depth-order windows."""
    x, y = source[:, 2], candidate[:, 2]
    positive, seen = x > 1.e-6, y > 1.e-6
    return dict(frames=len(x), sourceN=int(positive.sum()), retained=int((positive & seen).sum()),
                added=int((~positive & seen).sum()), strong=int((x > 5.).sum()),
                strong_both=int(((x > 5.) & (y > 5.)).sum()), reversed=int(((x < -5.) & (y > 5.)).sum()),
                outside_source=int((positive & ~mask).sum()), outside_added=int((~positive & seen & ~mask).sum()),
                outside_kept=int((positive & seen & ~mask).sum()))


def choose_samples(rows, limit):
    """One interval per parent recording, ranked only by source evidence. Negatives include near misses."""
    positive, negative = {}, {}
    for e in rows:
        group = positive if e["strong"] else negative
        if group is negative and e["positive"]:
            continue
        key = e["clip"]
        rank = (e["strong"], e["positive"], e["n"], -e["start"])
        if key not in group or rank > group[key][0]:
            group[key] = rank, e
    kept = []
    for group in (positive, negative):
        order = sorted(group, key=lambda k: (group[k][0], k), reverse=True)
        kept += [group[k][1] for k in order if group is positive or k not in positive][:limit]
    return kept


def make_manifest(args, selected):
    rows = {r["id"]: r for r in records(args)}
    result = []
    for e in selected:
        name = e["clip"]
        record = rows[name]
        meta = load(args.out / name / "input.json")
        span = round(6.*meta["raw_fps"])
        m = input_motion(args.out/name)
        first = int(m.meta["start"])
        last = int(m.meta["stop"])
        size = min(span, last-first)
        center = round(m.source_frame[(e["start"]+e["stop"])//2])
        start = max(first, min(center-size//2, last-size))
        path = os.path.relpath(args.manifest.parent/record["path"], args.dest)
        result.append(dict(record, path=path, id=name+"-arm", parent=name, start=start, count=size,
                           group="cross" if e["positive"] else "near"))
    return result


def run(args):
    r = robot()
    version = versions(r)
    if version["git_dirty"]:
        raise ValueError("use a clean checkout")
    model = kin.load_model(r.model_path)
    measures, frames, checked, full = [], [], [], []
    for record in records(args):
        name = record["id"]
        root = args.out/name
        meta = load(root/"input.json")
        if meta["input_record"] != record or meta["targets_sha256"] != file_hash(root/"targets.npz"):
            raise ValueError("unexpected input or clock")
        m = input_motion(root)
        spans = Evidence(m, r, Policy()).order
        checked.append(dict(clip=name, windows=len(spans), source=meta["human_sha256"]))
        mask = np.zeros(len(m.time), dtype=bool)
        for a, b, _ in spans:
            mask[a:b+1] = True
        ids = np.arange(len(m.time))
        traces = {"source": project(m.joints[ids], human=True)}
        if args.methods:
            with np.load(root/"targets.npz", allow_pickle=False) as z:
                for scale in SCALES:
                    traces["target/"+scale] = project(z[scale][ids], human=True)
            for scale, mode in pairs(args.methods, args.scales):
                folder = root/scale
                raw = folder/(mode+".npz")
                info = load(folder/(mode+".json"))
                if info["source_hash"] != meta["human_sha256"] or info["output_sha256"] != file_hash(raw):
                    raise ValueError("export or reference changed")
                q, _ = read_export(raw, model, m)
                traces[scale+"/"+mode] = project(body_poses(r, q[ids])[0], human=False)
        for key, values in traces.items():
            full.append(dict(clip=name, method=key, **coverage(traces["source"], values, mask)))
        for a, b, sign in spans:
            start = np.searchsorted(ids, a)
            span = slice(start, start+b-a+1)
            for key, values in traces.items():
                base = dict(clip=name, method=key, start=a, stop=b, sign=sign)
                measures.append(dict(**base, **metrics(traces["source"][span], values[span], sign)))
                for frame, (gap, depth, margin) in zip(ids[span], values[span]):
                    frames.append(dict(**base, frame=frame, gap_mm=gap, directed_depth_mm=sign*depth,
                                       margin_mm=margin, crossed=margin > 1.e-6))
    args.dest.mkdir(parents=True, exist_ok=False)
    if args.sample:
        selected = choose_samples(measures, args.sample)
        dump(args.dest/"manifest.json", make_manifest(args, selected))
    csv_file(args.dest/"windows.csv", measures)
    csv_file(args.dest/"frames.csv", frames)
    csv_file(args.dest/"coverage.csv", full)
    dump(args.dest/"report.json", dict(version=version, manifest=file_hash(args.manifest),
                                       recordings=checked, measures=measures, coverage=full))
    print(len(checked), "recordings,", sum(x["windows"] for x in checked), "windows,", len(measures), "rows")


def main():
    p = parser()
    p.add_argument("--methods", nargs="+")
    p.add_argument("--sample", type=int, help="source-only development selection, count per stratum")
    p.add_argument("--dest", type=Path, required=True)
    args = p.parse_args()
    if args.sample and (args.sample < 1 or args.methods or args.split not in ("dev", "probe")):
        p.error("choose a positive sample size on development inputs without methods")
    if args.dest.exists():
        p.error("provide a fresh destination")
    run(args)


if __name__ == "__main__":
    main()
