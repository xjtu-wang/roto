"""Check whether pooled improvements hide worse paired recordings in individual data sources or leg sizes.

python -m roto.scale.strata REPORT/summary.json DEST --run RUN --baseline team/hierarchy --methods team/selected
Use the archived team leg mismatch for every candidate, including other scales. Each recording votes once.
The default absolute boundaries (20, 40 mm) define descriptive bins only and never gate solver acceptance.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..quality.files import clean, dump, load
from ..quality.source import file_hash
from . import matched
from .doccheck import inputs
from .tables import csv_file
from .targets import SCALES

EXTRA = ("base99", "baseMax", "pelvisDegMax", "ownBase95", "ownBaseMax", "ownKnee95",
         "ownW95", "ownA95", "kneeNegativeSeconds")
MEASURES = (*matched.MEASURES, *EXTRA)
PELVIS = ("base95", "base99", "baseMax", "pelvisDeg95", "pelvisDegMax", "pelvisDrift")
DEFAULT_EDGES = (20., 40.)


def _leg(x):
    thigh = np.linalg.norm(x[:, 4:6]-x[:, 1:3], axis=-1)
    shin = np.linalg.norm(x[:, 7:9]-x[:, 4:6], axis=-1)
    if not np.isfinite([thigh, shin]).all() or np.min([thigh, shin]) < 1.e-9:
        raise ValueError("invalid mapped leg length")
    return float(np.median(thigh+shin))


def _source(run, clip, summary, methods):
    if Path(clip).name != clip or clip in ("", ".", ".."):
        raise ValueError("invalid recording identifier")
    root = run/clip
    spec, motion, targets = inputs(root)
    record = spec["input_record"]
    for name in methods:
        scale, _, tag = name.partition("/")
        if scale not in SCALES or not tag or Path(tag).name != tag or tag in (".", ".."):
            raise ValueError("expected scale/method")
        row = summary["recordings"][name][clip]
        if (summary["split"] != record["split"] or row["frames"] != len(motion.time)
                or any(row[k] != record[k] for k in ("dataset", "group", "action"))
                or row["exported"] != file_hash(root/scale/(tag+".npz"))):
            raise ValueError(f"summary differs from run for {clip} {name}")
    team = _leg(targets["team"])
    g1 = _leg(targets["r3"])
    info = spec["maps"]["team"]
    # The R3 scale matches the G1 bind leg by construction. Check both reconstruction identities.
    if (not np.isclose(team, info["scale"]*info["human_leg_m"], rtol=0., atol=1.e-7)
            or not np.isclose(g1, info["g1_leg_m"], rtol=0., atol=1.e-7)):
        raise ValueError(f"archived leg mapping disagrees with metadata for {clip}")
    return dict(team_mm=team*1000., g1_mm=g1*1000., mismatch_mm=(team-g1)*1000.,
                input_sha256=file_hash(root/"input.json"), targets_sha256=spec["targets_sha256"])


def _bins(gaps, edges):
    cuts = np.asarray(edges, dtype=float)
    if (cuts.ndim != 1 or not len(cuts) or not np.isfinite(cuts).all() or cuts[0] <= 0.
            or np.any(np.diff(cuts) <= 0.)):
        raise ValueError("expected increasing, positive and finite mismatch boundaries in millimetres")
    labels = [f"[{a:g},{b:g})" for a, b in zip(np.r_[0., cuts], np.r_[cuts, np.inf])]
    if len(set(labels)) != len(labels):
        raise ValueError("indistinguishable mismatch bin labels")
    # Round only floating-point residue from mm conversion when assigning exact boundaries.
    index = np.searchsorted(cuts, np.round(np.abs(gaps), 9), side="right")
    return np.array(labels)[index], labels


def _groups(datasets, bins, labels):
    for source in (None, *sorted(set(datasets))):
        for band in (None, *labels):
            active = np.ones(len(datasets), dtype=bool)
            if source is not None:
                active &= datasets == source
            if band is not None:
                active &= bins == band
            yield source, band, active


def _effects(ids, values, active, iterations, seed):
    valid_ids = np.asarray(ids)[active]
    effects = {}
    for j, key in enumerate(MEASURES):
        a, b = values[:, active, j]
        higher = key in matched.HIGHER
        stats = matched._stats(a, b, higher, iterations, seed)
        comparable = np.isfinite(a) & np.isfinite(b)
        delta = (b-a)[comparable]
        if len(delta):
            # Keep signed changes. The worst observation is the most adverse change.
            index = int(delta.argmin() if higher else delta.argmax())
            stats.update(worst_clip=valid_ids[comparable][index], worst_delta=delta[index])
        else:
            stats.update(worst_clip=None, worst_delta=None)
        low, high = stats.pop("ci95") or (None, None)
        effects[key] = dict(**stats, ci95_low=low, ci95_high=high)
    return effects


def _reversal(overall, local, statistic):
    """Descriptive sign reversal only. No test of significance or causal claim."""
    if not overall["n"] or not local["n"]:
        return None
    sign = 1. if overall["preferable"] == "higher" else -1.
    return sign*overall[statistic] > matched.TIE and sign*local[statistic] < -matched.TIE


def compare(summary, mismatch, baseline="team/hierarchy", methods=None, *, edges=DEFAULT_EDGES,
            iterations=2000, seed=197703):
    """Return grouped effects and the paired input ledger. Mismatch is signed in mm and shared by all methods."""
    catalog = summary["recordings"]
    if methods is None:
        methods = [m for m in catalog if m != baseline]
    if (baseline not in catalog or not methods or baseline in methods or not set(methods) <= catalog.keys()
            or len(set(methods)) != len(methods) or iterations < 0 or seed < 0):
        raise ValueError("expected distinct paired methods and nonnegative bootstrap settings")
    ids = sorted(catalog[baseline])
    if sorted(mismatch) != ids:
        raise ValueError("every recording must have one shared mismatch")
    gaps = np.asarray([mismatch[i] for i in ids], dtype=float)
    if gaps.shape != (len(ids),) or not np.isfinite(gaps).all():
        raise ValueError("missing or invalid mismatch")
    bins, labels = _bins(gaps, edges)
    datasets = np.array([catalog[baseline][i]["dataset"] for i in ids])
    strata, pairs = [], []
    for method in methods:
        _, main = matched._pair(baseline, method, catalog, summary["samples"])
        more = np.asarray([[[matched._value(catalog[tag][i], k) for k in EXTRA] for i in ids]
                           for tag in (baseline, method)], dtype=float)
        values = np.concatenate([main, more], axis=-1)
        for j, clip in enumerate(ids):
            row = dict(clip=clip, dataset=datasets[j], gap_mm=gaps[j], abs_gap_mm=abs(gaps[j]), band=bins[j],
                       baseline=baseline, method=method)
            for k, (a, b) in zip(MEASURES, values[:, j].T):
                row["baseline_"+k], row["candidate_"+k], row["delta_"+k] = a, b, b-a
            pairs.append(row)
        cache = {}
        for dataset, band, active in _groups(datasets, bins, labels):
            selected = tuple(np.flatnonzero(active))
            if selected not in cache:
                cache[selected] = _effects(ids, values, active, iterations, seed)
            effects = cache[selected]
            if dataset is None and band is None:
                overall = effects
            for k, record in effects.items():
                strata.append(dict(baseline=baseline, method=method, dataset=dataset, band=band,
                                   recordings=len(selected), measure=k, **record,
                                   masked_median=_reversal(overall[k], record, "median"),
                                   masked_mean=_reversal(overall[k], record, "mean")))
    return clean(strata), clean(pairs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("summary", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--baseline", default="team/hierarchy")
    p.add_argument("--methods", nargs="+")
    p.add_argument("--edges-mm", type=float, nargs="+", default=DEFAULT_EDGES)
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--seed", type=int, default=197703)
    args = p.parse_args(argv)
    if args.dest.exists():
        p.error("use a fresh output directory")
    summary = load(args.summary)
    catalog = summary["recordings"]
    names = args.methods or [k for k in catalog if k != args.baseline]
    if args.baseline not in catalog or not set(names) <= catalog.keys():
        p.error("missing method in paired report")
    methods = [args.baseline, *names]
    ids = sorted(catalog[args.baseline])
    if any(sorted(catalog[name]) != ids for name in names):
        p.error("not all methods cover the same recordings")
    sources = {i: _source(args.run, i, summary, methods) for i in ids}
    gaps = {i: s["mismatch_mm"] for i, s in sources.items()}
    rows, pairs = compare(summary, gaps, args.baseline, names, edges=args.edges_mm,
                          iterations=args.iterations, seed=args.seed)
    pelvis = [r for r in rows if r["measure"] in PELVIS]
    args.dest.mkdir(parents=True, exist_ok=False)
    csv_file(args.dest/"strata.csv", rows)
    csv_file(args.dest/"pelvis.csv", pelvis)
    csv_file(args.dest/"pairs.csv", pairs)
    dump(args.dest/"summary.json", dict(split=summary["split"], manifest_hash=summary["manifest_hash"],
                                        summary_sha256=file_hash(args.summary), samples=summary["samples"],
                                        sources=sources, edges_mm=args.edges_mm, iterations=args.iterations,
                                        seed=args.seed, baseline=args.baseline, methods=names, strata=rows,
                                        gap="team median of both legs across frames minus G1 bind length in mm",
                                        band="absolute mismatch, lower bound included, null means all",
                                        effect="candidate minus baseline per recording, paired bootstrap of median",
                                        masked="overall improves while the stratum worsens, descriptive only"))
    for row in pelvis:
        if row["measure"] == "base95" and row["band"] is None:
            print(json.dumps({k: row[k] for k in ("method", "dataset", "n", "median", "better", "worse",
                                                 "masked_median")}))


if __name__ == "__main__":
    main()
