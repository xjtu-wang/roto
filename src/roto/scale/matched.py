"""Recording-paired effects for all recordings and descriptive endpoint-matched subsets.

python -m roto.scale.matched REPORT/summary.json DEST --baseline team/hierarchy --methods team/selected
The common team-target wrist and ankle P95 values define the subsets. Solver decisions and
the all-recording table are independent of the subset definitions.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..quality.files import clean, dump, load
from ..quality.source import file_hash
from .tables import PAIRED, csv_file

SLACK_MM = (0, 2, 5)
TIE = 1.e-6
HIGHER = ("passed", "clear", "screened")
MEASURES = (*PAIRED, "elbowWindows", "kneeWindows", "kneeNearSeconds", "kneeBelowSeconds", "twistPeak",
            "twistSigned", "speedMissing", "pelvisDrift", *HIGHER)
EVIDENCE = {
    "float95": ("floatN",), "touch95": ("touchN", "touchWindows"), "touchMax": ("touchN", "touchWindows"),
    "planted95": ("plantedN",), "extraMean": ("plantedN",), "totalMean": ("plantedN",), "slide95": ("slideN",),
    "miss": ("peaks",), "peakErrMean": ("peaks",), "phase95": ("peaks",),
    "speedMissing": ("speedEvents",), "speedErrMean": ("speedEvents",), "speedPhase95": ("speedEvents",),
}


def _value(row, measure):
    # tables.combine uses these exact flags. Missing branch evidence cannot count as a clean clip.
    if measure in ("clear", "screened"):
        keys = ("suspects", "longArcs") + (("elbowWindows", "kneeWindows") if measure == "screened" else ())
        if row.get("passed") is None or any(row.get(k) is None for k in keys):
            return None
        return float(row["passed"] and not any(row[k] for k in keys))
    x = row.get(measure)
    if x is None or any(row.get(k, 1) in (0, None) for k in EVIDENCE.get(measure, ())):
        return None
    if not np.isfinite(x):
        raise ValueError(f"non-finite {measure} on {row['clip']}")
    return float(x)


def _stats(before, after, higher, iterations, seed):
    valid = np.isfinite(before) & np.isfinite(after)
    a, b = before[valid], after[valid]
    delta = b-a
    n = len(delta)
    effect = delta if higher else -delta
    ci = []
    if n and iterations:
        if delta.min() == delta.max():
            ci = [delta[0], delta[0]]
        else:
            rng = np.random.default_rng(seed)
            medians = np.empty(iterations)
            # Sample recording IDs, preserving the candidate/reference pair and bounding working memory.
            step = max(1, 500_000//n)
            for j in range(0, iterations, step):
                sample = rng.integers(0, n, size=(min(step, iterations-j), n))
                medians[j:j+step] = np.median(delta[sample], axis=1)
            ci = np.percentile(medians, [2.5, 97.5]).tolist()
    return dict(n=n, missing=len(before)-n, baseline_n=int(np.isfinite(before).sum()),
                candidate_n=int(np.isfinite(after).sum()), preferable="higher" if higher else "lower",
                better=int((effect > TIE).sum()), worse=int((effect < -TIE).sum()),
                tied=int((np.abs(effect) <= TIE).sum()), baseline_median=np.median(a) if n else None,
                candidate_median=np.median(b) if n else None, median=np.median(delta) if n else None,
                mean=delta.mean() if n else None, ci95=ci)


def _pair(reference, method, catalog, n):
    before, after = catalog[reference], catalog[method]
    ids = sorted(before)
    if not ids or len(ids) != n or ids != sorted(after):
        raise ValueError("every selected method must supply the same complete recording set")
    for i in ids:
        a, b = before[i], after[i]
        if (a["clip"] != i or b["clip"] != i or a["method"] != reference or b["method"] != method
                or any(a[k] != b[k] for k in ("dataset", "frames", "duration", "policy"))
                or any(a.get(k) != b.get(k) for k in ("group", "action"))):
            raise ValueError(f"mismatched recording, clock or review policy for {i}")
    values = np.array([[[_value(rows[i], k) for k in MEASURES] for i in ids] for rows in (before, after)], float)
    return ids, values


def _compare(reference, method, summary, iterations, seed):
    catalog = summary["recordings"]
    ids, values = _pair(reference, method, catalog, summary["samples"])
    base, trial = values[:, :, [MEASURES.index(k) for k in ("wrist95", "ankle95")]]
    visible = np.isfinite(base) & np.isfinite(trial)
    if (base < 0.).any() or (trial < 0.).any():
        raise ValueError("negative endpoint distances")
    flags = values[:, :, [MEASURES.index(k) for k in HIGHER]]
    paired = {}

    def results(mask):
        key = tuple(np.flatnonzero(mask))
        if key not in paired:
            stats = {k: _stats(*values[:, mask, j], k in HIGHER, iterations, seed)
                     for j, k in enumerate(MEASURES)}
            totals = {}
            for side, array in zip(("baseline", "candidate"), flags):
                for k, column in zip(HIGHER, array[mask].T):
                    totals[f"{side}_{k}_n"] = int(np.isfinite(column).sum())
                    totals[f"{side}_{k}"] = int(np.nansum(column))
            paired[key] = dict(n=len(key), ids=[ids[i] for i in key], totals=totals, paired=stats)
        return paired[key]

    all_rows = results(np.ones(len(ids), dtype=bool))
    # The symmetric stratum uses the same 10 mm band on both outputs. In contrast, the zero-slack
    # stratum allows a higher value when the corresponding hierarchy endpoint was already above it.
    eligible = visible.all(axis=1)
    left = eligible & (base <= 10.).all(axis=1)
    right = eligible & (trial <= 10.).all(axis=1)
    symmetric = dict(**results(left & right), ceiling_mm=10., eligible=int(eligible.sum()),
                     baseline_in_band=int(left.sum()), candidate_in_band=int(right.sum()),
                     baseline_in_band_screened=int(np.sum(left & (flags[0, :, -1] == 1.))),
                     candidate_in_band_screened=int(np.sum(right & (flags[1, :, -1] == 1.))))
    sensitivity, coverage = {}, []
    for slack in SLACK_MM:
        limits = np.maximum(10., base)+slack
        within = visible & (trial <= limits)
        both = within.all(axis=1)
        subset = results(both)
        fraction = both.sum()/eligible.sum() if eligible.any() else None
        sensitivity[str(slack)] = dict(**subset, slack_mm=slack, eligible=int(eligible.sum()), fraction=fraction,
                                       wrist_n=int(visible[:, 0].sum()), ankle_n=int(visible[:, 1].sum()),
                                       wrist=int(within[:, 0].sum()), ankle=int(within[:, 1].sum()),
                                       both=int(both.sum()))
        for j, clip in enumerate(ids):
            record = catalog[reference][clip]
            entry = dict(reference=reference, method=method, clip=clip, dataset=record["dataset"], slack_mm=slack,
                         symmetric=bool(left[j] and right[j]) if eligible[j] else None,
                         both=bool(both[j]) if eligible[j] else None)
            for k, label in enumerate(("wrist", "ankle")):
                entry.update({f"baseline_{label}_mm": base[j, k], f"candidate_{label}_mm": trial[j, k],
                              f"limit_{label}_mm": limits[j, k],
                              f"within_{label}": bool(within[j, k]) if visible[j, k] else None})
            for side, array in zip(("baseline", "candidate"), flags):
                entry.update({f"{side}_{k}": v for k, v in zip(HIGHER, array[j])})
            coverage.append(entry)
    return dict(all=all_rows, symmetric=symmetric, sensitivity=sensitivity), coverage


def compare(summary, baseline="team/hierarchy", methods=None, *, iterations=10000, seed=197703):
    """Return paired statistics and an explicit membership ledger for all three descriptive subsets."""
    catalog = summary["recordings"]
    if methods is None:
        methods = [m for m in catalog if m != baseline]
    if (baseline not in catalog or not methods or baseline in methods or len(set(methods)) != len(methods)
            or not set(methods) <= catalog.keys() or iterations < 0 or seed < 0):
        raise ValueError("expected distinct recorded methods and nonnegative iterations and seed")
    result = dict(baseline=baseline, samples=summary["samples"], split=summary["split"],
                  manifest_hash=summary["manifest_hash"], iterations=iterations, seed=seed, tie_tolerance=TIE,
                  effect="candidate minus baseline per recording",
                  interval="percentile bootstrap of median differences",
                  subset="Both common team P95 values <= max(10 mm, corresponding baseline P95) + slack.",
                  screened="Regular review without short, long or strict elbow/knee windows. Excludes dense replay.",
                  methods={})
    coverage = []
    for method in methods:
        result["methods"][method], rows = _compare(baseline, method, summary, iterations, seed)
        coverage.extend(rows)
    return clean(result), clean(coverage)


def _tables(report):
    main, extra, symmetric = [], [], []
    for method, result in report["methods"].items():
        for entry in [result["all"], result["symmetric"], *result["sensitivity"].values()]:
            cohort = {k: v for k, v in entry.items() if k not in ("paired", "ids", "totals", "n")}
            rows = extra if "slack_mm" in entry else symmetric if "ceiling_mm" in entry else main
            for name, stat in entry["paired"].items():
                low, high = stat["ci95"] or (None, None)
                rows.append(dict(reference=report["baseline"], method=method, total=report["samples"],
                                 subset_n=entry["n"], **cohort, **entry["totals"], measure=name,
                                 **{k: v for k, v in stat.items() if k != "ci95"}, ci95_low=low, ci95_high=high))
    return main, extra, symmetric


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--baseline", default="team/hierarchy")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=197703)
    args = parser.parse_args(argv)
    report, coverage = compare(load(args.summary), args.baseline, args.methods,
                               iterations=args.iterations, seed=args.seed)
    report["summary_sha256"] = file_hash(args.summary)
    all_rows, sensitivity, symmetric = _tables(report)
    args.dest.mkdir(parents=True, exist_ok=False)
    csv_file(args.dest/"all.csv", all_rows)
    csv_file(args.dest/"sensitivity.csv", sensitivity)
    csv_file(args.dest/"symmetric.csv", symmetric)
    csv_file(args.dest/"coverage.csv", coverage)
    dump(args.dest/"matched.json", report)
    for method, item in report["methods"].items():
        both = {s: v["both"] for s, v in item["sensitivity"].items()}
        print(json.dumps(dict(method=method, all=item["all"]["n"], both=both)))


if __name__ == "__main__":
    main()
