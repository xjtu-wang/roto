"""Recording-level paired estimates for the held-out R3 study. All resampling units are entire recordings."""
from functools import lru_cache

import numpy as np
from protocol import DRAWS, RNG

from roto.quality.files import clean

FLAGS = ("passed", "screened", "released", "own10", "released10", "strict10", "simultaneous10", "within80_20",
         "physical_ok", "noPelvisWarning", "branchClear")
HIGH = (*FLAGS, "wristUnder10", "ankleUnder10", "peakPass")
DESCRIBE = ("elbowStrictValid", "kneeStrictValid", "fastBias", "peakRatio", "rawHandExtra", "handExtra",
            "peakRetention", "kneeNegativeSeconds")
BASE = (*FLAGS, "wrist95", "ankle95", "wrist99", "ankle99", "wristMax", "ankleMax", "relativeW95", "relativeA95",
        "base95", "pelvisDeg95", "chestDeg95", "wristDeg95", "ankleDeg95", "upper95", "forearm95", "leg95",
        "float95", "planted95", "slide95", "peakErrMean", "phase95", "jerk", "quiet", "handRate", "handIncrement",
        "fastMAE", "peakAbsErr", "peakMs", "twistSigned", "returnExcess", "elbowOffset95", "near1",
        "measuredSeconds", "seconds")
MORE = ("wrist50", "ankle50", "wristUnder10", "ankleUnder10", "travelW95", "travelA95", "baseMax", "elbowStrict95",
        "elbowWindows", "kneeWindows", "kneePos95", "relKnee95", "thigh95", "shin95", "acc", "jointV", "jointA",
        "near3", "near01", "nearLongest1", "kneeNearSeconds", "handRaw", "slowRate", "fastAbsBias", "speedPhase95",
        "speedErr95", "peakPass", "top95", "flank95", "curve95", "touch95", "ground", "self", "velocity", "limit",
        "tendon", "world", "suspects", "longArcs", "worstLocal", "worstLong", "twistPeak", "excessHand",
        "wristExcess", "motionOver", "peakErr95", "perMin", "verifiedPerMin",
        "source_stance_actual_jitter_mm", "source_stance_max_added_mm", "source_slide_net_error_mm",
        "source_slide_max_drift_mm", "source_slide_direction_deg", "own_stance_max_added_mm",
        "own_slide_net_error_mm", "own_slide_max_drift_mm", "own_slide_direction_deg")
ALL = (*BASE, *MORE, *DESCRIBE)
PRIMARY = (("T", "B40_full"), ("T", "Q40_full"), ("Q40_full", "B40_full"))


@lru_cache(maxsize=24)
def indices(n, draws, seed):
    if n <= 0 or draws < 1:
        raise ValueError("empty bootstrap")
    return np.random.default_rng(seed).integers(n, size=(draws, n)).astype(np.int32)


def interval(values, mean=False, draws=DRAWS, seed=RNG):
    if not len(values):
        return (None, None)
    if np.ptp(values) == 0:
        return (values[0], values[0])
    samples = np.asarray(values)[indices(len(values), draws, seed)]
    stats = samples.mean(1) if mean else np.median(samples, axis=1, overwrite_input=True)
    return tuple(np.percentile(stats, [2.5, 97.5]))


def compare(rows, baseline, method, metric, subset, *, draws=DRAWS):
    """Drop only missing pairs. A descriptive signed quantity has no better/worse direction."""
    if metric not in ALL:
        raise ValueError("unknown statistic "+metric)
    data = [(r[baseline], r[method]) for r in rows]
    if any(a["clip"] != b["clip"] for a, b in data):
        raise ValueError("unaligned recording IDs")
    common = [(a["clip"], a[metric], b[metric]) for a, b in data if a[metric] is not None and b[metric] is not None]
    direction = "descriptive" if metric in DESCRIBE else "higher" if metric in HIGH else "lower"
    flag = metric in FLAGS
    main = dict(baseline=baseline, method=method, subset=subset, metric=metric, direction=direction,
                estimand="rate" if flag else "median", population=len(rows), n=len(common),
                n_before=sum(a[metric] is not None for a, _ in data),
                n_after=sum(b[metric] is not None for _, b in data))
    if not common:
        return main
    ids, x, y = zip(*common)
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    delta = b-a
    if not np.isfinite(delta).all():
        raise ValueError("non-finite paired statistic")
    lo, hi = interval(delta, flag, draws)
    stats = dict(before=np.median(a), after=np.median(b), before_mean=a.mean(), after_mean=b.mean(),
                 mean=delta.mean(), median=np.median(delta), estimate=delta.mean() if flag else np.median(delta),
                 low=lo, high=hi, before_min=a.min(), before_max=a.max(), after_min=b.min(), after_max=b.max())
    if direction != "descriptive":
        gain = delta if direction == "higher" else -delta
        stats.update(better=int((gain > 1.e-8).sum()), worse=int((gain < -1.e-8).sum()),
                     tie=int((np.abs(gain) <= 1.e-8).sum()), worst=ids[gain.argmin()], best=ids[gain.argmax()],
                     worst_delta=delta[gain.argmin()], best_delta=delta[gain.argmax()])
    if flag:
        if not np.isin([a, b], [0., 1.]).all():
            raise ValueError("expected recording indicators")
        stats.update(count_before=int(a.sum()), count_after=int(b.sum()), retained=int(np.sum(a*b)),
                     neither=int(np.sum((1.-a)*(1.-b))))
    return clean({**main, **stats})


def splits(groups, first, second):
    """Overlaps are symmetric. T-only selections never inspect the candidate's success."""
    tags = {"all": groups}
    for key in ("dataset", "group"):
        for value in sorted({g[first][key] for g in groups}):
            tags[key+"_"+value] = [r for r in groups if r[first][key] == value]
    for k in ("own10", "strict10", "simultaneous10"):
        tags["both_"+k] = [r for r in groups if r[first][k] and r[second][k]]
    tags["error_diff_2mm"] = [
        r for r in groups if max(abs(r[first][k]-r[second][k]) for k in ("wrist95", "ankle95")) <= 2.]
    for k in ("screened", "released"):
        tags["T_"+k] = [g for g in groups if g["T"][k]]
    tags["triple_own10"] = [g for g in groups if all(g[m]["own10"] for m in ("T", "B40_full", "Q40_full"))]
    return tags


def jobs(groups):
    for first, second in PRIMARY:
        for tag, sub in splits(groups, first, second).items():
            yield sub, first, second, tag, ALL if tag == "all" else BASE
    yield groups, "T", "H", "all", ALL
    yield groups, "Q40", "B40", "all", ALL
    for name in ("B40", "Q40"):
        team, full = "T"+name, name+"_full"
        for first, second in (("T", team), ("T", name), ("H", name), ("H", full), (team, name)):
            yield groups, first, second, "all", ALL
        retried = [g for g in groups if g[full]["retry"]]
        for ref, alt in (("", "_seed"), ("", "_cue"), ("", "_axis"), ("", "_more"), ("", "_full"),
                         ("_seed", "_full"), ("_noaxis", "_full"), ("_more", "_full")):
            fields = ALL if alt == "_full" else BASE
            yield groups, name+ref, name+alt, "all", fields
            yield retried, name+ref, name+alt, "trigger", fields


def paired(groups, *, draws=DRAWS):
    data, cohorts = [], []
    for rows, first, second, tag, fields in jobs(groups):
        cohorts.append(dict(baseline=first, method=second, subset=tag, n=len(rows),
                            clips=" ".join(g[first]["clip"] for g in rows)))
        data.extend(compare(rows, first, second, k, tag, draws=draws) for k in fields)
    return data, cohorts
