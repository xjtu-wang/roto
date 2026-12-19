"""Endpoint-axis aligned elbow/knee direction errors. A persistent deviation warrants review."""
import numpy as np

from ..quality.evidence import spans
from ..quality.verify import CHAINS

MIN_LEVER_M = .018
MIN_AXIS_M = .018
ANTIPARALLEL_DEG = 179.
OPPOSITE_DEG = 90.
PERSIST_S = .15
STRICT_LEVER_M = .040
STRICT_AXIS_M = .120
STRICT_ANGLE_DEG = 30.


def _dot(a, b):
    return np.sum(a*b, axis=1)


def _plane(chain):
    ray = chain[:, 2]-chain[:, 0]
    length = np.linalg.norm(ray, axis=1)
    axis = ray/np.maximum(length[:, None], 1.e-12)
    middle = chain[:, 1]-chain[:, 0]
    offset = middle-_dot(axis, middle)[:, None]*axis
    lever = np.linalg.norm(offset, axis=1)
    return axis, length, offset/np.maximum(lever[:, None], 1.e-12), lever


def trace(source, actual, part):
    """Compare middle-joint directions after the shortest rotation of the source axis to the G1 axis.

    The returned arrays are for plots and diagnostics. Unobservable angles are NaN internally. measure()
    excludes these frames from angular statistics and never joins events through an invalid frame.
    """
    idx = CHAINS[part][1]
    x, y = source[:, idx], actual[:, idx]
    missing = ~np.isfinite(x).all((1, 2)) | ~np.isfinite(y).all((1, 2))
    x[missing] = y[missing] = 0.
    a, la, u, lu = _plane(x)
    b, lb, v, lv = _plane(y)
    c = np.clip(_dot(a, b), -1., 1.)
    length, lever = np.minimum(la, lb), np.minimum(lu, lv)
    short = ~missing & (length < MIN_AXIS_M - 1.e-12)
    straight = ~(short | missing) & (lever < MIN_LEVER_M - 1.e-12)
    opposite = ~(short | straight | missing) & (c <= np.cos(np.deg2rad(ANTIPARALLEL_DEG)))
    valid = ~(short | straight | opposite | missing)
    strict = (valid & (length > STRICT_AXIS_M + 1.e-12) & (lever > STRICT_LEVER_M + 1.e-12)
              & (c > np.cos(np.deg2rad(STRICT_ANGLE_DEG)) + 1.e-12))
    # For u perpendicular to a, Rodrigues' minimal rotation taking a to b reduces to
    # u - (u.b)/(1+a.b) * (a+b). A half-turn does not define a unique transport axis.
    scale = np.divide(_dot(u, b), 1.+c, out=np.zeros_like(c), where=valid)
    carried = u - scale[:, None]*(a+b)
    sine = _dot(b, np.cross(carried, v))
    signed = np.rad2deg(np.arctan2(sine, _dot(carried, v)))
    signed[~valid] = np.nan
    return dict(valid=valid, strict=strict, short_axis=short, near_collinear=straight, antiparallel=opposite,
                missing=missing, source_axis_mm=1000.*la, actual_axis_mm=1000.*lb,
                angle_deg=np.abs(signed), signed_deg=signed, axis_deg=np.rad2deg(np.arccos(c)),
                source_lever_mm=1000.*lu, actual_lever_mm=1000.*lv)


def _runs(degrees, threshold, fps):
    """A sample occupies its midpoint cell, clipped at the first and last timestamps."""
    for a, b in spans(degrees > threshold+1.e-8):
        seconds = (b-a+.5*(a > 0)+.5*(b+1 < len(degrees)))/fps
        yield a, b, float(seconds)


def _counts(runs):
    return dict(frames=sum(b-a+1 for a, b, _ in runs), seconds=sum(s for _, _, s in runs),
                longest_s=max((s for _, _, s in runs), default=0.),
                persistent_s=sum(s for _, _, s in runs if s >= PERSIST_S))


def _summarize(part, data, fps, *, strict):
    mask = data["strict" if strict else "valid"]
    degrees = np.where(mask, data["angle_deg"], np.nan)
    valid = degrees[mask]
    p50, p95, peak = (np.percentile(valid, [50, 95, 100]).tolist() if len(valid) else (None, None, None))
    runs = list(_runs(degrees, OPPOSITE_DEG, fps))
    totals = _counts(runs)
    windows = []
    for a, b, duration in runs:
        if duration < PERSIST_S:
            continue
        values = degrees[a:b+1]
        highest = values.max()
        top = np.flatnonzero(np.isclose(values, highest, atol=1.e-7, rtol=0.))
        k = a + int(top[len(top)//2])
        windows.append(dict(part=part, start=a, stop=b, peak=k, peak_deg=float(highest), duration_s=duration,
                            mean_deg=float(values.mean()), axis_deg=float(data["axis_deg"][k]),
                            source_lever_mm=float(data["source_lever_mm"][k]),
                            actual_lever_mm=float(data["actual_lever_mm"][k])))
    counts = {key: int(data[key].sum()) for key in ("near_collinear", "short_axis", "antiparallel", "missing")}
    return dict(valid=len(valid), **counts, excluded=int((data["valid"] & ~mask).sum()),
                valid_fraction=len(valid)/len(degrees), p50_deg=p50, p95_deg=p95, max_deg=peak,
                opposite=totals["frames"], opposite_s=totals["seconds"], longest_s=totals["longest_s"],
                opposite_fraction=totals["frames"]/len(valid) if len(valid) else None,
                persistent_s=totals["persistent_s"], windows=windows,
                sensitivity={str(d): _counts(list(_runs(degrees, d, fps))) for d in (60, 120)})


def _report(traces, fps, *, strict):
    limbs = {part: _summarize(part, data, fps, strict=strict) for part, data in traces.items()}
    windows = [w for result in limbs.values() for w in result["windows"]]
    return dict(limbs=limbs, windows=sorted(windows, key=lambda w: (w["start"], w["part"])))


def measure(source, actual, fps):
    """Compare two clock-aligned (T, 22, 3) world-space joint arrays in metres.

    Each limb has mutually exclusive visibility counts. Angle percentiles and opposite_fraction are
    conditional on valid samples. Windows are inclusive and all durations are in physical seconds.
    The strict subset additionally excludes usable frames unless both levers exceed 40 mm, both
    endpoint axes exceed 120 mm and the two axes form an angle below 30 degrees.
    """
    source, actual = np.asarray(source, dtype=float), np.asarray(actual, dtype=float)
    if (source.ndim != 3 or source.shape[1:] != (22, 3) or source.shape != actual.shape or not len(source)
            or not np.isfinite(fps) or fps <= 0.):
        raise ValueError("expected matching (T, 22, 3) joint arrays and positive fps")
    traces = {part: trace(source, actual, part) for part in CHAINS if part != "waist"}
    return dict(frames=len(source), fps=float(fps), min_lever_mm=1000.*MIN_LEVER_M, min_axis_mm=1000.*MIN_AXIS_M,
                antiparallel_deg=ANTIPARALLEL_DEG, threshold_deg=OPPOSITE_DEG, min_duration_s=PERSIST_S,
                **_report(traces, fps, strict=False),
                strict=dict(min_lever_mm=1000.*STRICT_LEVER_M, min_axis_mm=1000.*STRICT_AXIS_M,
                            max_axis_deg=STRICT_ANGLE_DEG, **_report(traces, fps, strict=True)))
