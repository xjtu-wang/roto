"""Continuous dwell near finite hinge limits on a linearly played G1 trajectory."""
import numpy as np

from .. import kin


def _intervals(margin, threshold):
    """Inclusive intervals in fractional sample coordinates for one side of one joint."""
    residual = margin-threshold
    residual[np.abs(residual) < 1.e-10] = 0.  # degrees, roundoff at exact threshold
    near = residual <= 0.
    change = np.diff(np.r_[False, near, False].astype(int))
    first, last = np.flatnonzero(change > 0), np.flatnonzero(change < 0)-1
    spans = np.column_stack([first, last]).astype(float)
    i = first[first > 0]
    j = last[last < len(near)-1]
    spans[first > 0, 0] -= residual[i]/(residual[i]-residual[i-1])
    spans[last < len(near)-1, 1] += residual[j]/(residual[j]-residual[j+1])
    return spans, near


def _union(spans):
    """Join contacts in physical time, including overlaps between simultaneous joints."""
    if not len(spans):
        return spans
    s = spans[np.argsort(spans[:, 0])]
    right = np.maximum.accumulate(s[:, 1])
    first = np.r_[0, np.flatnonzero(s[1:, 0] > right[:-1]+1.e-10)+1]
    return np.column_stack([s[first, 0], right[np.r_[first[1:]-1, -1]]])


def _summary(spans, near, fps):
    n = len(near)
    frames = float(np.mean(near))
    lengths = spans[:, 1]-spans[:, 0]
    a, b = (spans[np.argmax(lengths)]/fps).tolist() if len(lengths) else (None, None)
    return dict(fraction=float(lengths.sum()/(n-1)) if n > 1 else frames, frame_fraction=frames,
                seconds=float(lengths.sum()/fps), longest_s=0. if a is None else b-a,
                start_s=a, stop_s=b)


def _measure(names, margin, width, fps, degrees):
    joints, all_spans = {}, []
    any_near = np.zeros(len(margin), dtype=bool)
    for k, name in enumerate(names):
        # Same interior width as MotionCost.reserve. Handle the two sides separately: a large finite
        # hinge displacement across the range has an interior gap even when both samples are near limits.
        threshold = min(degrees, .2*width[k])
        low, low_mask = _intervals(margin[:, k, 0], threshold)
        high, high_mask = _intervals(margin[:, k, 1], threshold)
        intervals = _union(np.vstack([low, high]))
        all_spans.append(intervals)
        any_near |= low_mask | high_mask
        min_frame, side = np.unravel_index(margin[:, k].argmin(), margin[:, k].shape)
        row = _summary(intervals, low_mask | high_mask, fps)
        lower, upper = _summary(low, low_mask, fps), _summary(high, high_mask, fps)
        row.update(threshold_deg=float(threshold), min_deg=float(margin[min_frame, k, side]),
                   min_frame=int(min_frame), side=("lower", "upper")[side], lower=lower, upper=upper)
        row["longest_side"] = None if not len(intervals) else (
            "lower" if lower["longest_s"] >= upper["longest_s"] and len(low) else "upper")
        joints[name] = row
    combined = _summary(_union(np.vstack(all_spans)), any_near, fps)
    worst = max(names, key=lambda n: (joints[n]["longest_s"], joints[n]["fraction"],
                                      joints[n]["frame_fraction"], -joints[n]["min_deg"]))
    closest = min(names, key=lambda n: joints[n]["min_deg"])
    return dict(threshold_deg=degrees, joints=joints, min_deg=joints[closest]["min_deg"], min_joint=closest,
                worst_joint=worst if any_near.any() else None, longest_s=joints[worst]["longest_s"],
                any_fraction=combined["fraction"], any_frame_fraction=combined["frame_fraction"],
                any_longest_s=combined["longest_s"], any_seconds=combined["seconds"])


def measure(model, q, fps):
    """Measure hinge reserve in degrees at 3°, with 1° and 0.1° sensitivity summaries.

    Fractions use continuous time from sample zero through (T-1)/fps. A single pose has zero dwell and
    reports just its instantaneous membership. The signed minimum is negative outside either bound.
    longest_s is for one joint, any_longest_s allows the responsible joint to change. Coupled tendon
    and velocity violations remain separate replay checks.
    """
    q = np.asarray(q, dtype=float)
    if (q.ndim != 2 or q.shape[1] != model.nq or not len(q) or not np.isfinite(q).all()
            or not np.isfinite(fps) or fps <= 0.):
        raise ValueError("expected finite model qpos and a positive frame rate")
    ids, _, pos = kin.hinges(model)
    limited = model.jnt_limited[ids] != 0
    ids, pos = ids[limited], pos[limited]
    if not len(ids):
        raise ValueError("model has no limited hinges")
    names = [model.joint(int(j)).name or f"joint_{j}" for j in ids]
    lo, hi = model.jnt_range[ids].T
    width = np.rad2deg(hi-lo)
    margin = np.rad2deg(np.stack([q[:, pos]-lo, hi-q[:, pos]], axis=-1))
    result = _measure(names, margin, width, fps, 3.)
    result.update(frames=len(q), fps=float(fps), duration_s=float((len(q)-1)/fps), tighter={})
    for degrees in (1., .1):
        detail = _measure(names, margin, width, fps, degrees)
        # Keep per-joint sensitivity without repeating the side and minimum metadata for each threshold.
        detail["joints"] = {name: {k: row[k] for k in ("threshold_deg", "fraction", "longest_s")}
                            for name, row in detail["joints"].items()}
        result["tighter"][f"{degrees:g}"] = detail
    return result
