"""Knee hinge dwell and G1's geometric knee offset at zero flexion. Diagnostics only."""
import mujoco
import numpy as np

from .. import kin
from ..quality.evidence import spans
from .swivel import STRICT_LEVER_M

SIDES = ("left", "right")
LOWER_BAND_DEG = 1.


def _dwell(angle, threshold, fps, *, inclusive):
    """Piecewise-linear crossing times, with frame windows referring to observed samples only."""
    residual = angle-threshold
    residual[np.abs(residual) < 1.e-10] = 0.
    mask = residual <= 0. if inclusive else residual < 0.
    windows = []
    for a, b in spans(mask):
        start = a - residual[a]/(residual[a]-residual[a-1]) if a else 0.
        stop = b + residual[b]/(residual[b]-residual[b+1]) if b+1 < len(angle) else float(b)
        peak = a+int(np.argmin(angle[a:b+1]))
        windows.append(dict(start=a, stop=b, start_s=float(start/fps), stop_s=float(stop/fps),
                            duration_s=float((stop-start)/fps), peak=peak, min_deg=float(angle[peak])))
    seconds = sum((w["duration_s"] for w in windows), 0.)
    fraction = seconds*fps/(len(angle)-1) if len(angle) > 1 else float(mask[0])
    return dict(threshold_deg=threshold, frames=int(mask.sum()), frame_fraction=float(mask.mean()),
                fraction=fraction, seconds=seconds, longest_s=max((w["duration_s"] for w in windows), default=0.),
                windows=windows)


def _plane(x):
    ray = x[:, 2]-x[:, 0]
    length = np.linalg.norm(ray, axis=1, keepdims=True)
    if np.any(length < 1.e-9):
        raise ValueError("collapsed G1 hip-ankle axis")
    axis = ray/length
    thigh = x[:, 1]-x[:, 0]
    return axis, thigh-(axis*thigh).sum(1, keepdims=True)*axis


def _geometry(actual, zero):
    # Subtract vectors in the same plane. Subtracting lever lengths would discard a reversal.
    a, u = _plane(zero)
    b, v = _plane(actual)
    cosine = np.clip((a*b).sum(1, keepdims=True), -1., 1.)
    if np.any(1.+cosine < 1.e-9):
        raise ValueError("antiparallel G1 hip-ankle axes")
    carried = u - (u*b).sum(1, keepdims=True)/(1.+cosine)*(a+b)
    return dict(zero_lever_mm=1000.*np.linalg.norm(u, axis=1),
                actual_lever_mm=1000.*np.linalg.norm(v, axis=1),
                corrected_lever_mm=1000.*np.linalg.norm(v-carried, axis=1),
                ankle_delta_mm=1000.*np.linalg.norm(actual[:, 2]-zero[:, 2], axis=1))


def trace(robot, q):
    """Actual and single-knee-zeroed FK with all other qpos entries held fixed, frame by frame."""
    m = kin.load_model(robot.model_path)
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.shape[1] != m.nq or not len(q) or not np.isfinite(q).all():
        raise ValueError("expected a nonempty finite G1 qpos array")
    d = mujoco.MjData(m)
    joints = [m.joint(f"{side}_knee_joint") for side in SIDES]
    ids = np.array([[m.body(f"{side}_{part}_link").id for part in ("hip_pitch", "knee", "ankle_roll")]
                    for side in SIDES])
    actual = np.empty((len(q), 2, 3, 3))
    for t, p in enumerate(q):
        kin.forward(m, d, p)
        actual[t] = d.xpos[ids]
    result = {}
    for k, joint in enumerate(joints):
        pos = joint.qposadr[0]
        zero = np.empty_like(actual[:, k])
        neutral = q.copy()
        neutral[:, pos] = 0.
        for t, p in enumerate(neutral):
            kin.forward(m, d, p)
            zero[t] = d.xpos[ids[k]]
        result[SIDES[k]+"_leg"] = dict(joint=joint.name, lower_deg=float(np.rad2deg(joint.range[0])),
                                      angle_deg=np.rad2deg(q[:, pos]), **_geometry(actual[:, k], zero))
    return result


def _stats(x):
    p50, p95, peak = np.percentile(x, [50, 95, 100]).tolist()
    return dict(p50=p50, p95=p95, max=peak, peak=int(x.argmax()))


def measure(robot, q, fps):
    """Report negative angles separately from proximity to the model's lower limit.

    Negative requires q < 0. The lower band includes q <= lower + 1 degree, including any lower
    violations, counted separately. Fractions and seconds integrate linear hinge interpolation
    between first and last timestamps. A single sample has membership but zero duration.
    The neutral lever is the hip-to-ankle perpendicular distance to the knee at zero knee angle.
    The corrected lever is a displacement after minimal axis alignment, not a new acceptance rule.
    """
    if not np.isfinite(fps) or fps <= 0.:
        raise ValueError("expected a positive frame rate")
    fps = float(fps)
    limbs = {}
    for part, data in trace(robot, q).items():
        angle, lo = data["angle_deg"], data["lower_deg"]
        zero_large = data["zero_lever_mm"] > STRICT_LEVER_M*1000. + 1.e-9
        limbs[part] = dict(joint=data["joint"], lower_deg=lo, min_deg=float(angle.min()), min_frame=int(angle.argmin()),
                           negative=_dwell(angle, 0., fps, inclusive=False),
                           near_limit=_dwell(angle, lo+LOWER_BAND_DEG, fps, inclusive=True),
                           below_limit=_dwell(angle, lo, fps, inclusive=False),
                           zero_above_40mm=int(zero_large.sum()),
                           **{name: _stats(x) for name, x in data.items() if name.endswith("_mm")})
    return dict(frames=len(q), fps=fps, duration_s=(len(q)-1)/fps, lower_band_deg=LOWER_BAND_DEG, limbs=limbs)
