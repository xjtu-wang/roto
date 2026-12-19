"""Independent twist review on reloaded poses. Match the moving torso and avoid cancelling turn-and-return."""
import mujoco
import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from .. import kin
from ..quality.evidence import unit

DURATIONS = (.2, .4, .6, .9, 1.2)


def trace(rot, points, chest):
    """Signed rotation about the proximal bone after minimal swing, measured without solver quaternions."""
    local = chest[:, None].swapaxes(-1, -2) @ rot
    r = local[1:] @ local[:-1].swapaxes(-1, -2)
    n = (unit(points) @ chest)[:-1]
    # For a unit quaternion (w,v), unskew(R-R^T) is 4wv and 1+tr(R) is 4w^2.
    v = r[..., (2, 0, 1), (1, 2, 0)] - r[..., (1, 2, 0), (2, 0, 1)]
    w = 1.+np.trace(r, axis1=-2, axis2=-1)
    if np.any(w < 1.e-6) or np.any(np.linalg.norm(n, axis=-1) < .99):
        raise ValueError("unobservable arm rotation between successive samples")
    return 2.*np.arctan2(np.sum(v*n, axis=-1), w)


def windows(cumulative, fps):
    """The excess angular path in each physical window, in radians, for each arm."""
    for seconds in DURATIONS:
        lag = max(1, round(seconds*fps))
        if lag < len(cumulative):
            yield lag, cumulative[lag:]-cumulative[:-lag]


def envelope(net, fps):
    """Maximal signed disagreement ending at each sample, for *all* starts up to two seconds ago."""
    span = round(2.*fps)
    opts = dict(size=span+1, origin=span//2, axis=0, mode="nearest")
    return np.maximum(maximum_filter1d(net, **opts)-net, net-minimum_filter1d(net, **opts))


def migration(before, after, fps):
    """Veto large new excursions in the same limb even if the previous peak was reduced elsewhere."""
    if before.shape != after.shape or not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("axial rotation evidence is not paired")
    radius = round(.075*fps)
    for (_, a), (_, b) in zip(windows(before, fps), windows(after, fps)):
        nearby = maximum_filter1d(a, size=2*radius+1, mode="nearest", axis=0)
        if np.any((b > 1.5) & (b > nearby+.25)):
            return True
    return False


def signed_migration(before, after, fps):
    """Check the envelope AND aligned finite intervals. A prior deficit may persist in the envelope."""
    def worse(a, b):
        near = maximum_filter1d(a, size=2*round(.075*fps)+1, mode="nearest", axis=0)
        return bool(np.any((b > 1.5) & (b > near+.25)))
    if before.shape != after.shape or not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("unpaired accumulated rotation error")
    if worse(envelope(before, fps), envelope(after, fps)):
        return True
    return any(worse(np.abs(a), np.abs(b)) for (_, a), (_, b) in zip(windows(before, fps), windows(after, fps)))


def measure(model, motion, q, actual, rotations):
    """Human shoulder frames carry humeral rotation. On G1 this requires the yaw link, after roll."""
    ids = [model.body(side+"_shoulder_yaw_link").id for side in ("left", "right")]
    data = mujoco.MjData(model)
    frames = np.empty((len(q), 2, 3, 3))
    for i, row in enumerate(q):
        kin.forward(model, data, row)
        frames[i] = data.xmat[ids].reshape(2, 3, 3)
    p, r = motion.joints, motion.frames
    source = trace(r[:, 16:18], p[:, 18:20]-p[:, 16:18], r[:, 9])
    arm = trace(frames, actual[:, 10:12]-actual[:, 8:10], rotations[:, 1])
    path = np.zeros((len(q), 2))
    path[1:] = np.cumsum(np.abs(arm)-np.abs(source), axis=0)
    net = np.zeros_like(path)
    net[1:] = np.cumsum(arm-source, axis=0)
    curve = envelope(net, motion.source.fps)
    peaks = []
    for lag, obs in windows(path, motion.source.fps):
        for i, part in enumerate(("left_arm", "right_arm")):
            a = int(obs[:, i].argmax())
            peaks.append(dict(part=part, start=a, stop=a+lag, source_rad=np.abs(source[a:a+lag, i]).sum(),
                              robot_rad=np.abs(arm[a:a+lag, i]).sum(), extra_rad=obs[a, i], kind="path"))
    worst = max([0., *[p["extra_rad"] for p in peaks]])
    for i, part in enumerate(("left_arm", "right_arm")):
        b = int(curve[:, i].argmax())
        lo = max(0, b-round(2.*motion.source.fps))
        a = lo+int(np.abs(net[lo:b+1, i]-net[b, i]).argmax())
        peaks.append(dict(part=part, start=a, stop=b, source_rad=source[a:b, i].sum(), robot_rad=arm[a:b, i].sum(),
                          extra_rad=curve[b, i], kind="signed"))
    return dict(worst=worst, signed=curve.max(), peaks=peaks), dict(
        twist_human=source, twist_robot=arm, twist_path=path, twist_signed=curve)
