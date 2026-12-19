"""Time and pose conventions shared by export, search and independent replay."""
import numpy as np
from scipy.spatial.transform import Rotation


def intervals(stamps: np.ndarray, n: int) -> np.ndarray:
    t = np.asarray(stamps, float)
    if n < 1 or t.shape != (n,) or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("need one finite, strictly increasing timestamp per pose")
    return np.diff(t)


def canonical(q: np.ndarray) -> np.ndarray:
    """Keep root quaternion representatives in the same hemisphere as the preceding sample."""
    a = np.array(q, float, copy=True)
    if a.ndim != 2 or a.shape[1] < 7 or not len(a) or not np.all(np.isfinite(a)):
        raise ValueError("expected a finite floating-base trajectory")
    r = a[:, 3:7]
    length = np.linalg.norm(r, axis=-1)
    if np.any(np.abs(length - 1) > 1e-5):
        raise ValueError("invalid root quaternion")
    r /= length[:, None]
    r[1:] *= np.cumprod(np.where((r[1:] * r[:-1]).sum(-1) < 0, -1, 1))[:, None]
    return a


def difference(previous: np.ndarray, current: np.ndarray, continuous=()) -> np.ndarray:
    """Root translation, log(R_prev.T @ R_next), hinge travel. Only explicitly continuous hinges wrap."""
    a, b = np.broadcast_arrays(previous, current)
    shape = a.shape[:-1]
    a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    r0 = Rotation.from_quat(a[:, 3:7], scalar_first=True)
    r1 = Rotation.from_quat(b[:, 3:7], scalar_first=True)
    hinges = b[:, 7:] - a[:, 7:]
    if len(continuous):
        hinges[:, continuous] = (hinges[:, continuous] + np.pi) % (2 * np.pi) - np.pi
    out = np.column_stack((b[:, :3] - a[:, :3], (r0.inv() * r1).as_rotvec(), hinges))
    return out.reshape(*shape, out.shape[-1])


def velocities(q: np.ndarray, timestamps: np.ndarray, continuous=()) -> np.ndarray:
    """Per-frame backward differences in m/s and rad/s, first frame uses the first interval."""
    dt = intervals(timestamps, len(q))
    if len(q) == 1:
        return np.zeros((1, q.shape[1] - 1))
    v = difference(q[:-1], q[1:], continuous) / dt[:, None]
    return np.vstack([v[0], v])


def acceleration(v: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Divided difference of adjacent *interval* velocities with broadcast dimensions."""
    return np.diff(v, axis=0) / ((dt[1:] + dt[:-1]) * .5).reshape((-1,) + (1,) * (v.ndim - 1))
