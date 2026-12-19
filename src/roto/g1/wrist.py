"""Optional G1 refinement with a chest-relative angular velocity residual for each hand."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from roto import collision
from roto.scale.guard import ENDS
from roto.scale.motion import MotionSolver, add_interval


def increments(rot):
    """Spatial rotation vector of each increment in a common coordinate frame."""
    delta = rot[1:] @ rot[:-1].swapaxes(-1, -2)
    vector = Rotation.from_matrix(delta.reshape(-1, 3, 3)).as_rotvec()
    return delta, vector.reshape(delta.shape[:-1])


def inverse_left_jacobian(v):
    """Derivative of Log(exp(dtheta) exp(v)) at dtheta = 0, for ||v|| < pi."""
    x, y, z = np.moveaxis(v, -1, 0)
    zero = np.zeros_like(x)
    k = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1).reshape(*v.shape, 3)
    b = np.sum(v * v, axis=-1)
    # Series avoids subtracting nearly equal numbers. Half-angle form stays finite near pi.
    coeff = 1. / 12 + b / 720 + b * b / 30240
    large = b > 1.e-4
    half = np.sqrt(b[large]) / 2
    coeff = np.asarray(coeff)
    coeff[large] = (1 - half / np.tan(half)) / b[large]
    return np.eye(3) - .5 * k + coeff[..., None, None] * (k @ k)


class HandRate:
    """Spatial wrist rotation increments expressed in each sample's own chest frame.

    A moving or rotating torso produces no error if both wrist frames are rigidly attached.
    Filtering applies only to the reference velocity. Measurements use unfiltered frames.
    """
    def __init__(self, mapping, chest, wrists, nv, fps, tracking, sigma_s=.018):
        self.fps = fps
        self.chest, self.wrists = chest, np.asarray(wrists)
        relative = mapping.rot[:, 1:2].swapaxes(-2, -1) @ mapping.rot[:, ENDS[:2]]
        _, v = increments(relative)
        self.target = (gaussian_filter1d(v, fps * sigma_s, axis=0, mode="reflect") * fps
                       if tracking else np.zeros_like(v))
        self.observed = np.empty_like(relative)
        self.angular = np.empty((*relative.shape[:3], nv))

    def observe(self, t, data, bj):
        world = data.xmat.reshape(-1, 3, 3)
        chest_t = world[self.chest].T
        self.observed[t] = chest_t @ world[self.wrists]
        if bj is not None:
            self.angular[t] = chest_t @ (bj.jacr[self.wrists] - bj.jacr[self.chest])

    def apply(self, weight, stages):
        delta, v = increments(self.observed)
        err = self.target - self.fps * v
        if stages is not None:
            j = self.fps * inverse_left_jacobian(v)
            # For R1 R0^T, left perturbations w0 and w1 give w1 - R1 R0^T w0.
            left = j @ delta @ self.angular[:-1]
            right = j @ self.angular[1:]
            precision = np.full(6, weight)
            for i in range(len(err)):
                add_interval(stages[i], left[i].reshape(6, -1), right[i].reshape(6, -1),
                             err[i].reshape(-1), precision)
        return .5 * weight * np.sum(err**2)


class WristSolver(MotionSolver):
    def __init__(self, robot, mapping, cost, *, human, seed, max_iter=16, weight=.35, tracking=True, sigma_s=.018):
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("invalid rate precision")
        if not np.isfinite(sigma_s) or sigma_s <= 0:
            raise ValueError("expected positive smoothing time")
        super().__init__(robot, mapping, cost, human=human, seed=seed, max_iter=max_iter)
        self.hand_precision = weight
        self.rate = (HandRate(mapping, self.body_ids[1], self.end_bodies[:2], self.nv, self.fps, tracking, sigma_s)
                     if weight and self.T > 1 else None)

    def frame(self, t, qt, with_jac, coll_cutoff=collision.DISTMAX):
        fr = super().frame(t, qt, with_jac, coll_cutoff)
        if self.rate is not None:
            self.rate.observe(t, self.data, fr.bj if with_jac else None)
        return fr

    def _pass(self, q, with_jac, delta, coll_cutoff):
        stages, c, terms = super()._pass(q, with_jac, delta, coll_cutoff)
        if self.rate is not None:
            terms.smooth += self.rate.apply(self.hand_precision, stages if with_jac else None)
        return stages, c, terms
