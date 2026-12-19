"""Independent mapped knee-position and lower-limb segment-vector terms for one G1 frame."""
import numpy as np

from .targets import BODIES, JOINT_IDS


class Leg:
    """Track both mapped knees and both hip-to-knee and knee-to-ankle vectors.

    Each weight is a precision in inverse square metres. Segment residuals retain length as well
    as orientation. They cancel a common translation, whereas knee positions are in world space.
    """

    def __init__(self, model, mapping, *, knee=0., segment=0.):
        weights = np.asarray([knee, segment], dtype=float)
        if weights.shape != (2,) or not np.isfinite(weights).all() or (weights < 0.).any():
            raise ValueError("expected finite nonnegative knee and segment precisions")
        # Both tables order these six landmarks as left/right hips, knees and ankles.
        self.ids = np.array([model.body(name).id for name in BODIES[2:8]])
        self.nv = model.nv
        xyz = np.asarray(mapping.xyz, dtype=float)
        if xyz.ndim != 3 or xyz.shape[1:] != (22, 3) or not len(xyz):
            raise ValueError("expected mapped joint positions with shape (T, 22, 3)")
        self.target = xyz[:, JOINT_IDS[2:8]]
        if not np.isfinite(self.target).all():
            raise ValueError("expected finite three-dimensional mapped leg targets")
        basis = np.eye(6)
        rows = np.vstack((basis[2:4], basis[2:]-basis[:-2]))
        scales = np.sqrt(np.repeat(weights, [2, 4]))
        self.op = (scales[:, None]*rows)[scales > 0.]

    def apply(self, t, data, fr, with_jac):
        if not len(self.op):
            return
        error = data.xpos[self.ids]-self.target[t]
        residual = (self.op @ error).ravel()
        fr.point += .5 * float(residual @ residual)
        if with_jac:
            # Apply the same signed endpoint differences to every translational body Jacobian.
            jac = fr.bj.jacp[self.ids].reshape(6, -1)
            J = (self.op @ jac).reshape(-1, self.nv)
            fr.g += J.T @ residual
            fr.H += J.T @ J
