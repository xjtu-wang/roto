"""Independent mapped knee-position and lower-limb segment-vector terms for one G1 frame."""
import mujoco
import numpy as np

from .targets import BODIES, JOINT_IDS


class Leg:
    """Track both mapped knees and both hip-to-knee and knee-to-ankle vectors.

    Each weight is a precision in inverse square metres. Segment residuals retain length as well
    as orientation. They cancel a common translation, whereas knee positions are in world space.
    Optional length reconstruction and mismatch weighting apply to the segment residuals alone.
    """

    def __init__(self, model, mapping, *, knee=0., segment=0., robot_lengths=False, mismatch_m=0.):
        weights = np.asarray([knee, segment], dtype=float)
        if weights.shape != (2,) or not np.isfinite(weights).all() or (weights < 0.).any():
            raise ValueError("expected finite nonnegative knee and segment precisions")
        if not isinstance(robot_lengths, (bool, np.bool_)) or not np.isfinite(mismatch_m) or mismatch_m < 0.:
            raise ValueError("expected a robot-length flag and a finite nonnegative mismatch scale in metres")
        # Both tables order these six landmarks as left/right hips, knees and ankles.
        self.ids = np.array([model.body(name).id for name in BODIES[2:8]])
        self.nv = model.nv
        xyz = np.asarray(mapping.xyz, dtype=float)
        if xyz.ndim != 3 or xyz.shape[1:] != (22, 3) or not len(xyz):
            raise ValueError("expected mapped joint positions with shape (T, 22, 3)")
        self.target = xyz[:, JOINT_IDS[2:8]]
        if not np.isfinite(self.target).all():
            raise ValueError("expected finite three-dimensional mapped leg targets")
        self.correction = None
        self.segment_scale = 1.
        if segment and (robot_lengths or mismatch_m):
            # The G1 bind pose and MJCF qpos0 have identical lower-body hinge angles.
            bind = mujoco.MjData(model)
            mujoco.mj_kinematics(model, bind)
            p = bind.xpos[self.ids]
            lengths = np.linalg.norm(p[2:]-p[:-2], axis=-1)
            vectors = self.target[:, 2:]-self.target[:, :-2]
            size = np.linalg.norm(vectors, axis=-1)
            if mismatch_m:
                # Match targets.construct: median of the two legs over the clip, before rescaling.
                gap = np.median(size[:, :2]+size[:, 2:])-np.mean(lengths[:2]+lengths[2:])
                self.segment_scale = float(mismatch_m/np.hypot(mismatch_m, gap))**2
                weights[1] *= self.segment_scale
            if robot_lengths and weights[1]:
                if np.any(size < 1.e-9):
                    raise ValueError("cannot reconstruct a zero-length leg segment")
                # Subtract only the constant vector correction. The signed FK Jacobian stays unchanged.
                self.correction = np.sqrt(weights[1])*vectors*(lengths/size-1.)[..., None]
        basis = np.eye(6)
        rows = np.vstack((basis[2:4], basis[2:]-basis[:-2]))
        scales = np.sqrt(np.repeat(weights, [2, 4]))
        self.op = (scales[:, None]*rows)[scales > 0.]

    def apply(self, t, data, fr, with_jac):
        if not len(self.op):
            return
        error = data.xpos[self.ids]-self.target[t]
        residual = self.op @ error
        if self.correction is not None:
            residual[-4:] -= self.correction[t]
        residual = residual.ravel()
        fr.point += .5 * float(residual @ residual)
        if with_jac:
            # Apply the same signed endpoint differences to every translational body Jacobian.
            jac = fr.bj.jacp[self.ids].reshape(6, -1)
            J = (self.op @ jac).reshape(-1, self.nv)
            fr.g += J.T @ residual
            fr.H += J.T @ J
