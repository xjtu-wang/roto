"""Separate swing from twist of the upper arm in chest coordinates, independent of a floating-base turn."""
import numpy as np
from scipy.spatial.transform import Rotation

from ..quality.evidence import smooth, unit


def increments(frames, axis):
    """Signed twist of R[t+1] R[t]^T about the current shoulder-to-elbow ray.

    For the relative unit quaternion (w,v), the rotation left after removing minimal swing is
    2 atan2(v·a,w). Derivatives are with respect to a left perturbation of that relative rotation
    and the direction a. They are independent of quaternion sign. A half-turn in swing alone
    does not identify a twist. Return no evidence for such a sample.
    """
    delta = frames[1:] @ frames[:-1].swapaxes(-1, -2)
    a = axis[:-1]
    quat = Rotation.from_matrix(delta.reshape(-1, 3, 3)).as_quat(canonical=True).reshape(*a.shape[:-1], 4)
    v, w = quat[..., :3], quat[..., 3]
    h = np.sum(v*a, axis=-1)
    denom = w*w+h*h
    valid = (denom > 1.e-6) & (np.sum(a*a, axis=-1) > .99)
    angle = np.where(valid, 2.*np.arctan2(h, w), 0.)
    inv = np.divide(1., denom, where=valid, out=np.zeros_like(w))[..., None]
    w = w[..., None]
    grad = (w*(w*a+np.cross(v, a)) + h[..., None]*v)*inv
    return angle, grad, 2.*w*v*inv, delta, valid


def human_twist(motion):
    p, r = motion.joints, motion.frames
    arm = unit(p[:, 18:20]-p[:, 16:18])
    chest = r[:, 9]
    frames = chest[:, None].swapaxes(-1, -2) @ r[:, 16:18]
    angle, _, _, _, valid = increments(frames, arm @ chest)
    return angle, valid


class ArmSpin:
    """Adjacent FK frames and exact two-frame Jacobians for the signed angular-rate residual."""
    def __init__(self, model, motion):
        self.fps = motion.source.fps
        self.chest = model.body("torso_link").id
        def ids(part):
            return np.array([model.body(f"{s}_{part}_link").id for s in ("left", "right")])
        self.yaw = ids("shoulder_yaw")
        self.shoulder = ids("shoulder_roll")
        self.elbow = ids("elbow")
        shape = len(motion.time), 2, 3
        self.frames, self.axis = np.empty((*shape, 3)), np.empty(shape)
        self.angular, self.direction = (np.empty((*shape, model.nv)) for _ in range(2))
        angles, self.valid = human_twist(motion)
        self.target = self.fps*smooth(angles, self.fps, .025)

    def observe(self, t, data, bj):
        x = data.xmat.reshape(-1, 3, 3)
        delta = data.xpos[self.elbow]-data.xpos[self.shoulder]
        length = np.linalg.norm(delta, axis=1)
        world = delta / length[:, None]
        R = x[self.chest]
        self.frames[t] = R.T @ x[self.yaw]
        self.axis[t] = world @ R
        if bj is None:
            return
        omega = bj.jacr[self.chest]
        self.angular[t] = R.T @ (bj.jacr[self.yaw]-omega)
        proj = np.eye(3)-world[:, :, None]*world[:, None, :]
        derivative = (proj@(bj.jacp[self.elbow]-bj.jacp[self.shoulder]))/length[:, None, None]
        self.direction[t] = R.T @ (derivative+np.cross(world[:, None], omega.T).swapaxes(1, 2))

    def residual(self, with_jac):
        theta, angular, direction, delta, valid = increments(self.frames, self.axis)
        weight = (self.valid & valid).astype(float)
        rate = weight*(self.fps*theta - self.target)
        if not with_jac:
            return rate, None, None
        # delta' = Exp(dw1 - delta dw0) delta, and the reference axis depends on the left pose.
        def dot(v, J):
            return np.einsum("tbi,tbij->tbj", v, J)
        left = dot(angular, delta@self.angular[:-1])-dot(direction, self.direction[:-1])
        right = dot(angular, self.angular[1:])
        factor = weight[..., None]*self.fps
        return rate, factor*left, factor*right
