"""Soft costs on unexplained hinge travel, separate from the branch detectors."""
import numpy as np

from ..quality.verify import CHAINS, angle
from .local import source_chain


def activity(human):
    """Accumulated angular travel in each moving frame, including hinge-specific relative movement.

    A flexing knee can rotate by more than either segment in the pelvis frame. Use the measured change of
    thigh-relative shank orientation as additional evidence before penalizing that degree of freedom.
    """
    t = human.time
    d = np.zeros((len(t)-1, 29))
    for part, (cols, _) in CHAINS.items():
        if part == "waist":
            waist = human.frames[:, 0].transpose(0, 2, 1) @ human.frames[:, 9]
            d[:, cols] = angle(waist[:-1], waist[1:])[:, None]
            continue
        chain = source_chain(human, part)
        travel = np.diff(chain.arc(), axis=0)
        # Adjacent rotations and segment directions carry information even when the tip turns back.
        rel = chain.rot[:, :-1].transpose(0, 1, 3, 2) @ chain.rot[:, 1:]
        relative = angle(rel[:-1], rel[1:])
        seg = np.diff(chain.xyz, axis=1)
        turn = np.arctan2(np.linalg.norm(np.cross(seg[:-1], seg[1:]), axis=2),
                          np.sum(seg[:-1]*seg[1:], axis=2))
        angular = travel[:, 3:].copy()
        angular[:, :2] = np.maximum(angular[:, :2], turn)
        angular = np.maximum.accumulate(angular, axis=1)
        d[:, cols[:2]] = angular[:, :1]
        d[:, cols[2]] = angular[:, 1]
        d[:, cols[3]] = np.maximum(angular[:, 1], relative[:, 0])
        d[:, cols[4:]] = np.maximum(angular[:, 2:], relative[:, 1:])
    return np.vstack([np.zeros(29), np.cumsum(d, axis=0)])


class HingeTravel:
    """Quadratic cost beyond a smooth-motion allowance, on several fixed durations of the original clock."""
    def __init__(self, human, weight):
        arc = activity(human)
        fps = human.source.fps
        offsets = sorted({max(1, round(fps*x)) for x in (.16, .32, .64, 1., 1.4)})
        self.windows = [(w, .50+1.15*(arc[w:]-arc[:-w])) for w in offsets if w < len(arc)]
        self.weight = weight / max(1, len(self.windows))

    def evaluate(self, angles, linearize):
        value = 0.
        grad = diag = None
        if linearize:
            grad = np.zeros_like(angles)
            diag = np.zeros_like(angles)
        for w, radius in self.windows:
            dx = angles[w:] - angles[:-w]
            e = dx - np.clip(dx, -radius, radius)
            value += .5 * self.weight * np.sum(e**2)
            if linearize:
                grad[w:] += self.weight*e
                grad[:-w] -= self.weight*e
                # (a-b)^2 <= 2(a^2+b^2) keeps the QP banded, including at distant time offsets.
                coefficient = (2.*self.weight) * (e != 0.)
                diag[w:] += coefficient
                diag[:-w] += coefficient
        return value, grad, diag
