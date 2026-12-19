"""One-sided spatial prominence terms on source-defined events, evaluated in physical time."""
from dataclasses import dataclass

import numpy as np

from .. import kin
from ..quality.evidence import phase_curves, smooth
from ..quality.replay import sole_samples
from .targets import BODIES


@dataclass(frozen=True)
class Contrast:
    kind: str
    frames: np.ndarray
    coeff: np.ndarray
    target: float
    weight: float
    peak: int
    base: int


def stencil(n, fps, a, b=None):
    """Sparse weights for smooth(x)[a] - smooth(x)[b], with the same nearest extension at both ends."""
    sigma = .04*fps
    width = int(4*sigma+.5)
    k = np.arange(-width, width+1)
    g = np.exp(-.5*(k/sigma)**2)
    g /= g.sum()
    weights = np.bincount(np.clip(a+k, 0, n-1), weights=g, minlength=n)
    if b is not None:
        weights -= np.bincount(np.clip(b+k, 0, n-1), weights=g, minlength=n)
    selected = np.flatnonzero(np.abs(weights) > 1.e-15)
    return selected, weights[selected]


def contrasts(evidence, mapping, sole, precision, *, separate=False, hand_returns=0.):
    """Protect mapped prominence on both flanks. Do not require matching an absolute hand height.

    The time window and extremum identities come only from human motion. Speeds already have a separate
    inter-frame objective. Turns are handled by the torso orientation terms. A diminished goal is recorded
    when morphology makes the mapped change smaller than the measured human change.
    """
    x = mapping.xyz
    fps = mapping.motion.source.fps
    feet = x[:, 7:9, None] + np.einsum("tfij,fkj->tfki", mapping.rot[:, 6:8], sole)
    curves = phase_curves(feet, x[:, 1:3].mean(1), x[:, 16:18], x[:, 20:22], mapping.motion.time)
    curves = {name: smooth(y, fps) for name, y in curves.items()}
    result = []
    for p in evidence.peaks:
        if p.kind.endswith("_speed") or p.kind == "turn":
            continue
        y = curves[p.kind]
        delta = y[p.frame] - max(y[p.start], y[p.stop])
        desired = .95*min(p.value, delta)
        if desired <= 0.:
            continue
        if ((separate and p.kind.endswith(("_hand", "_reach"))) or
                (hand_returns and p.kind.endswith("_hand"))):
            # Separate one-sided costs in shoulder-relative coordinates. A correct high point cannot
            # be pushed higher by an arm that did not return far enough on either side of the peak.
            high = y[p.frame] - .5*(delta-desired)
            low = high-desired
            weight = hand_returns if hand_returns and p.kind.endswith("_hand") else precision
            ids, weights = stencil(len(x), fps, p.frame)
            result.append(Contrast(p.kind, ids, weights, high, weight*fps*.10, p.frame, p.frame))
            for base in (p.start, p.stop):
                ids, weights = stencil(len(x), fps, base)
                result.append(Contrast(p.kind, ids, -weights, -low, weight*fps*.10, p.frame, base))
            continue
        for base in (p.start, p.stop):
            ids, weights = stencil(len(x), fps, p.frame, base)
            result.append(Contrast(p.kind, ids, weights, desired, precision*fps*.10, p.frame, base))
    return result


def hinge(trace, term):
    """Objective, exact gradient and diagonal majorant of the active Gauss-Newton curvature.

    (c @ dx)^2 <= ||c||_1 sum_i |c_i| dx_i^2. This keeps remote peaks and bases in the merit and
    its directional derivative without introducing non-banded blocks in the linearized trajectory QP.
    """
    value = term.coeff @ trace[term.frames]
    e = min(0., value-term.target)
    coef = term.weight * term.coeff
    return .5 * term.weight * e**2, e * coef, (e < 0.) * np.abs(coef) * np.sum(np.abs(term.coeff))


class Prominence:
    def __init__(self, robot, model, evidence, mapping, weight, *, separate=False, hand_returns=0.):
        n = len(mapping.xyz)
        self.sole = sole_samples(robot)
        self.bodies = np.array([model.body(x).id for x in BODIES])
        self.terms = contrasts(evidence, mapping, self.sole, weight, separate=separate, hand_returns=hand_returns)
        self.sample = [set() for _ in range(n)]
        for term in self.terms:
            for i in term.frames:
                self.sample[i].add(term.kind)
        kinds = sorted({p.kind for p in self.terms})
        self.trace = {k: np.zeros(n) for k in kinds}
        self.jac = {k: np.zeros((n, model.nv)) for k in kinds}

    def observe(self, i, data, bj):
        """Measure actual G1 wrist minus shoulder, lowest corner, or mid-hip position at requested frames."""
        if not self.sample[i]:
            return
        pos = data.xpos
        hips = self.bodies[2:4]
        for kind in sorted(self.sample[i]):
            side = int(kind.startswith("right"))
            if kind == "squat":
                value = -pos[hips, 2].mean()
                if bj is not None:
                    jac = -bj.jacp[hips, 2].mean(0)
            elif kind.endswith("_lift"):
                ankle = self.bodies[6+side]
                lever = self.sole[side] @ data.xmat[ankle].reshape(3, 3).T
                j = np.argmin(lever[:, 2])
                value = pos[ankle, 2]+lever[j, 2]
                if bj is not None:
                    jac = kin.point_jacobians(bj, np.array([ankle]), lever[[j]])[0, 2]
                if kind.endswith("_relative_lift"):
                    value -= pos[hips, 2].mean()
                    if bj is not None:
                        jac = jac - bj.jacp[hips, 2].mean(0)
            else:
                a, b = self.bodies[8+side], self.bodies[12+side]
                arm = pos[b] - pos[a]
                reach = kind.endswith("_reach")
                value = np.linalg.norm(arm) if reach else arm[2]
                if bj is not None:
                    J = bj.jacp[b] - bj.jacp[a]
                    jac = (arm/max(1.e-9, value)) @ J if reach else J[2]
            self.trace[kind][i] = value
            if bj is not None:
                self.jac[kind][i] = jac

    def apply(self, stages):
        value = 0.
        for term in self.terms:
            v, g, d = hinge(self.trace[term.kind], term)
            value += v
            if stages and v:
                for k, j, h in zip(term.frames, g, d):
                    J = self.jac[term.kind][k]
                    stages[k].g += j*J
                    stages[k].H += h*np.outer(J, J)
        return value
