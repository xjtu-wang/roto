"""One-sided G1 forearm order and separation costs on reliable human crossing intervals."""
import numpy as np

from ..quality.evidence import chest_axes
from ..quality.verify import validate_g1
from .targets import BODIES


def _sides(axis, points, daxis=None, jac=None, *, soften=.010):
    """Signed distances of the opposite endpoints from each projected forearm line, in metres.

    For each forearm, axis × segment points sideways within the chest plane. The source test uses
    exact distances. On the robot a small denominator regularizer bounds the derivative when an arm
    points at the viewer. Neither the gradient nor its Gauss-Newton term freezes the moving plane.
    """
    forearm = points[2:]-points[:2]
    start = points[:2]+.12*forearm
    end = points[:2]+.95*forearm
    line = end-start
    normal = np.cross(axis, line)
    denom = np.sqrt((normal**2).sum(1)+soften**2)
    side = normal/np.maximum(denom, 1.e-12)[:, None]
    offsets = np.stack((start[::-1]-start, end[::-1]-start), axis=1)
    value = np.einsum("ij,ikj->ik", side, offsets).ravel()
    if jac is None:
        return value, None
    dforearm = jac[2:]-jac[:2]
    dstart, dend = jac[:2]+.12*dforearm, jac[:2]+.95*dforearm
    dline = dend-dstart
    dn = (np.cross(daxis.T[None], line[:, None]) + np.cross(axis, dline.transpose(0, 2, 1))).transpose(0, 2, 1)
    ds = (dn-side[:, :, None]*np.einsum("ij,ijk->ik", side, dn)[:, None])/denom[:, None, None]
    doffsets = np.stack((dstart[::-1]-dstart, dend[::-1]-dstart), axis=1)
    rows = np.einsum("ij,ikjn->ikn", side, doffsets) + np.einsum("ijn,ikj->ikn", ds, offsets)
    return value, rows.reshape(4, -1)


class Crossing:
    """Use the two source crossing fractions as fixed anatomical correspondences within each frame.

    The replay can independently select the closest projected points on the robot. Keeping the source
    pair fixed here avoids jumping between forearm samples during a line search. All distances are metres.
    """
    def __init__(self, model, evidence, weight, *, topology=0., separation=0.):
        if any(not np.isfinite(w) or w < 0. for w in (weight, topology, separation)):
            raise ValueError("crossing weight must be finite and nonnegative")
        validate_g1(model)
        # Hip pitch, shoulder roll, elbow and wrist yaw origins, in the same order as Verifier.body_points.
        self.ids = np.array([model.body(n).id for n in BODIES[2:4]+BODIES[8:14]])
        self.sample = {}
        self.topology = {}
        if not (weight or topology or separation) or not evidence.order:
            return
        fps = evidence.motion.source.fps
        xyz = evidence.motion.joints
        if topology or separation:
            axes = chest_axes(xyz[:, 16:18], xyz[:, 1:3].mean(1))[:, :, 0]
        for a, b, sign in evidence.order:
            for t in range(a, b+1):
                left, right = evidence.l_frac[t], evidence.r_frac[t]
                coeff = np.array([1.-left, right-1., left, -right])
                delta = coeff @ xyz[t, 18:22]
                depth = sign * evidence.depth[t]
                gap = np.sqrt(max(0., delta @ delta-depth**2))
                # Preserve order without requiring an exact depth or pulling the links into contact.
                # Allow 25 mm extra depth (at least 100 mm of room) and 12 mm projected slack.
                low = min(.065, depth)
                high = max(.10, depth+.025)
                allowed = max(.025, gap+.012)
                ramp = min(1., (t-a+1)/(.06*fps), (b-t+1)/(.06*fps))
                if topology or separation:
                    source, _ = _sides(axes[t], xyz[t, 18:22], soften=0.)
                    # A strict interior crossing requires two opposite signs on *each* segment.
                    if topology and np.all(source[::2]*source[1::2] < 0.) and np.min(np.abs(source)) > .005:
                        goal = np.minimum(.015, .5*np.abs(source))
                        self.topology[t] = (np.sign(source), goal, topology*ramp)
                    elif separation:
                        # Keep the two endpoints on the same side of a *single* reliable separating
                        # line. Do not force both lines or assign a side during a shallow crossing.
                        pair = source.reshape(2, 2)
                        margins = np.maximum(np.min(pair, axis=1), -np.max(pair, axis=1))
                        k = int(margins.argmax())
                        if margins[k] > .005:
                            used = np.repeat(np.arange(2) == k, 2)
                            self.topology[t] = (np.sign(source)*used, min(.01, .5*margins[k])*used,
                                                separation*ramp)
                if not weight and t not in self.topology:
                    continue
                self.sample[t] = (coeff, sign, low, high, allowed, weight*ramp)

    def apply(self, t, data, fr, with_jac):
        """Accumulate cost and, when requested, gradient and Gauss-Newton curvature on this frame."""
        if t not in self.sample:
            return
        coeff, sign, low, high, allowed, weight = self.sample[t]
        p = data.xpos[self.ids]
        # Same chest normal as chest_axes: shoulder span crossed with the mid-hip to shoulder vector.
        span, up = p[2]-p[3], .5*(p[2]+p[3]-p[0]-p[1])
        normal = np.cross(span, up)
        length = np.linalg.norm(normal)
        if length < 1.e-9:
            return  # An undefined chest plane cannot establish an order.
        axis = normal/length
        delta = coeff @ p[4:]
        depth = axis @ delta
        planar = delta-depth*axis
        gap = np.linalg.norm(planar)
        signed = sign*depth
        order_err = signed - min(high, max(low, signed))
        gap_err = max(0., gap-allowed)
        if not order_err and not gap_err and t not in self.topology:
            return
        fr.point += .5*weight*(order_err**2 + gap_err**2)
        daxis = jac = None
        if with_jac:
            jac = fr.bj.jacp[self.ids]
            dspan, dup = jac[2]-jac[3], .5*(jac[2]+jac[3]-jac[0]-jac[1])
            dn = (np.cross(dspan.T, up) + np.cross(span, dup.T)).T
            daxis = (dn - np.outer(axis, axis @ dn))/length
        if t in self.topology:
            direction, goal, strength = self.topology[t]
            values, rows = _sides(axis, p[4:], daxis, jac[4:] if with_jac else None)
            residual = np.minimum(0., direction*values-goal)
            fr.point += .5*strength*(residual @ residual)
            if with_jac:
                active = residual < 0.
                J = direction[active, None]*rows[active]
                fr.g += strength*(J.T @ residual[active])
                fr.H += strength*(J.T @ J)
        if not with_jac or not weight:
            return
        ddelta = np.einsum("i,ijk->jk", coeff, jac[4:])
        if order_err:
            row = sign*(axis @ ddelta + delta @ daxis)
            fr.g += (weight*order_err)*row
            fr.H += weight*np.outer(row, row)
        if gap_err:
            # The omitted term along the normal vanishes when contracted with the planar residual.
            row = (planar/gap) @ (ddelta-depth*daxis)
            fr.g += (weight*gap_err)*row
            fr.H += weight*np.outer(row, row)
