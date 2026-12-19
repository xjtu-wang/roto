"""Whole-motion improvements on G1 scale targets, sharing ROTO's kinematics and hard constraints."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .. import collision, kin, ocp
from ..quality.evidence import Evidence, Policy, derivative, smooth, unit
from ..quality.verify import CHAINS, angle
from .crossing import Crossing
from .excursion import HingeTravel
from .guard import ENDS, LIMBS, confidence
from .leg import Leg
from .local import source_chain
from .salience import Prominence
from .soft import SoftSolver, Weights, radial
from .spin import ArmSpin, integrated_twist
from .targets import BODIES, LENGTHS


@dataclass(frozen=True)
class MotionCost:
    tracking: Weights
    horizon_s: float = .032      # convert velocity residuals into position residuals
    direction: float = 340.      # metric precision on each oriented arm segment
    proximity: float = 2400.     # preserve near-contact relationships in the original recording
    slow: float = .018          # smooth the velocity reference only
    gap_m: float = .012
    base: float = 0.            # floating base position, m^-2
    pelvis: float = 0.          # squared chordal angle precisions
    chest: float = 0.
    wrist_axis: float = 0.
    ankle_axis: float = 0.
    branch: float = 0.
    bend: bool = False
    clearance: float = .010
    shoulder: float = 1.
    skin: float = 1.
    adaptive: float = 0.
    height: float = 0.           # additional world-Z precision on the same anatomical base
    rate: float = 0.             # smooth hinge-rate cost relative to instantaneous source activity
    prominence: float = 0.       # one-sided deficit on spatial changes at source event frames
    separate: bool = False       # evaluate hand peaks and returns in shoulder-relative coordinates
    hand_returns: float = 0.     # optional independent precision on shoulder-relative vertical landmarks
    arc: float = 0.              # hinge travel in several time windows relative to the moving source
    reserve: float = 0.          # soft interior preference within three degrees of a hinge bound
    crossing: float = 0.         # front-to-back order and proximity at matched forearm fractions
    topology: float = 0.         # projected segment intersection on confident source frames
    separation: float = 0.       # avoid a spurious crossing on confidently separated source frames
    spin: float = 0.             # chest-relative excess upper-arm twist rate
    knee: float = 0.             # soft preference against extension beyond the zero-flexion reference
    integral: float = 0.         # signed upper-arm twist on several time scales
    knee_position: float = 0.    # world-frame knee origins in the chosen mapping
    leg_segment: float = 0.      # metric hip-knee and knee-ankle vectors
    leg_lengths: bool = False    # use the G1 length of each leg segment, keeping its source direction
    leg_mismatch: float = 0.     # halve segment weight at this recorded leg-length mismatch in metres
    odd_extension: bool = False  # keep moving boundaries in the reference increments
    contact_s: float = 0.        # temporal width for within-contact displacement targets only

    def __post_init__(self):
        for k, v in vars(self).items():
            if k != "tracking" and (not np.isfinite(v) or v < 0):
                raise ValueError("invalid motion cost")


def add_interval(stage, left, right, error, precision):
    """OCP uses target minus current for the gradient and the Jacobian of the actual displacement."""
    if stage.con_C is None:
        stage.con_C = -left
        stage.con_D = right
        stage.con_grad = precision * error
        stage.con_curv = precision
    else:
        stage.con_C = np.vstack((stage.con_C, -left))
        stage.con_D = np.vstack((stage.con_D, right))
        stage.con_grad = np.concatenate((stage.con_grad, precision * error))
        stage.con_curv = np.concatenate((stage.con_curv, precision))


def travel_reference(goal, fps, seconds, odd):
    """Smooth increments with half-sample reflection, equivalent to an odd extension of positions.

    The legacy position smoother extends the recording by holding the first and last positions fixed.
    A cut through a moving gesture then has a spurious braking target at both ends.
    """
    if not seconds or len(goal) < 2:
        return np.diff(goal, axis=0)
    if not odd:
        return np.diff(smooth(goal, fps, seconds), axis=0)
    return gaussian_filter1d(np.diff(goal, axis=0), fps*seconds, axis=0, mode="reflect")


def contact_reference(rows, fps, seconds):
    """Filter in-plane steps of each active slot, preserving net displacement within each contact run.

    A reflected Gaussian on increments preserves constants and their sum. Split at any inactive
    interval or change in tangent basis. The raw target geometry, active rows and fades stay intact.
    """
    if not seconds or not any(map(len, rows.slots)):
        return rows
    lengths = np.fromiter(map(len, rows.slots), dtype=int)
    times = np.repeat(np.arange(len(lengths)), lengths)
    slots = np.concatenate(rows.slots)
    tangent = np.concatenate(rows.tangent)
    delta = np.concatenate(rows.disp)
    order = np.argsort(slots, kind="stable")
    split = ((np.diff(slots[order]) != 0) | (np.diff(times[order]) != 1)
             | np.any(np.diff(tangent[order], axis=0) != 0., axis=(1, 2)))
    for idx in np.split(order, np.flatnonzero(split)+1):
        if len(idx) > 1:
            delta[idx] = gaussian_filter1d(delta[idx], fps*seconds, axis=0, mode="reflect")
    return rows._replace(disp=np.split(delta, np.cumsum(lengths)[:-1]))


def temporal_weights(motion, lam, gain):
    """Strengthen hinge acceleration costs in quiet intervals of each source chain, preserving the root model."""
    fps = motion.source.fps
    result = np.broadcast_to(lam, (len(motion.time), len(lam))).copy()
    if len(motion.time) < 3:
        return result
    for hinges, joints in CHAINS.values():
        v = np.linalg.norm(derivative(motion.joints[:, joints], motion.time), axis=-1).max(1)
        axes = motion.frames[:, joints]
        rate = angle(axes[:-1], axes[1:]).max(1) * fps
        activity = smooth(np.maximum(v/.32, np.r_[rate[0], rate]/1.8), fps, .055)
        result[:, 6+np.array(hinges)] *= (1. + gain / (1. + activity**4))[:, None]
    return result


def reference_rates(motion):
    """Activity in the source chest or pelvis frame. A rapid return trip still contributes to angular travel."""
    fps = motion.source.fps
    rates = np.zeros((len(motion.time)-1, 29))
    for part in LIMBS:
        travel = np.diff(source_chain(motion, part).arc(), axis=0) * fps
        active = np.maximum(travel[:, :3].max(1) / .20, travel[:, 3:].max(1))
        rates[:, CHAINS[part][0]] = 4. + 2. * smooth(active, fps, .04)[:, None]
    rot = motion.frames[:, 0].transpose(0, 2, 1) @ motion.frames[:, 9]
    waist = angle(rot[:-1], rot[1:]) * fps
    rates[:, 12:15] = 3. + 2. * smooth(waist, fps, .04)[:, None]
    return rates


def velocity_loss(velocity, radius, weight):
    """Fourth order at low rates, tending to a quadratic at high unexplained rates. Derivatives in rad/s."""
    x, s = velocity**2, radius**2
    value = .5 * weight * np.sum(x - s * np.log1p(x/s))
    gradient = weight * velocity * x / (x+s)
    curvature = weight * (x/(x+s) + 2.*s*x/(x+s)**2)
    return value, gradient, curvature


class MotionSolver(SoftSolver):
    """Joint accuracy, motion fidelity, source contacts and time derivatives in one trajectory SQP."""
    def __init__(self, robot, mapping, cost, *, human, seed=None, max_iter=20):
        super().__init__(robot, mapping, cost.tracking, human=human, max_iter=max_iter)
        self.contact = contact_reference(self.contact, self.fps, cost.contact_s)
        self.temporal = temporal_weights(human, self.lam, cost.adaptive) if cost.adaptive else None
        self.arc = HingeTravel(human, cost.arc) if cost.arc else None
        self.legs = (Leg(self.model, mapping, knee=cost.knee_position, segment=cost.leg_segment,
                         robot_lengths=cost.leg_lengths, mismatch_m=cost.leg_mismatch)
                     if cost.knee_position or cost.leg_segment else None)
        self.spin = ArmSpin(self.model, human) if (cost.spin or cost.integral) and self.T > 1 else None
        if cost.knee:
            joints = [self.model.joint(side+"_knee_joint") for side in ("left", "right")]
            self.knee_pos = np.array([j.qposadr[0] for j in joints])
            self.knee_dof = np.array([j.dofadr[0] for j in joints])
        if cost.reserve:
            pad = np.minimum(np.deg2rad(3.), .20*(self.hinge_hi-self.hinge_lo))
            self.interior = self.hinge_lo+pad, self.hinge_hi-pad
        if cost.rate and self.T > 1:
            self.rates = reference_rates(human)
            self.vel_jac = self.fps * np.eye(self.nv)[6:]
        if cost.skin != 1.:
            # Scale point and normal energies together, leaving measured contact heights and point IDs intact.
            self.w_slot *= cost.skin
            self.sqrtw = np.sqrt(self.w_slot)
            self.cfg.w_normal *= cost.skin
            self.cfg.w_point *= cost.skin
            self.sqrtwn = np.sqrt(self.cfg.w_normal)
        if cost.shoulder != 1. or cost.clearance != self.cfg.coll_margin:
            self.surface_balance(cost.clearance, cost.shoulder)
        self.motion_cost = cost
        self.root = mapping.xyz[:, 0]
        self.body_ids = np.array([self.model.body(n).id for n in BODIES[:2]])
        precision = np.array([cost.pelvis, cost.chest, cost.wrist_axis, cost.wrist_axis,
                              cost.ankle_axis, cost.ankle_axis])
        selected = precision > 0.
        self.rot_bodies = np.concatenate((self.body_ids, self.end_bodies))[selected]
        self.rot_ids = np.repeat(self.rot_bodies, 3)
        self.rot_weight = .5 * np.repeat(precision[selected], 9)
        if len(self.rot_bodies):
            index = np.array([0, 1, *ENDS])[selected]
            self.rot_goal = mapping.filtered_rotations(.05)[:, index].transpose(0, 1, 3, 2).reshape(self.T, -1)
        if cost.branch:
            if seed is None or seed.shape != (self.T, self.model.nq):
                raise ValueError("branch protection requires the full initialization")
            self.prior = seed[:, 7:].copy()
            self.trust = confidence(robot, mapping, human, seed, bend=cost.bend)
        evidence = Evidence(human, robot, Policy())
        self.crossing = Crossing(self.model, evidence, cost.crossing,
                                 topology=cost.topology, separation=cost.separation)
        self.prominence = (Prominence(robot, self.model, evidence, mapping, cost.prominence, separate=cost.separate,
                                      hand_returns=cost.hand_returns)
                           if cost.prominence else None)
        self.trajectory = np.empty((self.T, 12))
        self.jac = np.empty((self.T, 12, self.nv))
        self.travel = travel_reference(self.goal, self.fps, cost.slow, cost.odd_extension).reshape(-1, 12)
        # Avoid forcing a planted foot to follow the source ankle's XY velocity through a pivot.
        strength = evidence.confidence.max(axis=2)
        planted = np.maximum(strength[1:], strength[:-1])
        weights = np.full((self.T - 1, 4, 3), (self.fps * cost.horizon_s) ** 2) * self.precision[None, :, None]
        weights[:, 2:, :2] *= (1. - .95 * planted[:, :, None])
        self.travel_w = weights.reshape(-1, 12)
        self.arm_bodies = np.array([self.model.body(n).id for n in BODIES[8:14]])
        p = human.joints
        directions = np.concatenate([LENGTHS[0] * unit(p[:, 18:20] - p[:, 16:18]),
                                     LENGTHS[1] * unit(p[:, 20:22] - p[:, 18:20])], axis=1)
        self.arm = smooth(directions, self.fps, .022)
        self.touch = [[] for _ in range(self.T)]
        if cost.proximity:
            for a, b, name in evidence.touch:
                d, i, j = evidence.pairs[name]
                ramp = .07 * self.fps
                for t in range(a, b + 1):
                    w = min(1., (t - a + 1) / ramp, (b - t + 1) / ramp)
                    self.touch[t].append((i[t], j[t], d[t] + cost.gap_m, w * cost.proximity))

    def frame(self, t, qt, with_jac, coll_cutoff=collision.DISTMAX):
        fr = super().frame(t, qt, with_jac, coll_cutoff)
        self.crossing.apply(t, self.data, fr, with_jac)
        if self.legs is not None:
            self.legs.apply(t, self.data, fr, with_jac)
        if self.spin is not None:
            self.spin.observe(t, self.data, fr.bj if with_jac else None)
        if self.prominence is not None:
            self.prominence.observe(t, self.data, fr.bj if with_jac else None)
        self.trajectory[t] = self.data.xpos[self.end_bodies].ravel()
        if with_jac:
            self.jac[t] = fr.bj.jacp[self.end_bodies].reshape(-1, self.nv)
        cost = self.motion_cost
        if cost.base:
            e = self.data.xpos[self.body_ids[0]] - self.root[t]
            fr.point += .5 * cost.base * float(e @ e)
            if with_jac:
                J = fr.bj.jacp[self.body_ids[0]]
                fr.g += cost.base * (J.T @ e)
                fr.H += cost.base * (J.T @ J)
        if cost.height:
            dz = self.data.xpos[self.body_ids[0], 2] - self.root[t, 2]
            fr.point += .5 * cost.height * dz**2
            if with_jac:
                J = fr.bj.jacp[self.body_ids[0], 2]
                fr.g += cost.height * dz * J
                fr.H += cost.height * np.outer(J, J)
        if len(self.rot_bodies):
            axes = self.data.xmat[self.rot_bodies].reshape(-1, 3, 3).transpose(0, 2, 1).reshape(-1, 3)
            e = axes.ravel() - self.rot_goal[t]
            fr.point += .5 * float(self.rot_weight @ (e * e))
            if with_jac:
                J = kin.normal_jacobians(fr.bj, self.rot_ids, axes).reshape(-1, self.nv)
                fr.g += J.T @ (self.rot_weight * e)
                fr.H += J.T @ (self.rot_weight[:, None] * J)
        if cost.branch:
            # Soft per-joint cost on limited hinges. Its derivative is small near the seed.
            e = (qt[7:] - self.prior[t])[:, None]
            v, lam, slope = radial(e, self.trust[t] * cost.branch, .25, .04)
            fr.point += v
            if with_jac:
                fr.g[6:] += lam * e[:, 0]
                fr.H[self.hinge_dof, self.hinge_dof] += lam + slope * e[:, 0]**2
        if cost.reserve:
            e = qt[7:] - np.clip(qt[7:], *self.interior)
            fr.point += .5*cost.reserve*float(e @ e)
            if with_jac:
                fr.g[6:] += cost.reserve*e
                fr.H[self.hinge_dof, self.hinge_dof] += cost.reserve*(e != 0.)
        if cost.knee:
            e = np.minimum(qt[self.knee_pos], 0.)
            fr.point += .5*cost.knee*float(e @ e)
            if with_jac:
                fr.g[self.knee_dof] += cost.knee*e
                fr.H[self.knee_dof, self.knee_dof] += cost.knee*(e < 0.)
        w = self.motion_cost.direction
        if w:
            arm = self.data.xpos[self.arm_bodies]
            err = (arm[2:] - arm[:-2] - self.arm[t]).ravel()
            fr.point += .5 * w * float(err @ err)
            if with_jac:
                jac = fr.bj.jacp[self.arm_bodies]
                J = (jac[2:] - jac[:-2]).reshape(-1, self.nv)
                fr.g += w * (J.T @ err)
                fr.H += w * (J.T @ J)
        for i, j, d, weight in self.touch[t]:
            delta = fr.p_s[i] - fr.p_s[j]
            gap = np.linalg.norm(delta)
            if gap <= d:
                continue
            fr.point += .5 * weight * (gap - d)**2
            if with_jac:
                J = (delta / gap) @ (fr.J_s[i] - fr.J_s[j])
                fr.g += weight * (gap - d) * J
                fr.H += weight * np.outer(J, J)
        return fr

    def _pass(self, q, with_jac, delta, coll_cutoff):
        stages, c, terms = super()._pass(q, with_jac, delta, coll_cutoff)
        if self.prominence is not None:
            terms.point += self.prominence.apply(stages if with_jac else None)
        if self.arc is not None:
            cost, grad, diag = self.arc.evaluate(q[:, 7:], with_jac)
            terms.smooth += cost
            if with_jac:
                for i in np.flatnonzero(np.any(diag, axis=1)):
                    stages[i].g[6:] += grad[i]
                    stages[i].H[self.hinge_dof, self.hinge_dof] += diag[i]
        if self.temporal is not None:
            terms.smooth += .5 * np.sum((self.temporal-self.lam) * c**2)
        if self.spin is not None:
            residual, left, right = self.spin.residual(with_jac)
            value, g, h = velocity_loss(residual, 2., self.motion_cost.spin)
            if self.motion_cost.integral:
                extra, grad, diag = integrated_twist(residual, self.spin.observable, self.fps,
                                                     self.motion_cost.integral)
                value += extra
                g += grad
                h += diag
            terms.smooth += value
            if with_jac:
                rhs = np.divide(-g, h, out=np.zeros_like(g), where=h > 0.)
                for k in range(self.T-1):
                    add_interval(stages[k], left[k], right[k], rhs[k], h[k])
        if self.motion_cost.rate and self.T > 1:
            value, gradient, curvature = velocity_loss(np.diff(q[:, 7:], axis=0)*self.fps,
                                                        self.rates, self.motion_cost.rate)
            terms.smooth += value
            if with_jac:
                for k in range(self.T - 1):
                    h = curvature[k]
                    e = np.divide(-gradient[k], h, out=np.zeros_like(h), where=h > 0.)
                    add_interval(stages[k], self.vel_jac, self.vel_jac, e, h)
        if self.motion_cost.horizon_s > 0.:
            diff = self.travel - np.diff(self.trajectory, axis=0)
            terms.smooth += .5 * np.sum(self.travel_w * diff**2)
            if with_jac:
                for i in range(self.T - 1):
                    add_interval(stages[i], self.jac[i], self.jac[i + 1], diff[i], self.travel_w[i])
        return stages, c, terms

    def step_qp(self, stages, c, delta):
        if self.temporal is None:
            return super().step_qp(stages, c, delta)
        problem = ocp.OcpProblem(stages, c, self.temporal, self.hinge_dof, delta)
        return ocp.solve_step(problem, self.hp_cache)


# Solve all levels from the identified seed under the same mapping and clock.
COSTS = {
    "motion": MotionCost(Weights(12000., 24000., stance_xy=2400., stance_z=22000.,
                                 smoothness=3., root_smoothness=2.)),
    "precise": MotionCost(Weights(28000., 44000., stance_xy=4600., stance_z=35000.,
                                  smoothness=5., root_smoothness=3.), .028, 520., 5000.),
    "steady": MotionCost(Weights(10000., 18000., stance_xy=3600., stance_z=30000.,
                                 smoothness=7., root_smoothness=3.), .05, 550., 4200.),
    "body": MotionCost(Weights(32000., 64000., stance_xy=3800., stance_z=20000.,
                               smoothness=7., root_smoothness=3.), .036, 550., 4200.,
                       base=6400., pelvis=64., chest=80.),
}
COSTS["axis"] = replace(COSTS["body"], wrist_axis=12., ankle_axis=35.)
COSTS["prior"] = replace(COSTS["body"], branch=5.)
COSTS["guard"] = replace(COSTS["axis"], branch=5.)
COSTS["aware"] = replace(COSTS["prior"], bend=True)
COSTS["swing"] = replace(COSTS["guard"], bend=True)
COSTS["softarm"] = replace(COSTS["axis"], shoulder=.15)
COSTS["narrow"] = replace(COSTS["axis"], clearance=.002)
COSTS["balance"] = replace(COSTS["axis"], shoulder=.15, clearance=.002)
COSTS["guided"] = replace(COSTS["balance"], branch=5., bend=True)
COSTS["quiet"] = replace(COSTS["axis"], adaptive=4.)
COSTS["skin"] = replace(COSTS["axis"], skin=.3)
COSTS["tune"] = replace(COSTS["axis"], adaptive=4., skin=.3)
COSTS["match"] = replace(COSTS["tune"], base=10500., pelvis=95., chest=115., wrist_axis=22., ankle_axis=48.,
                         tracking=replace(COSTS["axis"].tracking, wrist=42000., ankle=80000.))
COSTS["height"] = replace(COSTS["body"], height=19200.)
COSTS["vertical"] = replace(COSTS["axis"], height=19200.)
COSTS["level"] = replace(COSTS["match"], height=15100.)
COSTS["rate"] = replace(COSTS["axis"], rate=.12)
COSTS["pace"] = replace(COSTS["match"], rate=.12)
COSTS["damped"] = replace(COSTS["match"], rate=.36)
COSTS["peaks"] = replace(COSTS["damped"], prominence=4500.)
COSTS["peaks2"] = replace(COSTS["damped"], prominence=15000.)
COSTS["shape"] = replace(COSTS["peaks2"], separate=True)
COSTS["flanks"] = replace(COSTS["peaks2"], hand_returns=6000.)
COSTS["arc"] = replace(COSTS["damped"], arc=10.)
COSTS["arc2"] = replace(COSTS["damped"], arc=36.)
COSTS["reserve"] = replace(COSTS["damped"], reserve=160.)
COSTS["order"] = replace(COSTS["damped"], crossing=6000.)
COSTS["overlap"] = replace(COSTS["damped"], topology=12000.)
COSTS["relation"] = replace(COSTS["damped"], crossing=6000., topology=12000.)
COSTS["relation2"] = replace(COSTS["damped"], crossing=6000., topology=48000.)
COSTS["relation3"] = replace(COSTS["relation2"], topology=160000.)
COSTS["signed"] = replace(COSTS["relation3"], separation=48000.)
COSTS["inside"] = replace(COSTS["damped"], topology=160000.)
# Test the interaction of event preservation, slow joint travel and joint clearance in this order.
# On a clip without a trusted forearm window, balanced is identical to flanks.
COSTS["balanced"] = replace(COSTS["signed"], prominence=15000., hand_returns=6000.)
COSTS["bounded"] = replace(COSTS["balanced"], arc=10.)
COSTS["interior"] = replace(COSTS["bounded"], reserve=160.)
COSTS["reserve80"] = replace(COSTS["bounded"], reserve=80.)
COSTS["spin"] = replace(COSTS["bounded"], spin=.36)
COSTS["spin2"] = replace(COSTS["bounded"], spin=1.44)
COSTS["returns"] = replace(COSTS["bounded"], separate=True)
COSTS["returns2"] = replace(COSTS["returns"], prominence=30000.)
COSTS["coupled"] = replace(COSTS["spin2"], reserve=80.)
COSTS["knees"] = replace(COSTS["coupled"], knee=240.)
COSTS["integral"] = replace(COSTS["coupled"], integral=12.)
# With fixed hips and ankles each pair of adjacent segment penalties contributes twice
# its precision to knee translation. Match that diagonal in the knee-position control.
COSTS["kneepos"] = replace(COSTS["coupled"], knee_position=800.)
COSTS["leg"] = replace(COSTS["coupled"], leg_segment=400.)
COSTS["integral-knee"] = replace(COSTS["kneepos"], integral=12.)
COSTS["integral-leg"] = replace(COSTS["leg"], integral=12.)
# Test position and orientation compensation separately after enabling leg-vector tracking.
COSTS["pelvis"] = replace(COSTS["integral-leg"], base=21000.)
COSTS["attitude"] = replace(COSTS["integral-leg"], pelvis=190., chest=230.)
COSTS["torso"] = replace(COSTS["attitude"], base=21000.)
COSTS["length"] = replace(COSTS["integral-leg"], leg_lengths=True)
COSTS["mismatch"] = replace(COSTS["integral-leg"], leg_mismatch=.04)
COSTS["length-weighted"] = replace(COSTS["length"], leg_mismatch=.04)
COSTS["posture"] = replace(COSTS["integral-leg"], base=16500., pelvis=165., chest=180.)
COSTS["edge"] = replace(COSTS["posture"], odd_extension=True)
COSTS["feet"] = replace(COSTS["edge"], ankle_axis=80.)
COSTS["glide"] = replace(COSTS["feet"], contact_s=.018)
COSTS["light"] = replace(COSTS["feet"], tracking=replace(COSTS["feet"].tracking, contact=.15))
COSTS["glide-light"] = replace(COSTS["glide"], tracking=replace(COSTS["glide"].tracking, contact=.15))
# Control for the exact same hierarchy initialization and 16-step SQP allowance. Use native ROTO
# weights plus only the direct soft position terms of the combined motion solver.
COSTS["position"] = MotionCost(Weights(42000., 80000.), horizon_s=0., direction=0., proximity=0.)


def endpoint_precision(cost, factor):
    """Vary only the endpoint position term. Keep the velocity precision w * horizon² fixed."""
    if not np.isfinite(factor) or factor <= 0.:
        raise ValueError("expected a positive precision multiplier")
    w = cost.tracking
    return replace(cost, tracking=replace(w, wrist=w.wrist*factor, ankle=w.ankle*factor),
                   horizon_s=cost.horizon_s / np.sqrt(factor))


for _name in ("position", "edge", "feet", "glide"):
    COSTS[_name+"-half"] = endpoint_precision(COSTS[_name], .5)
    COSTS[_name+"-double"] = endpoint_precision(COSTS[_name], 2.)


def ablations(cost):
    """Remove one term at a time, leaving the measured seed, clock, references and SQP budget unchanged."""
    w = cost.tracking
    variants = {
        "soft": replace(cost, tracking=replace(w, floor=1.)),
        "velocity": replace(cost, horizon_s=0.),
        "direction": replace(cost, direction=0.),
        "proximity": replace(cost, proximity=0.),
        "support": replace(cost, tracking=replace(w, stance_xy=0., stance_z=0.)),
        "smoothing": replace(cost, tracking=replace(w, smoothness=1., root_smoothness=1.)),
    }
    if cost.base or cost.chest or cost.pelvis:
        variants.update(body=replace(cost, base=0., height=0., pelvis=0., chest=0.),
                        base=replace(cost, base=0., height=0.), orientation=replace(cost, pelvis=0., chest=0.))
    if cost.wrist_axis or cost.ankle_axis:
        variants.update(axis=replace(cost, wrist_axis=0., ankle_axis=0.))
    if cost.branch:
        variants.update(prior=replace(cost, branch=0., bend=False))
    if cost.bend:
        variants.update(bend=replace(cost, bend=False))
    if cost.clearance != .010:
        variants.update(narrow=replace(cost, clearance=.010))
    if cost.shoulder != 1.:
        variants.update(softarm=replace(cost, shoulder=1.))
    if cost.skin != 1.:
        variants.update(skin=replace(cost, skin=1.))
    if cost.adaptive:
        variants.update(adaptive=replace(cost, adaptive=0.))
    if cost.height:
        variants.update(height=replace(cost, height=0.))
    if cost.rate:
        variants.update(rate=replace(cost, rate=0.))
    if cost.prominence:
        variants.update(prominence=replace(cost, prominence=0., separate=False, hand_returns=0.))
    if cost.hand_returns:
        variants.update(returns=replace(cost, hand_returns=0.))
    if cost.separate:
        variants.update(separate=replace(cost, separate=False))
    if cost.arc:
        variants.update(arc=replace(cost, arc=0.))
    if cost.reserve:
        variants.update(reserve=replace(cost, reserve=0.))
    if cost.crossing:
        variants.update(crossing=replace(cost, crossing=0.))
    if cost.topology:
        variants.update(topology=replace(cost, topology=0.))
    if cost.separation:
        variants.update(separation=replace(cost, separation=0.))
    if cost.spin:
        variants.update(spin=replace(cost, spin=0.))
    if cost.knee:
        variants.update(knee=replace(cost, knee=0.))
    if cost.integral:
        variants.update(integral=replace(cost, integral=0.))
    if cost.knee_position:
        variants.update(kneepos=replace(cost, knee_position=0.))
    if cost.leg_segment:
        variants.update(leg=replace(cost, leg_segment=0., leg_lengths=False, leg_mismatch=0.))
    if cost.leg_lengths:
        variants.update(length=replace(cost, leg_lengths=False))
    if cost.leg_mismatch:
        variants.update(mismatch=replace(cost, leg_mismatch=0.))
    if cost.odd_extension:
        variants.update(edge=replace(cost, odd_extension=False))
    if cost.contact_s:
        variants.update(filter=replace(cost, contact_s=0.))
    return variants


for _name, _value in list(COSTS.items()):
    COSTS.update({_name + "-no-" + k: v for k, v in ablations(_value).items()})
