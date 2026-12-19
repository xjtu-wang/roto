"""Frozen full-clip acceptance checks. All evidence comes from human.npz, MJCF and the exported trajectory."""
import hashlib
from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from .evidence import Evidence, Policy, derivative, forearm_depth, pair_distances, phase_curves, smooth, spans
from .files import clean
from .replay import SIDES, Geometry
from .source import file_hash
from .trajectory import acceleration

CHAINS = {
    "left_arm": ((15, 16, 17, 18, 19, 20, 21), (16, 18, 20)),
    "right_arm": ((22, 23, 24, 25, 26, 27, 28), (17, 19, 21)),
    "left_leg": ((0, 1, 2, 3, 4, 5), (1, 4, 7)),
    "right_leg": ((6, 7, 8, 9, 10, 11), (2, 5, 8)),
    "waist": ((12, 13, 14), (0, 6, 9)),
}


def validate_g1(model):
    """The chain indices above refer to this particular joint layout."""
    sides = ("left", "right")
    leg = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    arm = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
    joints = [f"{s}_{j}" for s in sides for j in leg] + ["waist_yaw", "waist_roll", "waist_pitch"]
    joints.extend(f"{s}_{j}" for s in sides for j in arm)
    if [model.joint(i).name for i in range(1, model.njnt)] != [n + "_joint" for n in joints]:
        raise ValueError("chain and sole verification requires the G1 joint layout")


def percentile(x, p):
    return float(np.percentile(x, p)) if np.size(x) else None


def duration(times, mask):
    """Seconds above threshold by midpoint cells on the actual, possibly nonuniform, check grid."""
    return float(np.diff(times) @ (.5 * (mask[:-1].astype(float) + mask[1:])))


def angle(a, b):
    x = np.swapaxes(a, -1, -2) @ b
    return np.linalg.norm(Rotation.from_matrix(x.reshape(-1, 3, 3)).as_rotvec(), axis=-1).reshape(x.shape[:-2])


def branch_signal(joint, source, source_rot, robot, time, cfg):
    """A large limited-hinge excursion unsupported by human segment rotation and translation.

    Return the strongest interval ending at each frame, with its evidence. A high joint speed alone is insufficient.
    """
    n = len(time)
    score = np.zeros(n)
    details = np.zeros((n, 9))
    for span in (1, 3, 6, 10, 15):
        if n <= span:
            continue
        dt = time[span:] - time[:-span]
        def speed(x):
            return np.linalg.norm(x[span:] - x[:-span], axis=-1) / dt[:, None]
        s, r = speed(source), speed(robot)
        rad = angle(source_rot[:-span], source_rot[span:]) / dt[:, None]
        delta = np.abs(joint[span:] - joint[:-span])
        first, second = np.sort(delta, axis=1)[:, -2:].T[::-1]
        rate = first / dt
        # The endpoint and intermediate segment must both be quiet on the source. A robot elbow displacement with
        # a quiet wrist is evidence for compensation. Wrist-only reorientations are visible in source_rot too.
        quiet = (s.max(1) < .85) & (rad.max(1) < cfg.source_rate)
        compensation = (second > .42) | (r[:, 1] > s[:, 1] + .35) | (first > 2.1)
        suspect = quiet & (r[:, -1] < .85) & compensation & (rate > cfg.branch_rate)
        z = np.where(suspect, first, 0.)
        keep = z > score[span:]
        score[span:][keep] = z[keep]
        details[span:][keep] = np.column_stack([np.arange(n - span), rate, second, s.max(1), rad.max(1),
                                               r[:, -1], r[:, 1], delta.argmax(1), first])[keep]
    return score, details


class Verifier:
    """One reusable geometry instance per worker. No solver settings, costs or solver logs enter a decision."""
    def __init__(self, robot, motion, cfg=Policy(), geometry=None):
        self.cfg, self.robot, self.motion = cfg, robot, motion
        self.g = geometry or Geometry(robot)
        validate_g1(self.g.model)
        self.evidence = Evidence(motion, robot, cfg)
        self.t, self.fps = motion.time, motion.source.fps
        self.id = motion.meta["record"]["id"]
        self.model_hash = file_hash(robot.model_path)

    def add(self, kind, part, a, b, peak, value, severity, evidence, confidence=.95):
        a, b, peak = int(a), int(b), int(peak)
        key = f"{self.id}/{kind}/{part}/{a}/{b}/{peak}/{evidence.get('sample', '')}"
        event = dict(id=hashlib.sha256(key.encode()).hexdigest()[:16], clip=self.id, kind=kind, part=part,
                     start=a, stop=b, peak=peak, source_frame=self.motion.source_frame[peak],
                     time_s=self.t[peak], value=float(value), severity=severity, confidence=confidence,
                     evidence=evidence, review="pending", repair="untried")
        self.events.append(event)

    def check(self, file):
        self.events, self.metrics, self.traces = [], {}, {}
        self.r = r = self.g.replay(file, self.motion, self.cfg)
        self.traces.update(time=self.t, qpos=r.q, qvel=r.v, robot_pos=r.positions, robot_rot=r.rotations,
                           slots=r.slots.astype(np.float32), soles=r.soles, source_soles=self.evidence.soles,
                           support=self.evidence.confidence, samples=r.samples, ground_m=r.low, gap_m=r.gap,
                           pair=r.pair, witness=r.witness, ground_point=r.ground_point)
        self.geometry_checks()
        self.movement()
        self.feet()
        self.semantics()
        self.events.sort(key=lambda e: (e["start"], e["kind"], e["part"]))
        unresolved = any(e["severity"] in ("severe", "defect") for e in self.events)
        status = "failed" if unresolved else ("review" if self.events or not self.evidence.known else "pass")
        return clean(dict(clip=self.id, status=status, frames=len(self.t), duration_s=self.t[-1],
                          source_floor_known=self.evidence.known, scene=self.motion.meta["record"].get("scene"),
                          policy=self.cfg.fingerprint, model_sha256=self.model_hash, export_sha256=file_hash(file),
                          metrics=self.metrics, events=self.events, supports=self.supports, peaks=self.peaks,
                          source_contacts=self.evidence.touch, source_orders=self.evidence.order))

    def geometry_checks(self):
        r, c, m, g = self.r, self.cfg, self.metrics, self.g
        # Link the times to nearest playback frames but retain fractional witnesses in the event.
        for name, error, tol in (("ground", -r.low * 1000., c.ground_mm),
                                 ("self", -r.gap * 1000., c.collision_mm)):
            if name == "ground" and not self.evidence.flat:
                m[name + "_max_mm"] = m[name + "_seconds"] = None
                continue
            m[name + "_max_mm"] = max(float(error.max()), 0.)
            m[name + "_seconds"] = duration(r.times, error > tol)
            m[name + "_frame_max_mm"] = max(float(error[r.samples % 1 == 0].max()), 0.)
            for (kind, ix), (depth, where) in r.penetrations.items():
                if kind != name:
                    continue
                for i, j in spans(depth > tol):
                    t = int(i + depth[i:j + 1].argmax())
                    if name == "ground":
                        part = g.names[ix]
                    else:
                        part = "/".join(g.names[b] for b in g.pairs.body_pairs[ix])
                    seg = r.times[max(i - 1, 0):j + 2]
                    mask = np.arange(max(i - 1, 0), min(j + 2, len(r.times)))
                    self.add(name, part, np.floor(r.samples[i]), np.ceil(r.samples[j]), np.rint(r.samples[t]),
                             depth[t], "severe", dict(depth_mm=depth[t], sample=r.samples[t], nearest_m=where[t],
                             start_fraction=r.samples[i], end_fraction=r.samples[j], tolerance_mm=tol,
                             duration_s=duration(seg, (mask >= i) & (mask <= j)), between=bool(r.samples[t] % 1)))
        m["interpolated_checks"] = len(r.samples) - len(r.q)
        for name, err in g.limits(r.q, r.v).items():
            m[name + "_max"] = err.max(initial=0.)
            tol = c.speed_tol if name == "velocity" else c.limit_rad
            for j in np.flatnonzero((err > tol).any(0)):
                for a, b in spans(err[:, j] > tol):
                    k = a + int(err[a:b + 1, j].argmax())
                    part = g.model.joint(int(j + 1)).name if name != "tendon" else f"tendon_{j}"
                    self.add(name, part, a, b, k, err[k, j], "severe", dict(excess=err[k, j], tolerance=tol))

    def body_points(self):
        def both(body):
            return self.r.positions[:, [self.g.names.index(side + "_" + body + "_link") for side in SIDES]]
        return (both("hip_pitch"), both("knee"), both("ankle_roll"),
                both("shoulder_roll"), both("elbow"), both("wrist_yaw"))

    def movement(self):
        r, x, c, m = self.r, self.motion.joints, self.cfg, self.metrics
        hips, knees, ankles, shoulders, elbows, wrists = self.body_points()
        leg, arm = (hips, knees, ankles), (shoulders, elbows, wrists)
        quiet_v, quiet_a, source_fast = [], [], []
        joint_acc = np.zeros_like(r.v[:, 6:])
        if len(self.t) > 2:
            joint_acc[1:-1] = acceleration(r.v[1:, 6:], np.diff(self.t))
        self.traces["joint_acc"] = joint_acc
        for part, (idx, src) in CHAINS.items():
            if part == "waist":
                robot = np.stack((hips.mean(1), r.positions[:, self.g.names.index("torso_link")],
                                  shoulders.mean(1)), axis=1)
            else:
                side = int(part.startswith("right"))
                robot = np.stack([p[:, side] for p in (arm if part.endswith("arm") else leg)], axis=1)
            frames = self.motion.frames[:, src]
            source = x[:, src]
            severity, details = branch_signal(r.q[:, 7:][:, idx], source, frames, robot, self.t, c)
            self.traces[part + "_branch"] = severity
            for a, b in spans(severity >= c.branch_rad, gap=2):
                k = a + int(severity[a:b + 1].argmax())
                row = details[k]
                joint = self.g.model.joint(int(idx[int(row[7])] + 1)).name
                self.add("branch", part, int(details[a:b + 1, 0][severity[a:b + 1] > 0].min()), b, k,
                         severity[k], "review", dict(hypothesis="branch change", joint=joint, rate=row[1],
                         other_travel_rad=row[2], human_speed=row[3], human_angular_speed=row[4],
                         robot_end_speed=row[5], robot_mid_speed=row[6], travel_rad=row[8]), .85)
            active = np.linalg.norm(derivative(source, self.t), axis=-1).max(1)
            omega = np.zeros(len(self.t))
            if len(self.t) > 1:
                omega[1:] = angle(frames[:-1], frames[1:]).max(1) / np.diff(self.t)
                omega[0] = omega[1]
            self.traces[part + "_source_speed"] = active
            self.traces[part + "_source_angular"] = omega
            source_fast.append(active.max())
            quiet = (smooth(active, self.fps, .07) < c.quiet_m_s) & (smooth(omega, self.fps, .07) < 1.2)
            speed = r.v[:, 6:][:, idx]
            residual = speed - smooth(speed, self.fps, .075)
            quiet_v.extend(residual[quiet].ravel())
            amax = np.abs(joint_acc[:, idx]).max(1)
            quiet_a.extend(amax[quiet])
            self.traces[part + "_quiet"] = quiet
            for a, b in spans(quiet & (amax > c.jitter_rad_s2), gap=2, min_len=2):
                k = a + int(amax[a:b + 1].argmax())
                self.add("jitter", part, a, b, k, amax[k], "defect",
                         dict(acceleration=amax[k], human_speed=active[k], human_angular_speed=omega[k]), .85)
        m["quiet_rms_rad_s"] = np.sqrt(np.mean(np.square(quiet_v))) if quiet_v else None
        m["quiet_acc_p95"] = percentile(quiet_a, 95)
        m["fastest_source_m_s"] = max(source_fast)
        m["branch_candidates"] = sum(e["kind"] == "branch" for e in self.events)
        m["joint_speed_max"] = np.abs(r.v[:, 6:]).max()
        m["joint_acc_max"] = np.abs(joint_acc).max()
        # Endpoints are the centres of the same bound surface patches, not mismatched robot and anatomical origins.
        names = self.robot.slots["body_names"]
        keys = [side + "_" + body + "_link" for body in ("wrist_yaw", "ankle_roll") for side in SIDES]
        ids = [names == k for k in keys]
        err = np.stack([np.linalg.norm((r.slots - self.motion.source.targets)[:, i].mean(1), axis=1) for i in ids], 1)
        self.traces["end_mm"] = err * 1000.
        for j, name in enumerate(keys):
            mm = err[:, j] * 1000.
            for a, b in spans(mm > c.endpoint_mm, min_len=max(1, int(np.ceil(c.endpoint_seconds * self.fps)))):
                peak = a + int(mm[a:b + 1].argmax())
                self.add("endpoint", name, a, b, peak, mm[peak], "defect",
                         dict(error_mm=mm[peak], tolerance_mm=c.endpoint_mm,
                              source=self.motion.source.targets[peak, ids[j]].mean(0),
                              actual=r.slots[peak, ids[j]].mean(0)))
        m["end_p50_mm"], m["end_p95_mm"] = np.percentile(err * 1e3, [50, 95])

    def feet(self):
        c, m, e = self.cfg, self.metrics, self.evidence
        positive, absolute, added = [], [], []
        self.supports = []
        for s in e.contacts:
            interval = slice(s.start, s.stop + 1)
            h = e.soles[interval, s.foot, s.corner]
            p = self.r.soles[interval, s.foot, s.corner]
            src, rob = h[:, :2] - h[0, :2], p[:, :2] - p[0, :2]
            h_dist, r_dist = np.linalg.norm(src, axis=1), np.linalg.norm(rob, axis=1)
            extra = np.maximum(r_dist - h_dist, 0.) * 100.
            mismatch = np.linalg.norm(rob - src, axis=1) * 100.
            ft = np.maximum(p[:, 2], 0.) * 1000.
            detail = dict(**asdict(s), part=s.part, float_p95_mm=np.percentile(ft, 95), raw_cm=r_dist.max() * 100.,
                          added_cm=extra.max(), residual_cm=mismatch.max(), source_cm=h_dist.max() * 100.,
                          drift_xy_cm=(rob[-1] - src[-1]) * 100.)
            self.supports.append(detail)
            if s.confidence < .7:
                continue
            positive.extend(ft)
            absolute.append(detail["raw_cm"])
            added.append(detail["added_cm"])
            for kind, series, threshold in (("float", ft, c.float_mm), ("slip", extra, c.slide_cm),
                                             ("slide_direction", mismatch, c.slide_cm * 1.5)):
                if kind == "slide_direction" and s.mode != "slide":
                    continue
                for i, j in spans(series > threshold, min_len=max(2, round(.095 * self.fps))):
                    pk = i + int(series[i:j + 1].argmax())
                    self.add(kind, s.part, i + s.start, j + s.start, pk + s.start, series[pk], "defect",
                             dict(**detail, threshold=threshold, peak_drift_xy_cm=(rob[pk] - src[pk]) * 100.),
                             s.confidence)
        m["float_p95_mm"] = percentile(positive, 95)
        m["support_count"] = len(absolute)
        m["slip_cm"] = np.mean(absolute) if absolute else None
        m["added_cm"] = np.mean(added) if added else None
        m["added_max_cm"] = max(added, default=None)
        m["support_losses"] = sum(e["kind"] == "float" for e in self.events)
        m["contact_uncertain"] = sum(s.mode == "uncertain" for s in e.contacts)

    def semantics(self):
        c, m, e = self.cfg, self.metrics, self.evidence
        hip, _, _, shoulder, elbow, wrist = self.body_points()
        curves = phase_curves(self.r.soles, hip.mean(1), shoulder, wrist, self.t)
        self.peaks = []
        for p in e.peaks:
            # Locate a peak inside the frozen source window. Compare prominence relative to its own local baseline.
            y = smooth(curves[p.kind], self.fps)
            radius = max(1, round(self.fps * c.peak_s))
            start, stop = max(p.start, p.frame - radius), min(p.stop, p.frame + radius)
            if p.kind == "turn":
                value = y[p.stop] - y[0]
                sign = np.sign(smooth(e.curves["turn"], self.fps)[p.stop] - e.curves["turn"][0])
                value, k = sign * value, p.frame
            else:
                k = int(start + np.argmax(y[start:stop + 1]))
                base = max(y[p.start:k + 1].min(), y[k:p.stop + 1].min())
                value = max(0., y[k] - base)
            ratio = value / p.value
            detail = dict(**asdict(p), robot=value, ratio=ratio, delay_ms=1e3 * (self.t[k] - self.t[p.frame]),
                          robot_frame=k, missing=max(0., p.value - value))
            self.peaks.append(detail)
            if ratio < c.peak_ratio:
                self.add("peak", p.kind, start, stop, p.frame, 1 - ratio, "defect", detail, .85)
        m["peak_count"] = len(self.peaks)
        m["retention"] = percentile([p["ratio"] for p in self.peaks], 50)
        m["peak_pass_rate"] = (np.mean([p["ratio"] >= c.peak_ratio for p in self.peaks]) if self.peaks else None)
        m["phase_ms"] = percentile([abs(p["delay_ms"]) for p in self.peaks if p["kind"].endswith("speed")], 50)
        depth, gap, _, _ = forearm_depth(shoulder, elbow, wrist, hip.mean(1))
        self.traces.update(source_depth=e.depth, robot_depth=depth, robot_cross_gap=gap)
        for a, b, sign in e.order:
            wrong = (sign * depth[a:b + 1] < -c.order_m) & (gap[a:b + 1] < .085)
            lost = gap[a:b + 1] > .13
            for kind, mask in (("order", wrong), ("cross_lost", lost)):
                for i, j in spans(mask, min_len=max(2, int(.1 * self.fps))):
                    severity = -sign * depth if kind == "order" else gap
                    k = a + i + int(severity[a + i:a + j + 1].argmax())
                    self.add(kind, "forearms", a + i, a + j, k, severity[k] * 1000., "defect",
                             dict(human_m=e.depth[k], robot_m=depth[k], projected_m=gap[k], sign=sign), .85)
        # Compare nonadjacent patches on the same binding. Ambiguous contact is a review item.
        robot_pairs = pair_distances(self.r.slots, self.robot)
        for a, b, part in e.touch:
            src, measured = e.pairs[part][0], robot_pairs[part][0]
            loss = measured - src
            for i, j in spans(loss[a:b + 1] > c.lost_m, min_len=max(3, int(.12 * self.fps))):
                k = a + i + int(loss[a + i:a + j + 1].argmax())
                self.add("touch", part, a + i, a + j, k, loss[k] * 1000., "defect",
                         dict(source_mm=src[k] * 1000., actual_mm=measured[k] * 1000.), .8)
        m["order_errors"] = sum(ev["kind"] == "order" for ev in self.events)
        m["order_windows"] = len(e.order)
        m["touch_windows"] = len(e.touch)
        m["touch_losses"] = sum(ev["kind"] == "touch" for ev in self.events)
