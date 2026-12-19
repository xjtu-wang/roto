"""Development diagnostics for large arm excursions in otherwise slow source windows."""
import numpy as np

from .constraints import Tasks
from .verify import CHAINS, angle


def interval(event, time_s):
    end = event["peak"]
    length = event["value"] / event["evidence"]["rate"]
    t = time_s[end] - length
    start = int(np.argmin(np.abs(time_s - t)))
    if start >= end or abs(time_s[start] - t) > 1.e-6:
        raise ValueError("inconsistent branch interval")
    return start, end


def motion_evidence(v, e):
    """Report actual per-frame travel inside the interval, including out-and-back motion."""
    i, j = interval(e, v.t)
    part = e["part"]
    _, source = CHAINS[part]
    points = v.motion.joints[i:j + 1, source]
    frames = v.motion.frames[i:j + 1, source]
    dt = np.diff(v.t[i:j + 1])
    path = np.linalg.norm(np.diff(points, axis=0), axis=2)
    angular = angle(frames[:-1], frames[1:])
    return dict(first=i, last=j, part=part, joint=e["evidence"]["joint"],
                source_tip_travel_m=path[:, -1].sum(), source_max_m_s=(path / dt[:, None]).max(),
                source_max_rad_s=(angular / dt[:, None]).max(), source_angular_path=angular.sum(0).max(),
                source_net_m_s=e["evidence"]["human_speed"], source_net_rad_s=e["evidence"]["human_angular_speed"])


def travel(v, e, q):
    """Track the same hinge, plus the worst equal-duration excursion nearby, to catch displaced peaks."""
    i, j = interval(e, v.t)
    column = v.g.model.joint(e["evidence"]["joint"]).qposadr[0]
    x = q[:, column]
    radius = round(.4 * v.fps)
    left, right = max(0, i - radius), min(len(x), j + radius + 1)
    d = np.abs(x[left + j - i:right] - x[left:right - (j - i)])
    return dict(excursion_rad=abs(x[j] - x[i]), nearby_rad=d.max(), nearby_start=left + int(d.argmax()),
                rate_rad_s=np.max(np.abs(np.diff(x[i:j + 1])) / np.diff(v.t[i:j + 1])))


def slow_arm(v, e):
    """Reject rapid out-and-back motions and noisy source rotations before a diagnostic trial."""
    if not e["part"].endswith("_arm"):
        return False
    ev = motion_evidence(v, e)
    return bool(ev["source_max_m_s"] < .85 and ev["source_max_rad_s"] < 2. * v.cfg.source_rate)


def arm_metrics(v, e, first, last):
    """Include every same-duration interval affected by the trial, including both seams."""
    i, j = interval(e, v.t)
    a, b = max(0, first - (j - i)), min(len(v.t), last + (j - i) + 1)
    q = v.r.q[a:b, v.g.model.joint(e["evidence"]["joint"]).qposadr[0]]
    amount = np.abs(q[j - i:] - q[:i - j])
    side = int(e["part"].startswith("right"))
    wrist = v.traces["end_mm"][first:last + 1, side]
    return dict(**travel(v, e, v.r.q), window_rad=amount.max(), window_start=a + int(amount.argmax()),
                wrist_p95_mm=np.percentile(wrist, 95), wrist_max_mm=wrist.max())


def cautions(before, after):
    """Treat a small change at the trigger, a migrated excursion or a lost wrist target as inconclusive."""
    reasons = []
    for key in ("excursion_rad", "window_rad"):
        if before[key] - after[key] < max(.15, .10 * before[key]):
            reasons.append("insufficient_change:" + key)
    for key in ("wrist_p95_mm", "wrist_max_mm"):
        if after[key] - before[key] > 4.:
            reasons.append("local_regression:" + key)
    return reasons


class ArmTasks(Tasks):
    """One extra chain-local first-difference penalty, with the same wrist target in every control."""
    def __init__(self, refiner, report, part, weight):
        r = refiner
        super().__init__(r.sv, r.v, r.begin, r.end, r.modules, report)
        side = part.split("_")[0]
        self.name = side + "_wrist_yaw_link"
        mask = self.sv.body_names == self.name
        self.target = self.sv.targets[:, mask].mean(1)
        self.local = self.sv.slot_local[mask].mean(0)
        self.joints = np.asarray(CHAINS[part][0])
        self.matrix = np.eye(self.sv.nv)[self.joints + 6]
        self.weight = weight

    def eval(self, q, linear):
        super().eval(q, linear)
        D = self.sv.nv
        for t, goal in enumerate(self.target):
            p, jac = self.fk.point(t, self.name, self.local)
            self.ls([(t * D, jac)], goal - p, 900.)
            if t and self.weight:
                # All seven hinges are limited. Retain the signed, unwrapped physical travel.
                diff = q[t, self.joints + 7] - q[t - 1, self.joints + 7]
                scale = (self.sv.fps / 30.) ** 2
                self.ls([((t - 1) * D, -self.matrix), (t * D, self.matrix)], -diff, self.weight * scale)
        return self.value, self.rows
