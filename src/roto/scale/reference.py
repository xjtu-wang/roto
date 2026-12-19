"""Independent, document-inspired reference. The team's implementation and numerical settings are unavailable.

This is a sensitivity control, not a performance claim about the team's software. All inferred precisions and
budgets are local choices. The primary matched comparator runs ROTO on the very same team-scale reference.
"""
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation

from .. import kin, ocp
from ..quality.evidence import unit
from ..quality.files import dump, export, load
from ..quality.source import file_hash
from ..retarget import Solver, SqpConfig, problem_from_source
from ..retarget.clip import versions, write_npz
from .study import execute, input_motion, parser, records, robot
from .targets import BODIES, JOINT_IDS, construct


@dataclass(frozen=True)
class Settings:
    seed: int = 929
    starts: int = 32
    first_iters: int = 12
    refine_first: int = 8
    period: int = 4
    restarts: int = 4
    arm_iters: int = 8
    arm_std: float = .32
    orientation_s: float = .05
    priority: float = 40.
    upper: float = 4.
    continuity: float = 4.
    geometry: float = 2e6
    wrist: float = 12000.
    ankle: float = 24000.
    smooth: float = 10.
    iterations: int = 30


def banded_step(H, g, hinges, smooth, damping):
    """Solve the LM system with exact hinge second differences. Blocks span at most two neighbours."""
    T, D = g.shape
    n = T * D
    A = np.zeros((2 * D + 1, n))
    row, col = np.tril_indices(D)
    off = D * np.arange(T)[:, None]
    A[row-col, off + col] = H[:, row, col]
    A[0] += damping
    grad = g.ravel().copy()
    idx = off[:-2] + np.arange(6, D)
    dd = np.diff(hinges, n=2, axis=0)
    for i, a in enumerate((1., -2., 1.)):
        grad[idx + i * D] += (smooth * a) * dd
        for j, b in enumerate((1., -2., 1.)):
            if j >= i:
                A[(j - i) * D, idx + i * D] += smooth * a * b
    return solveh_banded(A, -grad, lower=True, overwrite_ab=True).reshape(T, D)


class Hierarchy:
    """Three elastic priorities on one tangent step. Re-evaluate FK only after all levels have been solved."""
    def __init__(self, r, mapping, cfg=Settings()):
        self.cfg = cfg
        self.sv = sv = Solver(problem_from_source(mapping.motion.source, r), SqpConfig(coll_margin=.001))
        self.body = np.array([sv.model.body(n).id for n in BODIES])
        self.target = mapping.xyz[:, JOINT_IDS]
        self.rot = mapping.filtered_rotations(cfg.orientation_s)
        self.arm = unit(self.target[:, 10:12] - self.target[:, 8:10])
        self.cache = ocp.DenseCache()
        self.seed = np.random.default_rng(cfg.seed)
        # Square roots of precisions. Positions use metres. R is fit with half the squared chordal distance.
        self.wp = np.sqrt([6400., 0., 180., 180., 400., 400., cfg.ankle, cfg.ankle,
                          140., 140., 260., 260., cfg.wrist, cfg.wrist])
        self.wr = np.sqrt(.5 * np.array([64., 80., 2., 2., 3., 3., 35., 35., 2., 2., 0., 0., 12., 12.]))
        self.order = np.argsort(np.repeat([0, 0, 2, 2, 2, 2, 0, 0, 2, 2, 2, 2, 1, 1], 12), kind="stable")
        self.smooth = cfg.smooth * (sv.fps / 30.) ** 4
        self.bad = 0

    def tasks(self, t, fr, direction):
        sv, d = self.sv, self.sv.data
        p = d.xpos[self.body]
        R = d.xmat[self.body].reshape(-1, 3, 3).transpose(0, 2, 1).copy()
        wp, wr = self.wp, self.wr
        out = np.empty((14, 4, 3))
        out[:, 0] = (p - self.target[t]) * wp[:, None]
        out[:, 1:] = (R - self.rot[t].transpose(0, 2, 1)) * wr[:, None, None]
        e = out.reshape(-1)[self.order]
        J = None
        if fr.bj is not None:
            jac = np.empty((14, 4, 3, sv.nv))
            jac[:, 0] = fr.bj.jacp[self.body] * wp[:, None, None]
            Jr = kin.normal_jacobians(fr.bj, np.repeat(self.body, 3), R.reshape(-1, 3))
            jac[:, 1:] = Jr.reshape(14, 3, 3, sv.nv) * wr[:, None, None, None]
            J = jac.reshape(-1, sv.nv)[self.order]
        if direction:
            u = unit(p[10:12] - p[8:10])
            weight = np.sqrt(self.cfg.upper)
            e = np.insert(e, 72, (weight * (u - self.arm[t])).ravel())
            if J is not None:
                jac = fr.bj.jacp[self.body[10:12]] - fr.bj.jacp[self.body[8:10]]
                length = np.linalg.norm(p[10:12] - p[8:10], axis=-1)
                deriv = (np.eye(3) - u[..., None] * u[:, None]) @ jac / length[:, None, None]
                J = np.vstack((J[:72], weight * deriv.reshape(-1, sv.nv), J[72:]))
        return e, J

    def update(self, t, q):
        sv = self.sv
        fr = sv.frame(t, q, True, .04)
        e, J = self.tasks(t, fr, True)
        lb, ub = sv.hinge_box(q[7:])
        delta = .35
        C, rhs, _ = sv.ground_rows(fr, *ocp.box(lb, ub, delta))
        ten, low = sv.tendon_rows(q[7:])
        active = fr.dist < .03
        st = ocp.Stage(np.eye(sv.nv), np.zeros(sv.nv), lb, ub, C, rhs, fr.grad[active],
                       sv.margin[active] - fr.dist[active], np.full(active.sum(), 1e4), C_ten=ten, l_ten=low)
        protect = np.zeros_like(st.H)
        keep = np.zeros_like(st.g)
        damp = np.eye(sv.nv) * .6
        dq = np.zeros(sv.nv)
        for a, b in ((0, 48), (48, 78), (78, len(e))):
            normal = J[a:b].T @ J[a:b]
            st.H = damp + protect + normal
            st.g = J[a:b].T @ e[a:b] - keep
            status, step, _ = ocp.solve_frame_qp(st, delta, self.cache)
            if status:
                self.bad += 1
                break
            dq = step
            protect += self.cfg.priority * normal
            keep += self.cfg.priority * (normal @ step)
        trial = kin.integrate(sv.model, q[None], dq[None])[0]
        trial[7:] = sv.clip_hinges(trial[7:])
        return trial

    def score(self, t, q, prev=None):
        sv, c = self.sv, self.cfg
        fr = sv.frame(t, q, False, .01)
        e, _ = self.tasks(t, fr, True)
        floor = np.minimum(fr.gp.d - sv.cfg.ground_margin, 0.)
        self_gap = np.minimum(fr.dist - sv.margin, 0.)
        loss = e @ e + c.geometry * (floor @ floor + self_gap @ self_gap)
        if prev is not None:
            loss += c.continuity * np.sum((q[7:] - prev[7:]) ** 2)
        return float(loss)

    def start(self):
        sv, rng, c = self.sv, self.seed, self.cfg
        q0 = np.zeros(sv.model.nq)
        q0[:3] = self.target[0, 0]
        q0[3:7] = Rotation.from_matrix(self.rot[0, 0]).as_quat(scalar_first=True)
        best = np.inf
        selected = 0
        for i in range(c.starts):
            q = q0.copy()
            if i:
                q[7:] = sv.clip_hinges(rng.uniform(sv.hinge_lo, sv.hinge_hi))
            for _ in range(c.first_iters):
                q = self.update(0, q)
            score = self.score(0, q)
            if score < best:
                first, selected, best = q, i, score
        for _ in range(c.refine_first):
            first = self.update(0, first)
        poses = [first]
        switches = []
        for t in range(1, sv.T):
            prev = poses[-1]
            chosen = self.update(t, prev)
            if t % c.period == 0:
                best, pick = self.score(t, chosen, prev), 0
                low, high = sv.hinge_lo[15:], sv.hinge_hi[15:]
                for i in range(c.restarts):
                    q = prev.copy()
                    centre = prev[22:] if i < c.restarts // 2 else .5 * (low + high)
                    q[22:] = np.clip(centre + rng.normal(0., c.arm_std, len(low)), low, high)
                    for _ in range(c.arm_iters):
                        q = self.update(t, q)
                    cost = self.score(t, q, prev)
                    if cost < best:
                        chosen, best, pick = q, cost, i+1
                if pick:
                    switches.append((t, pick))
            poses.append(chosen)
        return np.array(poses), dict(first=selected, restarts=switches, qps=self.cache.n_solves, failed_qps=self.bad)

    def objective(self, q, linear):
        sv = self.sv
        H = np.empty((len(q), sv.nv, sv.nv)) if linear else None
        g = np.empty((len(q), sv.nv)) if linear else None
        total = self.smooth * np.sum(np.diff(q[:, 7:], n=2, axis=0) ** 2)
        for t, pose in enumerate(q):
            fr = sv.frame(t, pose, linear, .01)
            e, J = self.tasks(t, fr, False)
            total += e @ e
            if linear:
                H[t], g[t] = J.T @ J, J.T @ e
            for gap, jac in ((fr.gp.d - sv.cfg.ground_margin, None), (fr.dist - sv.margin, fr.grad)):
                ids = np.flatnonzero(gap < 0.)
                v = gap[ids]
                total += self.cfg.geometry * (v @ v)
                if linear and len(ids):
                    B = sv.floor_samples.jacobians(fr.bj, fr.gp, ids) if jac is None else jac[ids]
                    H[t] += self.cfg.geometry * (B.T @ B)
                    g[t] += self.cfg.geometry * (B.T @ v)
        return .5 * total, H, g

    def refine(self, q):
        history, mu = [], 2.
        sv = self.sv
        value, H, g = self.objective(q, True)
        for i in range(self.cfg.iterations):
            dq = banded_step(H, g, q[:, 7:], self.smooth, mu)
            trial = kin.integrate(sv.model, q, dq)
            trial[:, 7:] = np.clip(trial[:, 7:], sv.hinge_lo, sv.hinge_hi)
            invalid = (trial[:, 7:] @ sv.ten_Ah.T < sv.ten_b).any(axis=1)
            for t in np.flatnonzero(invalid):
                trial[t, 7:] = sv.clip_hinges(trial[t, 7:])
            new = self.objective(trial, False)[0]
            accept = new < value
            history.append(dict(iter=i+1, damping=mu, before=value, trial=new, accepted=accept))
            if accept:
                q = trial
                if value - new < 1e-5 * max(1., value):
                    break
                value, H, g = self.objective(q, True)
                mu = max(1e-5, mu * .5)
            else:
                mu *= 4.
        return q, history


def run(record, args, scale="team"):
    root = args.out / record["id"]
    folder = root / scale
    folder.mkdir(parents=True, exist_ok=True)
    spec = load(root / "input.json")
    if spec["input_record"] != record:
        raise ValueError("manifest mismatch")
    cfg = Settings()
    key = dict(input_record=record, source_hash=spec["human_sha256"], version=args.version, config=asdict(cfg))
    dest, file = folder / "hierarchy.json", folder / "hierarchy.npz"
    if dest.exists():
        cached = load(dest)
        if (cached["scale"] != scale or any(cached.get(k) != v for k, v in key.items())
                or cached["output_sha256"] != file_hash(file)
                or cached.get("initial_sha256") != file_hash(folder / "hierarchy-start.npz")):
            raise FileExistsError("incompatible reference or output")
        return dict(clip=record["id"], reused=True)
    m, r = input_motion(root), robot()
    if m.source.fps != 120.:
        raise ValueError("the documentation control requires 120 Hz")
    start = perf_counter()
    solver = Hierarchy(r, construct(m, r)[scale], cfg)
    q0, init = solver.start()
    tic = perf_counter()
    q, history = solver.refine(q0)
    elapsed = perf_counter() - tic
    write_npz(folder / "hierarchy-start.npz", qpos=q0)
    export(file, q, m, r, {**key, "method": "document-inspired hierarchy control", "scale": scale})
    dump(dest, dict(**key, warm_s=tic-start, solve_s=elapsed, output_sha256=file_hash(file),
                    initial_sha256=file_hash(folder / "hierarchy-start.npz"),
                    initial=init, history=history, method="hierarchy", scale=scale))
    return dict(clip=record["id"], scale=scale, warm=round(tic-start, 2), lm=round(elapsed, 2),
                failed_qps=init["failed_qps"])


def main():
    p = parser()
    p.set_defaults(scales=("team",))
    args = p.parse_args()
    args.version = versions(robot())
    if args.version["git_dirty"]:
        raise RuntimeError("use a clean checkout")
    execute(run, [(r, args, s) for r in records(args) for s in args.scales], args.workers)


if __name__ == "__main__":
    main()
