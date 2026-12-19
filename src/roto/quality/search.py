"""Search over complete poses. A missing node or edge has cost +inf, never a large finite penalty."""
from dataclasses import dataclass

import numpy as np

from .trajectory import difference, intervals


@dataclass(frozen=True)
class Costs:
    node: np.ndarray           # (T, K)
    edge: np.ndarray           # (T-1, K, K)
    triple: np.ndarray         # (T-2, K, K, K)

    def __post_init__(self):
        n, k = self.node.shape
        if not n or not k or self.edge.shape != (n - 1, k, k) or self.triple.shape != (max(0, n - 2), k, k, k):
            raise ValueError("inconsistent time or candidate axes")
        for a in (self.node, self.edge, self.triple):
            if np.isnan(a).any() or np.isneginf(a).any():
                raise ValueError("invalid cost")

    def value(self, pick: np.ndarray) -> float:
        t = np.arange(len(self.node))
        return float(self.node[t, pick].sum() + self.edge[t[1:] - 1, pick[:-1], pick[1:]].sum()
                     + self.triple[t[2:] - 2, pick[:-2], pick[1:-1], pick[2:]].sum())


@dataclass(frozen=True)
class Route:
    pick: np.ndarray | None
    cost: float
    first_break: int | None = None


def cheapest(costs: Costs, *, whole: bool = False) -> Route:
    """V1a restricts the same objective to constant paths. V1b keeps two previous indices, O(T K^3)."""
    x, e, a = costs.node, costs.edge, costs.triple
    n, k = x.shape
    if whole or n == 1:
        j = np.arange(k)
        cols = x.copy()
        cols[1:] += e[:, j, j]
        cols[2:] += a[:, j, j, j]
        sums = np.cumsum(cols, axis=0)
        lost = np.flatnonzero(~np.isfinite(sums).any(axis=1))
        if len(lost):
            return Route(None, np.inf, int(lost[0]))
        p = int(sums[-1].argmin())
        return Route(np.full(n, p), float(sums[-1, p]))
    if not np.isfinite(x[0]).any():
        return Route(None, np.inf, 0)
    best = x[0, :, None] + e[0] + x[1]
    parent = np.empty((n, k, k), dtype=np.int32)
    for t in range(1, n):
        if t > 1:
            total = best[:, :, None] + a[t - 2]
            parent[t] = total.argmin(axis=0)
            best = total.min(axis=0) + e[t - 1] + x[t]
        if not np.isfinite(best).any():
            return Route(None, np.inf, t)
    pick = np.empty(n, dtype=int)
    pick[-2:] = np.unravel_index(best.argmin(), best.shape)
    for t in range(n - 1, 1, -1):
        pick[t - 2] = parent[t, pick[t - 1], pick[t]]
    return Route(pick, float(best.min()))


def huber(x: np.ndarray, delta: float = 1.) -> np.ndarray:
    return .5 * (x ** 2 - np.maximum(np.abs(x) - delta, 0.) ** 2)


def motion_terms(poses: np.ndarray, time: np.ndarray, vmax: np.ndarray, acc_scale: np.ndarray,
                 continuous=(), tol: float = 0.) -> tuple[np.ndarray, np.ndarray]:
    """Velocity and robust acceleration costs. acc_scale gives one physical tolerance per tangent DOF."""
    n, k = poses.shape[:2]
    dt = intervals(time, n)
    if np.any(vmax <= 0) or np.any(acc_scale <= 0) or not np.isfinite(vmax).all() or not np.isfinite(acc_scale).all():
        raise ValueError("speed and acceleration scales must be finite and positive")
    if n == 1:
        return np.empty((0, k, k)), np.empty((0, k, k, k))
    dq = difference(poses[:-1, :, None], poses[1:, None], continuous)
    v = dq / dt[:, None, None, None]
    # The floating base has soft scales only. No penalty depends on the path labels.
    edge = .08 * huber(v / np.r_[np.full(3, 3.), np.full(3, 8.), .25 * vmax]).sum(-1)
    edge[(np.abs(dq[..., 6:]) > vmax * dt[:, None, None, None] + tol).any(-1)] = np.inf
    mid = .5 * (dt[1:] + dt[:-1])
    a = (v[1:, None] - v[:-1, :, :, None]) / mid[:, None, None, None, None]
    return edge, huber(a / acc_scale, 2.).sum(-1)
