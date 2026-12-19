"""Bounded G1 branch repair. Local proposals still require independent replay of the complete export."""
from dataclasses import replace
from time import perf_counter

import numpy as np

from .. import kin
from ..quality.evidence import Evidence, Policy, unit
from ..quality.files import clean
from ..quality.replay import Geometry
from ..quality.trajectory import difference, velocities
from ..quality.verify import CHAINS, angle, validate_g1
from .guard import ENDS, LIMBS
from .local import body_poses, inspect, source_chain
from .motion import MotionSolver
from .seed import feasible


def _suspect(e):
    if e["part"] not in LIMBS:
        return False
    if e["reason"] in ("local", "detour"):
        return True
    # Excess arc during a real fast gesture requires a second moving hinge or a reliable bend reversal.
    return (e["reason"] == "excess" and e.get("extra_rad", 0.) > .95
            and (e.get("second", 0.) > .4 or (e.get("plane_valid") and e.get("plane_flip"))))


def _regions(events, n, fps):
    pad = round(.32 * fps)
    blocks = []
    for e in sorted(filter(_suspect, events), key=lambda row: row["start"]):
        i, j = int(e["start"]), int(e["stop"])
        if not 0 <= i < j < n:
            raise ValueError("invalid branch interval")
        a, b = max(0, i-pad), min(n-1, j+pad)
        if blocks and a <= blocks[-1]["last"] + 2:
            blocks[-1]["events"].append(e)
            blocks[-1]["last"] = max(blocks[-1]["last"], b)
        else:
            blocks.append(dict(first=a, last=b, events=[e]))
    return blocks


def _slice(m, s):
    src = m.source
    src = replace(src, targets=src.targets[s], normal_targets=src.normal_targets[s],
                  heel=src.heel[s], toe=src.toe[s])
    return replace(m, source=src, joints=m.joints[s], frames=m.frames[s], source_frame=m.source_frame[s])


def _taper(a, b, begin, end, n, width):
    """Quintic transition with zero first and second derivatives at either end. No fictitious clip-end stops."""
    t = np.arange(begin, end)
    w = np.ones(len(t))
    if a > 0:
        w = np.minimum(w, (t-a+1)/width)
    if b < n-1:
        w = np.minimum(w, (b+1-t)/width)
    w = np.clip(w, 0., 1.)
    return w**3 * (10. + w * (-15. + 6.*w))


def _blend(model, old, new, weight):
    """Follow the shortest SO(3) arc at the root. Finite hinges always take the actual signed difference."""
    dq = kin.differentiate(model, old, new)
    y = kin.integrate(model, old, weight[:, None]*dq)
    y[weight == 0.] = old[weight == 0.]
    return y


def _bridge(old, events, begin, fps):
    """An independent start from the retained trajectory when there is no usable alternate branch."""
    y = old.copy()
    for part in {e["part"] for e in events}:
        group = [e for e in events if e["part"] == part]
        a = max(0, min(e["start"] for e in group) - begin - round(.08*fps))
        b = min(len(y)-1, max(e["stop"] for e in group) - begin + round(.08*fps))
        cols = np.asarray(CHAINS[part][0]) + 7
        y[a:b+1, cols] = np.linspace(old[a, cols], old[b, cols], b-a+1)
    return y


class _Window(MotionSolver):
    """Keep two original neighbours for velocity and second differences on each existing seam."""
    def step_qp(self, stages, c, delta):
        if self.locked.size:
            for stage in stages:
                stage.lb[self.locked] = -1.e-8
                stage.ub[self.locked] = 1.e-8
        for i in self.frozen:
            # A small nonempty box avoids a zero-width interior point problem. Apply exact zeros at integration.
            stages[i].lb[:] = -1.e-8
            stages[i].ub[:] = 1.e-8
        step = super().step_qp(stages, c, delta)
        step.dq[self.frozen] = 0.
        step.dq[:, self.locked] = 0.
        return step


def _target(q, events, begin):
    """Measure the largest limited-hinge excursion in each *original* event, even below detection thresholds."""
    return np.array([np.ptp(q[e["start"]-begin:e["stop"]-begin+1, np.array(CHAINS[e["part"]][0])+7],
                            axis=0).max() for e in events])


def _excursions(human, q, parts):
    """Peak unaccounted hinge travel on the collar, even if stretched below the detector's rate threshold."""
    peaks = []
    for part in parts:
        h = source_chain(human, part).arc()[:, 3:]
        x = q[:, np.asarray(CHAINS[part][0])+7]
        peak = 0.
        for duration in (.1, .2, 1/3, .5):
            w = max(1, min(len(q)-1, round(duration*human.source.fps)))
            travel = np.abs(x[w:]-x[:-w]).max(1)
            peak = max(peak, np.max(travel - (h[w:]-h[:-w]).max(1)))
        peaks.append(peak)
    return np.asarray(peaks)


def _quiet_range(human, q, parts):
    """A slower transition between the same wrong plateaus can evade every short-window alarm."""
    width = max(1, min(len(q)//3, round(.12 * human.source.fps)))
    rows = []
    for part in parts:
        arc = source_chain(human, part).arc()[-1]
        if arc[:3].max() > .07 or arc[3:].max() > .35:
            rows.append(np.zeros(3))
            continue
        x = q[:, np.asarray(CHAINS[part][0])+7]
        delta = np.median(x[-width:], axis=0) - np.median(x[:width], axis=0)
        rows.append([np.ptp(x, axis=0).max(), np.abs(np.diff(x, axis=0)).sum(0).max(),
                     np.abs(delta).max()])
    return np.array(rows)


def _stationary_arcs(human, q, region, block, parts):
    """Movement outside the editable interval must not mask a static source inside the edit."""
    pad = round(.32*human.source.fps)
    spans = [(region, parts)]
    for e in block["events"]:
        start = max(block["first"], e["start"] - pad)
        end = min(block["last"], e["stop"] + pad)
        spans.append((slice(start, end+1), [e["part"]]))
    return np.concatenate([_quiet_range(_slice(human, s), q[s], names) for s, names in spans])


def _support(ev, geo, p, R, region):
    """Preserve per-corner source support. A pivot or a slide need not be stationary."""
    feet = p[:, 6:8, None] + np.einsum("tfij,fkj->tfki", R[:, 6:8], geo.sole)
    floating = feet[..., 2][ev.confidence[region] >= .7]
    drift = []
    for s in ev.contacts:
        a, b = max(region.start, s.start), min(region.stop, s.stop+1)
        if b-a < 2 or s.confidence < .7:
            continue
        start, end = a-region.start, b-region.start
        delta = feet[start:end, s.foot, s.corner, :2] - ev.soles[a:b, s.foot, s.corner, :2]
        drift.append(np.max(np.linalg.norm(delta-delta[0], axis=1)))
    return np.array([max(0., np.percentile(floating, 95)) if len(floating) else 0., max(drift, default=0.)])*1000.


def _evidence(robot, mapping, ev, geo, q, block, region):
    """Re-detect on a half-second collar to catch translation of an anomaly and compensation by another limb."""
    a, b = block["first"], block["last"]
    human = ev.motion
    fps = human.source.fps
    p, R = body_poses(robot, q[region])
    ix = slice(a-region.start, b+1-region.start)
    context = _slice(human, region)
    rows = inspect(context, robot, q[region], poses=(p, R))
    suspects = [dict(part=e["part"], reason=e["reason"], peak=e["peak"]+region.start, rad=e["excursion"])
                for e in rows if _suspect(e) and e["stop"]+region.start >= a and e["start"]+region.start <= b]
    s = slice(a, b+1)
    err = np.linalg.norm(p[ix][:, ENDS] - mapping.ends[s], axis=-1)*1000.
    rot = angle(R[ix][:, (0, 1, *ENDS)], mapping.rot[s][:, (0, 1, *ENDS)])
    base = np.linalg.norm(p[ix, 0] - mapping.xyz[s, 0], axis=-1)*1000.
    src = human.joints[s]
    # Compare directions independently of link length to avoid rewarding a stationary but wrong elbow.
    limbs = []
    for part, tip in zip(LIMBS, ENDS):
        x = p[ix][:, [tip-4, tip-2, tip]]
        y = src[:, CHAINS[part][1]]
        limbs.append(np.linalg.norm(unit(np.diff(x, axis=1))-unit(np.diff(y, axis=1)), axis=2))
    dq = difference(q[region][:-1], q[region][1:])
    # Compare derivatives of the root (in metre/radian units) separately from the limited joints.
    acc = np.abs(np.diff(dq, axis=0))*fps**2
    seams = [k-region.start-1 for k in (a-1, a, b, b+1) if 0 < k < len(q)-1]
    parts = sorted({e["part"] for e in block["events"]})
    return dict(target=_target(q, block["events"], 0), alerts=suspects, peak_mm=err.max(0),
                collar=_excursions(context, q[region], parts),
                quiet_range=_stationary_arcs(human, q, region, block, parts),
                support_mm=_support(ev, geo, p, R, region),
                p95_mm=np.percentile(err, 95, axis=0), base_mm=np.percentile(base, 95),
                angle_rad=np.percentile(rot, 95, axis=0), limb=np.mean(limbs, axis=(1, 2)),
                peak_acc=acc.max(axis=0), seam_acc=acc[seams].max(axis=0, initial=0.))


def _regressions(old, new, fps):
    reasons = []
    if (np.any(new["target"] > old["target"] + .04)
            or old["target"].sum() - new["target"].sum() < max(.12, .10*old["target"].sum())):
        reasons.append("no_clear_reduction")
    if np.any(new["collar"] > old["collar"] + .04) or np.any(
            (old["collar"] > .7) & (new["collar"] > old["collar"] - .08)):
        reasons.append("persistent_excursion")
    # Full block plus the entire collar. Only apply this test to a locally stationary source chain.
    if (np.any(new["quiet_range"] > old["quiet_range"] + .08) or
            np.any((new["quiet_range"] > 1.) & (new["quiet_range"] > .8 * old["quiet_range"]))):
        reasons.append("unresolved_quiet_arc")
    nearby = round(.075*fps)
    for alert in new["alerts"]:
        if not any(alert["part"] == x["part"] and abs(alert["peak"]-x["peak"]) <= nearby
                   and alert["rad"] <= x["rad"] + .04 for x in old["alerts"]):
            reasons.append("new_or_shifted_excursion")
            break
    # Relative regression budgets for soft targets. There is no absolute endpoint accuracy threshold.
    for field, slack in (("peak_mm", 5.), ("p95_mm", 2.), ("base_mm", 3.), ("angle_rad", .09),
                         ("limb", .05), ("support_mm", 2.)):
        if np.any(new[field] > 1.10*old[field] + slack):
            reasons.append(field)
    for field, slack in (("peak_acc", 35.), ("seam_acc", 12.)):
        if np.any(new[field] > 1.15*old[field] + np.r_[np.full(3, .10*slack), np.full(len(old[field])-3, slack)]):
            reasons.append(field)
    return reasons


def _hard_failures(geo, q, t):
    cfg = Policy()
    failures = []
    for state in (q, q.astype(np.float32).astype(float)):
        limits = geo.limits(state, velocities(state, t))
        for kind, error in limits.items():
            tol = cfg.speed_tol if kind == "velocity" else cfg.limit_rad
            if error.max(initial=0.) > tol and kind not in failures:
                failures.append(kind)
    return failures


def _geometry(geo, old, new):
    """Check the same grid on both paths, including both seams. Never trade one body-pair penetration for another."""
    n = Policy().max_substeps
    dq, dx = (kin.differentiate(geo.model, x[:-1], x[1:]) for x in (old, new))
    min_dist = np.full(2, np.inf)
    for i in range(n):
        poses = new if i == 0 else kin.integrate(geo.model, new[:-1], dx, i/n)
        for j, pose in enumerate(poses):
            result = geo.forward(pose)
            min_dist = np.minimum(min_dist, result[:2])
            hits = result[-1]
            if not hits:
                continue
            prior = old[j] if i == 0 else kin.integrate(geo.model, old[j:j+1], dq[j:j+1], i/n)[0]
            before = geo.forward(prior)[-1]
            for key, (depth, _) in hits.items():
                if depth > before.get(key, (0.,))[0] + .001:
                    return dict(failure=key[0], sample=j+i/n, depth_mm=depth)
    return dict(min_ground_mm=1000.*min_dist[0], min_self_mm=1000.*min_dist[1])


def _starts(sv, q, alternate, weights, events, begin, fps):
    """Generate at most two whole-pose starts. Reject unrealizable seams instead of clipping outside the window."""
    if alternate is not None:
        yield "alternate", _blend(sv.model, q, feasible(sv, alternate), weights)
    yield "bridge", _bridge(q, events, begin, fps)


def _solve_window(robot, mapping, ev, q, alternate, block, geo, cost, max_iter, prefer_alternate, fixed_body):
    tic = perf_counter()
    human = ev.motion
    n, fps = len(q), human.source.fps
    a, b = block["first"], block["last"]
    begin, end = max(0, a-2), min(n, b+3)
    s = slice(begin, end)
    collar = round(.5*fps)
    region = slice(max(0, a-collar), min(n, b+1+collar))
    old = q[s].astype(float)
    taper = _taper(a, b, begin, end, n, max(1, round(.32*fps)))
    sub = replace(mapping, motion=_slice(mapping.motion, s), xyz=mapping.xyz[s], rot=mapping.rot[s])
    source = _slice(human, s)
    before = _evidence(robot, mapping, ev, geo, q, block, region)
    trials = []
    log = dict(**block, before=before, attempts=trials, accepted=False, selected="retained", iterations=0,
               refinement_seed=None, prefer_alternate=prefer_alternate, fixed_body=fixed_body)
    # Freeze the root and every hinge outside the indicated chain(s). The root uses seven position
    # coordinates and six tangent coordinates. Restore the original values exactly before scoring:
    # restoration in a line search can translate a root even when the QP returned zero root motion.
    hinges = [j for e in block["events"] for j in CHAINS[e["part"]][0]]
    keep = np.ones(q.shape[1], dtype=bool) if fixed_body else np.zeros(q.shape[1], dtype=bool)
    keep[np.asarray(hinges)+7] = False
    best, rank = q, None

    def consider(name, proposal):
        nonlocal best, rank
        candidate = q.copy()
        candidate[a:b+1] = proposal[a-begin:b+1-begin]
        candidate[a:b+1, keep] = q[a:b+1, keep]
        reasons = _hard_failures(geo, candidate[s].astype(float), human.time[s])
        record = dict(method=name, reasons=reasons)
        trials.append(record)
        if reasons:
            return
        after = _evidence(robot, mapping, ev, geo, candidate, block, region)
        record["after"] = after
        reasons.extend(_regressions(before, after, fps))
        if reasons:
            return
        geometry = _geometry(geo, old, candidate[s].astype(float))
        record["geometry"] = geometry
        if "failure" in geometry:
            geometry["sample"] += begin
            reasons.append(geometry["failure"])
            return
        quality = (len(after["alerts"]), after["target"].sum(), np.mean(after["p95_mm"]))
        if rank is None or quality < rank:
            best, rank = candidate, quality
            log.update(accepted=True, selected=name, after=after)

    # The best of the two starts receives one SQP budget. Re-evaluate the actual stitched trajectory afterwards.
    sv = _Window(robot, sub, cost, human=source, seed=old, max_iter=max_iter)
    alt = alternate[s] if alternate is not None else None
    starts = []
    for name, seed in _starts(sv, old, alt, taper, block["events"], begin, fps):
        seed[:, keep] = old[:, keep]
        consider(name, seed)
        failures = _hard_failures(geo, seed, human.time[s])
        trials[-1]["seed_failures"] = failures
        if not failures:
            starts.append((name, seed))
    if max_iter and starts:
        if prefer_alternate:
            name, seed = next((item for item in starts if item[0] == "alternate"), starts[0])
            if name != "alternate":
                log["fallback"] = "no_alternate" if alt is None else "infeasible_alternate"
        else:
            name, seed = min(starts, key=lambda item: np.sum(_target(item[1], block["events"], begin)))
        log["refinement_seed"] = name
        sv = _Window(robot, sub, cost, human=source, seed=seed, max_iter=max_iter)
        sv.frozen = np.flatnonzero(taper == 0.)
        sv.locked = np.flatnonzero(keep[1:])
        try:
            y, info = sv.refine(seed)
            log.update(iterations=info["iterations"], stop=info["reason"])
            # Dampen only the SQP correction at the seam. The chosen seed already includes its transition.
            consider(name+"-sqp", _blend(sv.model, seed, y, taper))
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            trials.append(dict(method=name+"-sqp", reasons=["solver_error"], error=str(error)))
    log["seconds"] = perf_counter()-tic
    return best, clean(log)


def propose(robot, mapping, human, q, alternate, events, cost, *, max_iter=16, prefer_alternate=False,
            fixed_body=False):
    """Return (full trajectory, per-window logs), preserving the input exactly outside accepted windows.

    Both pose arrays have model order and the original motion clock. An optional alternate is a complete
    solution on the same reference. With fixed_body only the chains flagged in each inclusive interval can
    move. An accepted window still requires independent full-clip verification before replacing an export.
    """
    current = np.asarray(q).copy()
    model = kin.load_model(robot.model_path)
    validate_g1(model)
    n = len(human.time)
    if (current.shape != (n, model.nq) or current.dtype.kind != "f" or not np.isfinite(current).all()
            or not np.allclose(np.linalg.norm(current[:, 3:7], axis=1), 1., rtol=0., atol=1.e-5)
            or not np.array_equal(mapping.motion.time, human.time) or max_iter < 0):
        raise ValueError("invalid pose array, clock or iteration count")
    if alternate is not None:
        alternate = np.asarray(alternate, dtype=float)
        if (alternate.shape != current.shape or not np.isfinite(alternate).all()
                or not np.allclose(np.linalg.norm(alternate[:, 3:7], axis=1), 1., rtol=0., atol=1.e-5)):
            raise ValueError("invalid alternate trajectory")
    blocks = _regions(events, n, human.source.fps)
    if not blocks:
        return current, []
    geo, ev, logs = Geometry(robot), Evidence(human, robot, Policy()), []
    for block in blocks:
        try:
            current, log = _solve_window(robot, mapping, ev, current, alternate, block, geo, cost, max_iter,
                                         prefer_alternate, fixed_body)
        except (RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
            log = clean(dict(**block, accepted=False, selected="retained", error=str(error), attempts=[]))
        logs.append(log)
    return current, logs
