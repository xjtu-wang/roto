"""One optional source-motion retry. Only velocity, return and relative sole terms can receive extra precision.

The primary and alternate-start trials use untouched B40 or Q40 objectives. This is a separate ablation.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter1d

from roto.g1.r3_solver import ITERATIONS, PROFILES, SIGMA, WEIGHT, WristSolver, digest, implementation, mapping
from roto.quality.files import dump, export, load
from roto.quality.replay import read_export
from roto.quality.source import file_hash
from roto.retarget.clip import write_npz
from roto.scale import review, study
from roto.scale.motion import COSTS, travel_reference
from roto.scale.targets import KEYS


@dataclass(frozen=True)
class Assist:
    gain: float = 1.
    peak_sigma_s: float = .055
    drift_radius_m: float = .022
    shift_s: float = .125
    drift_sigma_s: float = .022
    sole_xy: float = 90000.
    speed: float = 2.5
    hand: float = 4.


def opportunities(ctx, item):
    missing = [(0 if e["kind"].startswith("left") else 1, e["frame"]) for e in item.details["phases"]
               if e["kind"].endswith("_hand_speed") and e["retention"] < .7]
    slip = [e for k in ("events", "dense_events") for e in item.details[k]
            if e["kind"] in ("slip", "slide_direction")]
    supports = [i for i, s in enumerate(ctx.evidence.contacts) if s.mode != "uncertain" and any(
        e["part"] == s.part and max(e["start"], s.start) <= min(e["stop"], s.stop) for e in slip)]
    hand = item.row["handExtra"] > 1.5 or (item.row["wristReturn"] or 0.) > 1.5
    return dict(peaks=[list(x) for x in missing], supports=supports, hand=hand)


def add_precision(target, precision, desired, extra):
    """Merge two least-squares terms exactly up to a constant independent of the pose."""
    if np.any(extra < 0.) or not np.isfinite(extra).all() or not np.isfinite(desired).all():
        raise ValueError("invalid auxiliary signal")
    total = precision+extra
    target += (desired-target)*np.divide(extra, total, out=np.zeros_like(total), where=total > 0.)
    precision[:] = total


def centered(delta, limit, sigma):
    """Match changes only. Keep the original origin free and bound the required horizontal correction."""
    delta = gaussian_filter1d(delta, sigma, axis=0, mode="nearest")
    delta -= delta.mean(axis=0)
    return delta*min(1., limit/max(1.e-12, np.linalg.norm(delta, axis=-1).max()))


def guide(solver, ctx, previous, active, cfg):
    fps = solver.fps
    if active["peaks"]:
        # Recover speed along the mapped arm path. Do not transplant the source position or its root.
        mask = np.zeros((solver.T-1, 4))
        for h, f in active["peaks"]:
            z = (np.arange(solver.T-1)+.5-f)/(fps*cfg.peak_sigma_s)
            mask[:, h] = np.maximum(mask[:, h], np.exp(-.5*z**2))
        travel = solver.travel.reshape(-1, 4, 3)
        weight = solver.travel_w.reshape(travel.shape)
        source = travel_reference(ctx.motion.joints[:, KEYS], fps, solver.motion_cost.slow, True)
        base, raw = (np.linalg.norm(x, axis=-1) for x in (travel, source))
        ratio = np.clip(raw/np.maximum(base, .15/fps), 1., 1.60)
        desired = travel*ratio[..., None]
        add_precision(travel, weight, desired, cfg.gain*cfg.speed*mask[..., None]*weight)
    if active["supports"]:
        ramp = max(1, round(fps*cfg.shift_s))
        for i in active["supports"]:
            s = ctx.evidence.contacts[i]
            a, b, foot, tip = s.start, s.stop, s.foot, s.corner
            side = 4*foot+tip
            view = slice(a, b+1)
            source = ctx.evidence.soles[view, foot, tip, :2]
            ref = np.zeros_like(source) if s.mode == "stance" else source
            residual = centered(ref-previous[view, foot, tip, :2], cfg.drift_radius_m, fps*cfg.drift_sigma_s)
            frames = np.arange(max(0, a-ramp), min(b+1+ramp, solver.T))
            inside = frames.clip(a, b)
            # Smooth edges beyond the full contact interval. Keep vertical support and every collision pair.
            taper = .5+.5*np.cos(np.pi*(frames-inside)/ramp)
            goal = previous[frames, foot, tip, :2]+residual[inside-a]
            anchor = solver.anchor[frames, side, :2]
            weight = solver.strength[frames, side, :2]
            add_precision(anchor, weight, goal, cfg.gain*cfg.sole_xy*s.confidence**2*taper[:, None])
            solver.anchor[frames, side, :2] = anchor
            solver.strength[frames, side, :2] = weight
    if active["hand"]:
        solver.hand_precision *= (1.+cfg.gain*cfg.hand)


def trial(ctx, args, profile, item, cfg, tag):
    parent, code = PROFILES[profile]
    if item.row["method"] != "r3/"+parent or not (0. < cfg.gain <= 10.):
        raise ValueError("inconsistent retry request")
    active = opportunities(ctx, item)
    if not any(active.values()):
        return None
    name = profile.lower()+"-"+tag
    folder = ctx.root/"r3"
    file, trace, receipt = (folder/(name+s) for s in (".npz", "-stages.npz", ".json"))
    parent_file = folder/(parent+".npz")
    if file_hash(parent_file) != item.row["exported"]:
        raise ValueError("inconsistent parent")
    warm = item.row["seconds"]
    q, _ = read_export(parent_file, ctx.model, ctx.motion)
    cost = COSTS[code]
    key = dict(input_record=ctx.spec["input_record"], scale="r3", method=name, version=args.version,
               initial_sha256=item.row["exported"], seed=parent, projected=digest(q),
               implementation={**implementation(), "r3_repair.py": file_hash(Path(__file__))},
               source_hash=ctx.spec["human_sha256"], config=asdict(cost), extra=asdict(cfg), active=active,
               targets_sha256=ctx.spec["targets_sha256"], max_iter=ITERATIONS, wrist_rate=WEIGHT, track=True,
               reference_sigma_s=SIGMA, profile=profile, warm_s=warm)
    if receipt.exists():
        meta = load(receipt)
        if (any(meta.get(k) != v for k, v in key.items()) or file_hash(file) != meta["output_sha256"]
                or file_hash(trace) != meta["trace_sha256"]):
            raise FileExistsError("changed source retry or cached evidence")
        return name, meta
    if file.exists() or trace.exists():
        raise FileExistsError("incomplete source retry")
    r, plan = study.robot(), mapping(ctx)
    report = load(folder/"review"/(parent+".json"))
    review.validate(report, review.Policy())
    with np.load(folder/"review"/(parent+".npz"), allow_pickle=False) as z:
        previous = z["sole"]
    start = perf_counter()
    solver = WristSolver(r, plan, cost, human=ctx.motion, seed=q, max_iter=ITERATIONS,
                         weight=WEIGHT, tracking=True, sigma_s=SIGMA)
    guide(solver, ctx, previous, active, cfg)
    ready = perf_counter()
    refined, info = solver.refine(q)
    elapsed = perf_counter()-start
    write_npz(trace, initial=q, refined=refined)
    export(file, refined, ctx.motion, r, key)
    result = dict(**key, solver=info, solve_s=elapsed, setup_s=ready-start,
                  output_sha256=file_hash(file), trace_sha256=file_hash(trace))
    dump(receipt, result)
    return name, result
