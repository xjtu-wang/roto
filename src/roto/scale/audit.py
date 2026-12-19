"""Paired residuals, whole-recording tails and stage-by-stage branch evidence. No optimization in this module."""
from collections import Counter
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .. import kin
from ..quality.evidence import Evidence, Policy, pair_distances, phase_curves, smooth, unit
from ..quality.files import dump, load
from ..quality.replay import read_export, sole_samples
from ..quality.source import file_hash
from ..quality.verify import angle
from ..retarget.clip import versions, write_npz
from .axial import measure as axial
from .guard import ENDS
from .headroom import measure as headroom
from .knee import measure as knee
from .local import REVIEW, body_poses, inspect, robot_chain, source_chain
from .long_arc import inspect_long
from .overlap import metrics as crossing_metrics
from .overlap import project
from .review import pairs
from .study import execute, input_motion, parser, records, robot
from .swivel import measure as measure_swivel
from .swivel import trace as swivel_trace
from .targets import JOINT_IDS, KEYS, LENGTHS, SCALES

LIMBS = ("left_arm", "right_arm", "left_leg", "right_leg")


def swivel(m, p):
    """Measure source and G1 on their common anatomical landmarks, at the same human scale as local review."""
    actual = np.zeros_like(m.joints)
    actual[:, JOINT_IDS] = p
    info = measure_swivel(m.joints, actual, m.source.fps)
    traces = [swivel_trace(m.joints, actual, part) for part in LIMBS]
    return info, dict(swivel_deg=np.column_stack([x["angle_deg"] for x in traces]),
                      swivel_strict=np.column_stack([x["strict"] for x in traces]))

# Chosen from real development events. All positions are inclusive, 120 Hz; always inspect the full clip as well.
WINDOWS = {
    "dev-branch-02": (("left_arm", 216, 324), ("right_arm", 216, 324), ("right_arm", 253, 301)),
    "dev-branch-03": (("right_arm", 365, 389), ("right_arm", 406, 430), ("right_arm", 332, 380)),
    "dev-contact-02": (("right_arm", 120, 160),),
    "dev-amplitude-04": (("right_arm", 547, 577), ("right_arm", 610, 670), ("right_arm", 676, 716)),
    "dev-amplitude-05": (("right_leg", 0, 40),),
}


def distance(a):
    return np.linalg.norm(a, axis=-1) * 1000.


def degrees(a, b):
    return np.rad2deg(np.arccos(np.clip(np.sum(unit(a)*unit(b), axis=-1), -1., 1.)))


def knee_residuals(p, body, team):
    """World and root-relative knee distances in mm. Body and team use the anatomical 22-point layout."""
    q = p[:, 4:6]
    error = q-team[:, 4:6]
    return dict(own_knee=distance(q-body[:, 4:6]), team_knee=distance(error),
                relative_knee=distance(error-(p[:, :1]-team[:, :1])))


def mapped_peak(e, source, mapped, radius):
    """Evaluate the mapped signal in a fixed source event, without detecting a new set of peaks."""
    a, f, b = (e[key] for key in ("start", "frame", "stop"))
    if e["kind"] == "turn":
        sign = np.sign(source[b]-source[0])
        return sign*(mapped[b]-mapped[0]), f
    start, stop = max(a, f-radius), min(b, f+radius)
    k = int(start+np.argmax(mapped[start:stop+1]))
    baseline = max(mapped[a:k+1].min(), mapped[k:b+1].min())
    return max(0., mapped[k]-baseline), k


def phase_rows(robot, ev, goals, review, poses, soles, scale="team", own=None):
    """Keep the common reference for flank errors and separate mapping from solver losses at source peaks."""
    motion = ev.motion
    x = goals["team"]
    offsets = np.einsum("tfij,fkj->tfki", goals["rotations"][:, 6:8], sole_samples(robot))
    feet = x[:, 7:9, None] + offsets
    target = phase_curves(feet, x[:, 1:3].mean(1), x[:, 16:18], x[:, 20:22], motion.time)
    actual = phase_curves(soles, poses[:, 2:4].mean(1), poses[:, 8:10], poses[:, 12:14], motion.time)
    z = goals[scale]
    if own is not None:
        # The seed-offset control translates each whole arm by its archived wrist offset.
        z = z.copy()
        z[:, 16:22] += np.tile(own[:, :2] - z[:, 20:22], (1, 3, 1))
        z[:, 7:9] = own[:, 2:]
    # Reproduce the independent verifier's sole fit by translating its original slots, as in slidecheck.
    mapped_feet = ev.soles+(z[:, 7:9]-motion.joints[:, 7:9])[:, :, None]
    mapped = phase_curves(mapped_feet, z[:, 1:3].mean(1), z[:, 16:18], z[:, 20:22], motion.time)
    fps = motion.source.fps
    radius = max(1, round(fps*ev.cfg.peak_s))
    curves = {k: smooth(np.stack([ev.curves[k], target[k], actual[k], mapped[k]], axis=1), fps) for k in target}
    rows = []
    for e in review["peaks"]:
        k = e["kind"]
        a, f, b = (e[key] for key in ("start", "frame", "stop"))
        is_turn = k == "turn"
        units = 180./np.pi if is_turn else 1. if k.endswith("speed") else 1000.
        y = curves[k]*units
        if is_turn:
            y -= y[0].copy()
        t = y[a:b+1]
        row = dict(kind=k, start=a, frame=f, stop=b, unit="deg" if is_turn else "m/s" if k.endswith("speed") else "mm",
                   delay_ms=e["delay_ms"], retention=e["ratio"], high_error=y[f, 2]-y[f, 1],
                   left_error=y[a, 2]-y[a, 1], right_error=y[b, 2]-y[b, 1],
                   curve_rmse=np.sqrt(np.mean((t[:, 2]-t[:, 1])**2)))
        for i, key in enumerate(("source", "target", "actual", "mapped")):
            row.update({key+"_top": y[f, i], key+"_left": y[a, i], key+"_right": y[b, i],
                        key+"_amplitude": y[f, i] if is_turn else y[f, i]-max(y[a, i], y[b, i])})
        # The measured prominence can move relative to the three samples used above.
        value, j = mapped_peak(e, y[:, 0], y[:, 3], radius)
        source = e["value"]*units if "value" in e else mapped_peak(e, y[:, 0], y[:, 0], 0)[0]
        observed = e["robot"]*units if "robot" in e else mapped_peak(e, y[:, 0], y[:, 2], radius)[0]
        minimum = .05 if k.endswith("speed") else 5.  # m/s, mm, or degrees
        row.update(source_prominence=source, mapped_prominence=value, actual_prominence=observed,
                   mapped_frame=j, mapped_delay_ms=1000.*(motion.time[j]-motion.time[f]),
                   mapped_over_source=value/source if source > minimum else None,
                   actual_over_mapped=observed/value if value > minimum else None)
        rows.append(row)
    return rows


def crossings(ev, p):
    rows = []
    for a, b, sign in ev.order:
        s = slice(a, b+1)
        source = project(ev.motion.joints[s], human=True)
        actual = project(p[s], human=False)
        rows.append(dict(start=a, stop=b, sign=sign, **crossing_metrics(source, actual, sign)))
    return rows


def span_details(m, q, p, R, goals, part, i, j):
    from ..quality.verify import CHAINS
    source, actual = source_chain(m, part), robot_chain(p, R, part)
    h, r = source.arc(), actual.arc()
    js = np.array(CHAINS[part][0])
    s = slice(i, j+1)
    k = int(part.startswith("right")) + 2 * int(part.endswith("leg"))
    b = int(part.endswith("arm"))
    x = q[:, js+7]
    w = 24
    jerk = np.diff(x, n=2, axis=0)*m.source.fps**2
    travel = np.abs(x[w:] - x[:-w])
    near = travel[max(0, i-60):j+61-w]
    tgt = goals["team"][:, KEYS[k]]
    true = p[:, ENDS[k]]
    sr, ac = goals["rotations"][s, b], R[s, b]
    return dict(part=part, start=i, stop=j, max_range_rad=np.ptp(x[s], axis=0).max(),
                peak_rad_s=np.abs(np.diff(x[s], axis=0)).max()*m.source.fps,
                peak_rad_s2=np.abs(jerk[max(i-1, 0):j]).max(), nearby_200ms=near.max(),
                worst_200ms=travel.max(), worst_start=int(travel.max(axis=1).argmax()),
                source_tip_mm=1000.*(h[j, 2]-h[i, 2]), robot_tip_mm=1000.*(r[j, 2]-r[i, 2]),
                source_base_turn_deg=np.rad2deg(angle(sr[:-1], sr[1:])).sum(),
                robot_base_turn_deg=np.rad2deg(angle(ac[:-1], ac[1:])).sum(),
                end_mm=np.percentile(distance(tgt[s]-true[s]), 95),
                end_deg=np.percentile(np.rad2deg(angle(R[s, ENDS[k]], goals["rotations"][s, ENDS[k]])), 95),
                min_lever_mm=actual.bend()[1][s].min()*1000., source_min_lever_mm=source.bend()[1][s].min()*1000.)


def stage_evidence(r, m, q, goals, poses=None):
    p, R = poses if poses is not None else body_poses(r, q)
    tag = m.meta["record"]["id"]
    windows = [span_details(m, q, p, R, goals, *w) for w in WINDOWS.get(tag, ()) if w[2] < len(q)]
    rows = inspect(m, r, q, poses=(p, R))
    suspects = [e for e in rows if e["reason"] in REVIEW]
    return dict(counts=dict(Counter(e["reason"] for e in rows)), candidates=len(suspects), long=inspect_long(m, q),
                excursion=max((e["excursion"] for e in suspects), default=0.), windows=windows, events=rows)


def decomposition(m, targets):
    """Additive vectors, before taking norms. Scalar quantiles of these contributions do not add."""
    team, r3 = targets["team"], targets["r3"]
    root = team[:, 0] - r3[:, 0]
    shoulder = team[:, 16:18] - r3[:, 16:18]
    arm = (team[:, 20:22] - team[:, 16:18]) - (r3[:, 20:22] - r3[:, 16:18])
    diff = team[:, 20:22] - r3[:, 20:22]
    relative = shoulder - root[:, None]
    np.testing.assert_allclose(root[:, None] + relative + arm, diff, atol=1e-11)
    p = m.joints / m.meta["scale"]
    base = team[:, 0] - (team[:, 7] - .77*(p[:, 7] - p[:, 0]))
    u, v = unit(p[:, 18:20] - p[:, 16:18]), unit(p[:, 20:22] - p[:, 18:20])
    raw = LENGTHS[0] * u + LENGTHS[1] * v
    return dict(root=distance(root), shoulder=distance(shoulder), relative=distance(relative),
                offset=distance(base), corrected=distance(relative-base[:, None]), arm=distance(arm),
                arm_raw=distance(team[:, 20:22]-team[:, 16:18]-raw),
                clipped=distance(r3[:, 20:22]-r3[:, 16:18]-raw), wrist=distance(diff),
                ankle=distance(team[:, 7:9]-r3[:, 7:9]), ankle_relative=distance(team[:, 7:9]-r3[:, 7:9]-root[:, None]))


def relationships(r, q, ev):
    """Compare every sample of each source near-contact, including losses briefer than a verifier alarm."""
    if not ev.touch:
        return np.empty(0), []
    model = kin.load_model(r.model_path)
    import mujoco
    d = mujoco.MjData(model)
    ids = np.array([model.body(s).id for s in r.slots["body_names"]])
    xyz = np.empty_like(ev.motion.source.targets, dtype=float)
    for k, pose in enumerate(q):
        kin.forward(model, d, pose)
        xyz[k] = kin.point_positions(d.xpos, d.xmat.reshape(-1, 3, 3), ids, r.slots["local_pos"])[0]
    pairs = pair_distances(xyz, r)
    rows, losses = [], []
    for a, b, name in ev.touch:
        src = ev.pairs[name][0][a:b+1]
        actual = pairs[name][0][a:b+1]
        loss = 1000. * (actual - src)
        k = int(src.argmin())
        rows.append(dict(start=a, stop=b, pair=name, nearest=a+k, source_mm=src[k]*1000., actual_mm=actual[k]*1000.,
                         at_source_min=loss[k], max_mm=loss.max(), max_frame=a+int(loss.argmax()),
                         closest_mm=actual.min()*1000., p95=np.percentile(loss, 95)))
        losses.extend(loss)
    return np.asarray(losses), rows


def enrich(r, m, ev, goals, review, trace, q, p, R, scale, *, own=None):
    angles = np.rad2deg(angle(goals["rotations"], R))
    smooth = gaussian_filter1d(q[:, 7:], .03*m.source.fps, axis=0, mode="nearest")
    leg = np.concatenate([p[:, 4:6] - p[:, 2:4], p[:, 6:8] - p[:, 4:6]], axis=1)
    x = m.joints
    src = np.concatenate([x[:, 4:6]-x[:, 1:3], x[:, 7:9]-x[:, 4:6]], axis=1)
    loss, contacts = relationships(r, q, ev)
    if not np.allclose(p[:, ENDS], trace["actual"], atol=5e-8, rtol=0.):
        raise ValueError("inconsistent FK")
    body = goals[scale]
    # Preserve a vector measure of slip as well as any added scalar radius.
    planted, slide, extra, total = [], [], [], []
    for s in review["supports"]:
        if s["mode"] == "stance":
            planted.append(10.*s["residual_cm"])
            extra.append(10.*s["added_cm"])
            total.append(10.*s["raw_cm"])
        if s["mode"] == "slide":
            slide.append(10.*s["residual_cm"])
    head = goals["team"]
    raw_rel = p[:, ENDS] - p[:, :1]
    # A shoulder-only ablation keeps the same base but has its own arm targets.
    ends = body[:, KEYS] if own is None else own
    rel_goal = ends - body[:, :1]
    if "own" in trace:
        np.testing.assert_allclose(distance(p[:, ENDS] - ends), trace["own"], atol=1e-7, rtol=0.)
    arrays = dict(own_base=distance(p[:, 0]-body[:, 0]), team_base=distance(p[:, 0]-head[:, 0]),
                  own_relative=distance(raw_rel-rel_goal), pelvis_deg=angles[:, 0], chest_deg=angles[:, 1],
                  wrist_deg=angles[:, 12:14], ankle_deg=angles[:, 6:8], leg_deg=degrees(leg, src),
                  touch=loss, extra=np.asarray(extra), planted=np.asarray(planted), slide=np.asarray(slide),
                  total=np.asarray(total), highfreq=np.rad2deg(q[:, 7:] - smooth),
                  peak_ratio=np.array([x["ratio"] for x in review["peaks"]]),
                  phase=np.array([abs(x["delay_ms"]) for x in review["peaks"]]),
                  speed_ratio=np.array([x["ratio"] for x in review["speed_peaks"]]),
                  speed_hit=np.array([x["hit"] for x in review["speed_peaks"]], dtype=float),
                  speed_phase=np.array([x["abs_ms"] for x in review["speed_peaks"]]))
    arrays.update(knee_residuals(p, body, head))
    return arrays, contacts


def run(record, args):
    start = perf_counter()
    mroot = args.out / record["id"]
    spec = load(mroot / "input.json")
    if spec["input_record"] != record or spec["targets_sha256"] != file_hash(mroot / "targets.npz"):
        raise ValueError("input mismatch")
    m, r = input_motion(mroot), robot()
    ev = Evidence(m, r, Policy())
    model = kin.load_model(r.model_path)
    with np.load(mroot / "targets.npz", allow_pickle=False) as data:
        goals = {k: data[k] for k in (*SCALES, "rotations")}
    common = mroot / "scale_components.npz"
    parts = decomposition(m, goals)
    if not common.exists():
        write_npz(common, **parts)
    else:
        with np.load(common, allow_pickle=False) as z:
            for k, v in parts.items():
                np.testing.assert_allclose(z[k], v, rtol=0., atol=1.e-8)
    count = 0
    common_s = perf_counter()-start
    for scale, method in args.pairs:
        start = perf_counter()
        root = mroot / scale
        column = root / args.review
        sub = root / args.label
        sub.mkdir(parents=True, exist_ok=True)
        name = method + ".json"
        file = method + ".npz"
        dest = sub / name
        meta, review = load(root / name), load(column / name)
        signature = file_hash(root / file)
        saved = root / (method + "-stages.npz")
        if "trace_sha256" in meta and (not saved.is_file() or file_hash(saved) != meta["trace_sha256"]):
            raise ValueError("missing or changed stage trace")
        if (meta["source_hash"] != spec["human_sha256"] or review["source_hash"] != meta["source_hash"]
                or signature != meta["output_sha256"] or signature != review["export_sha256"]
                or file_hash(column / file) != review["trace_sha256"] or meta["input_record"] != record
                or review["clip"] != record["id"] or review["scale"] != scale or review["method"] != method):
            raise ValueError("different inputs, review or export")
        if dest.exists():
            old = load(dest)
            if (old["source"] != signature or old["review_hash"] != file_hash(column / name)
                    or old["trace_hash"] != file_hash(sub / file) or old["version"] != args.version):
                raise FileExistsError("changed audit, use a fresh label")
            continue
        q, _ = read_export(root / file, model, m)
        p, R = body_poses(r, q)
        own = None
        if method == "seed-offset":
            if "trace_sha256" not in meta:
                raise ValueError("missing ablated reference")
            with np.load(saved, allow_pickle=False) as state:
                own = state["own"]
        with np.load(column / file, allow_pickle=False) as z:
            arrays, touch = enrich(r, m, ev, goals, review, z, q, p, R, scale, own=own)
            phases = phase_rows(r, ev, goals, review, p, z["sole"], scale, own)
        stages = {"export": stage_evidence(r, m, q, goals, (p, R))}
        drift = None
        if "trace_sha256" in meta:
            with np.load(saved, allow_pickle=False) as z:
                for key in ("initial", "refined"):
                    stages[key] = stage_evidence(r, m, z[key], goals)
                drift = np.abs(z["refined"][:, 7:] - q[:, 7:]).max()
        elif method in ("plain", "firm", "hierarchy"):
            tag = "initial" if method != "hierarchy" else "hierarchy-start"
            with np.load(root / (tag + ".npz"), allow_pickle=False) as z:
                stages["initial"] = stage_evidence(r, m, z["qpos"], goals)
        bends, angles = swivel(m, p)
        turning, turns = axial(model, m, q, p, R)
        write_npz(sub / file, **arrays, **angles, **turns)
        limits = headroom(model, q, m.source.fps)
        overlaps = crossings(ev, p)
        dump(dest, dict(record=record, version=args.version, source=signature, review_hash=file_hash(column / name),
                        touch=touch, stages=stages, quantization_rad=drift, trace_hash=file_hash(sub / file),
                        phases=phases, crossings=overlaps, headroom=limits, swivel=bends, knee=knee(r, q, m.source.fps),
                        common_s=common_s, twist=turning,
                        audit_s=perf_counter()-start))
        count += 1
    return dict(clip=record["id"], measured=count, requested=len(args.pairs))


def main():
    p = parser()
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--label", default="audit")
    p.add_argument("--review", default="review")
    args = p.parse_args()
    if not all(x.isidentifier() for x in (args.label, args.review)) or args.label == args.review:
        p.error("invalid audit folder")
    args.version = versions(robot())
    if args.version["git_dirty"]:
        p.error("use a clean checkout")
    args.pairs = pairs(args.methods, args.scales)
    execute(run, [(r, args) for r in records(args)], args.workers)


if __name__ == "__main__":
    main()
