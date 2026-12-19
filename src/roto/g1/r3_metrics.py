"""Construct a method's decision state only from its own mapped reference and shared source evidence."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from roto import kin
from roto.g1 import r3_signals as signals
from roto.quality.evidence import Evidence, phase_curves, smooth
from roto.quality.files import clean, dump, load
from roto.quality.replay import read_export
from roto.quality.source import file_hash
from roto.retarget.clip import write_npz
from roto.scale import audit, decision, local, pipeline, review, slidecheck, study, tables
from roto.scale.targets import KEYS, SCALES


@dataclass
class Context:
    root: Path
    motion: object
    model: object
    evidence: object
    goals: dict
    feet: dict
    allowance: np.ndarray
    spec: dict

    @classmethod
    def read(cls, root):
        m, robot, spec = study.input_motion(root), study.robot(), load(root/"input.json")
        if file_hash(root/"targets.npz") != spec["targets_sha256"]:
            raise ValueError("changed targets")
        with np.load(root/"targets.npz", allow_pickle=False) as z:
            if (not np.array_equal(z["time"], m.time) or not np.array_equal(z["source_frame"], m.source_frame)
                    or m.source.fps != signals.FPS or len(m.time) < 4
                    or not np.allclose(np.diff(m.time), 1./signals.FPS, atol=1.e-11, rtol=0.)):
                raise ValueError("unaligned input clock")
            goals = {k: z[k] for k in (*SCALES, "rotations")}
        evidence = Evidence(m, robot, pipeline.REGULAR)
        feet = slidecheck.mapped_soles(evidence.soles, m.joints, goals)
        return cls(root, m, kin.load_model(robot.model_path), evidence, goals, feet, signals.budget(m), spec)


@dataclass
class Reading:
    row: dict
    traces: dict
    details: dict


def norm_mm(x):
    return 1.e3*np.linalg.norm(x, axis=-1)


def own_phases(t, z, feet, p, soles, phases):
    """Phase anchors stay with the source. Recompute the peak, flank and whole-curve errors vs the mapped goal."""
    reference = phase_curves(feet, z[:, 1:3].mean(1), z[:, 16:18], z[:, 20:22], t)
    result = phase_curves(soles, p[:, 2:4].mean(1), p[:, 8:10], p[:, 12:14], t)
    curves = {k: smooth(np.stack((reference[k], result[k]), axis=1), signals.FPS) for k in reference}
    corrected = []
    for ev in phases:
        a, f, b = (ev[tag] for tag in ("start", "frame", "stop"))
        x = curves[ev["kind"]]
        if ev["unit"] == "deg":
            x = np.rad2deg(x-x[0])
        elif ev["unit"] == "mm":
            x = 1000.*x
        np.testing.assert_allclose(x[f], [ev["mapped_top"], ev["actual_top"]], atol=1.e-6, rtol=0.)
        diff = x[:, 1]-x[:, 0]
        out = {k: v for k, v in ev.items() if not k.startswith("target_")}
        out.update(high_error=diff[f], left_error=diff[a], right_error=diff[b],
                   curve_rmse=np.sqrt(np.mean(diff[a:b+1]**2)))
        corrected.append(out)
    return corrected


def own_arrays(arrays, p, t, z, phases):
    """Never reuse a column implicitly anchored on the team skeleton for R3 scoring."""
    actual = p[:, audit.ENDS]
    error = actual-z[:, KEYS]
    relative = error - (p[:, :1]-z[:, :1])
    lag = round(.1*signals.FPS)
    for key, values in [("wrist", error[:, :2]), ("ankle", error[:, 2:]), ("base", p[:, 0]-z[:, 0]),
                        ("relativeW", relative[:, :2]), ("relativeA", relative[:, 2:]),
                        ("travelW", error[lag:, :2]-error[:-lag, :2]),
                        ("travelA", error[lag:, 2:]-error[:-lag, 2:]), ("kneePos", p[:, 4:6]-z[:, 4:6]),
                        ("relKnee", p[:, 4:6]-z[:, 4:6]-(p[:, :1]-z[:, :1]))]:
        arrays[key] = norm_mm(values)
    for original, measured in (("ownW", "wrist"), ("ownA", "ankle"), ("ownBase", "base"),
                               ("ownRelW", "relativeW"), ("ownRelA", "relativeA"), ("ownKnee", "kneePos")):
        np.testing.assert_allclose(arrays[measured], arrays[original], atol=1.e-6, rtol=0.)
    speed = review.speed_peaks(t, z[:, KEYS], actual)
    spatial = [e for e in phases if e["unit"] == "mm"]
    arrays.update(top=np.abs([e["high_error"] for e in spatial]),
                  flank=np.abs([e[k] for e in spatial for k in ("left_error", "right_error")]),
                  curve=np.array([e["curve_rmse"] for e in spatial]), speedHit=np.array([e["hit"] for e in speed]),
                  speedPhase=np.array([e["abs_ms"] for e in speed]),
                  speedErr=np.array([abs(e["ratio"]-1.) for e in speed]))
    return speed


def contacts(ctx, scale, soles):
    if not ctx.evidence.known:
        return []
    return slidecheck.measure(ctx.motion.time, ctx.evidence.soles, {"export": soles}, own={"export": ctx.feet[scale]})


def contact_metrics(events):
    extra = {}
    for reference in slidecheck.REFERENCES:
        for mode in ("stance", "slide"):
            group = [s for s in events if s["mode"] == mode and s["reference"] == reference]
            key = reference+"_"+mode
            extra[key+"N"] = len(group)
            for field in ("net_error_mm", "max_drift_mm", "max_added_mm", "actual_jitter_mm", "direction_deg"):
                values = [e[field] for e in group if e[field] is not None]
                extra[key+"_"+field] = np.median(values) if values else None
    return extra


def checked(ctx, scale, name, label="audit"):
    start = perf_counter()
    folder, record = ctx.root/scale, ctx.spec["input_record"]
    file = name+".json"
    row, data, checked = tables.read_record(ctx.root.parent, record, scale, name, "review", label)
    meta, report, dense = [load(d/file) for d in (folder, folder/"review", folder/"dense")]
    if "trace_sha256" in meta and file_hash(folder/(name+"-stages.npz")) != meta["trace_sha256"]:
        raise ValueError("changed stage archive")
    if (meta["input_record"] != record or meta["source_hash"] != ctx.spec["human_sha256"]
            or meta.get("targets_sha256", ctx.spec["targets_sha256"]) != ctx.spec["targets_sha256"]
            or meta["scale"] != scale or meta["method"] != name):
        raise ValueError("mismatched source or scale")
    for evidence, cfg in ((report, pipeline.REGULAR), (dense, pipeline.DENSE)):
        review.validate(evidence, cfg)
        if (evidence["export_sha256"] != row["exported"] or evidence["policy"] != cfg.fingerprint
                or evidence["source_hash"] != ctx.spec["human_sha256"] or evidence["method"] != name
                or evidence["scale"] != scale or evidence["clip"] != record["id"]
                or evidence["frames"] != len(ctx.motion.time)):
            raise ValueError("mismatched evaluation")
    if (dense["trace_sha256"] != file_hash(folder/"dense"/(name+".npz"))
            or dense["metrics"]["interpolated_checks"] != 15*(row["frames"]-1)):
        raise ValueError("incomplete dense replay")

    q, _ = read_export(folder/(name+".npz"), ctx.model, ctx.motion)
    p, rot = local.body_poses(study.robot(), q)
    t, z = ctx.motion.time, ctx.goals[scale]
    with np.load(folder/"review"/(name+".npz"), allow_pickle=False) as trace:
        np.testing.assert_allclose(trace["actual"], p[:, audit.ENDS], atol=1.e-8, rtol=0.)
        soles = trace["sole"]
    phases = own_phases(t, z, ctx.feet[scale], p, soles, checked["phases"])
    for k in ("wrist95", "ankle95", "relativeW95", "relativeA95", "base95"):
        row["team_"+k] = row[k]
    speed = own_arrays(data, p, t, z, phases)
    report = dict(report, speed_peaks=speed)
    row.update(tables.summarize(data))
    row.update(within80_20=bool(row["wristMax"] <= 80. and row["ankleMax"] <= 20.),
               pelvisDrift=bool(row["baseMax"] >= 50. or row["pelvisDegMax"] >= 30.),
               denseChecks=dense["metrics"]["interpolated_checks"], denseSeconds=dense["review_s"],
               denseReview=file_hash(folder/"dense"/file), goal_hash=ctx.spec["targets_sha256"])
    for name_, metric in (("ground", "ground_max_mm"), ("self", "self_max_mm"), ("limit", "limit_max"),
                          ("velocity", "velocity_max"), ("tendon", "tendon_max")):
        value = dense["metrics"][metric]
        row[name_+"Regular"] = row[name_]
        row[name_] = max(row[name_], value) if value is not None and row[name_] is not None else None

    issues = pipeline.disposition(row, dense)
    row.update(regularIssues=dict(row["issues"]), denseIssues=dense["issues"], flagged=issues,
               screened=int(not issues), passed=int(not row["issues"] and not dense["issues"]))
    row["issues"] = {k: max(row["issues"].get(k, 0), dense["issues"].get(k, 0))
                     for k in row["issues"].keys() | dense["issues"].keys()}
    row = decision.enrich(row, report, checked, folder/label/file)
    # Keep native and dense warnings in separate matching channels. One cannot cover a moved event in the other.
    for key, windows in decision.evidence(dict(dense, speed_peaks=speed), checked).items():
        if key[0] in (*decision.PROTECTED, "jitter", "world"):
            row["evidence"][("dense_"+key[0], key[1])] = windows
    for event_ in checked["swivel"]["strict"]["windows"]:
        if event_["part"].endswith("_leg"):
            key = ("knee", event_["part"])
            row["evidence"].setdefault(key, []).append((event_["start"], event_["stop"], event_["peak"],
                                                       np.deg2rad(event_["peak_deg"])))
    contact = contacts(ctx, scale, soles)
    row.update(contact_metrics(contact))
    hand, extreme, hand_trace = signals.hand(ctx.goals["rotations"], rot)
    row.update(hand)
    turns = signals.turns(q, ctx.allowance)
    row["returnRad"] = max((h["extra"] for h in turns), default=None)
    row["wristReturn"] = max((h["extra"] for h in turns if h["hinge"] in (19, 20, 21, 26, 27, 28)), default=None)
    elbow = signals.elbows(ctx.motion, p)
    lateral = elbow[..., 2]
    row.update(tables.dist("elbowOffset", lateral[np.isfinite(lateral)]))
    row["extraReviewSeconds"] = perf_counter()-start
    row["measuredSeconds"] = sum(row[k] for k in ("seconds", "reviewSeconds", "auditSeconds", "denseSeconds",
                                                   "extraReviewSeconds"))
    data.update(hand_trace, elbowVectors=elbow, q=q[:, 7:], actual=p[:, audit.ENDS], baseXYZ=p[:, 0],
                relativeXYZ=p[:, audit.ENDS]-p[:, :1], ownXYZ=z[:, KEYS], ownBaseXYZ=z[:, 0])
    details = dict(phases=phases, supports=contact, returns=turns, hand=extreme, speed=speed, issues=issues,
                   local=checked["stages"]["export"], bends=checked["swivel"]["strict"]["windows"],
                   events=report["events"], subphase=report["branch_review"], crossings=checked["crossings"],
                   dense_events=dense["events"])
    return Reading(row, data, clean(details))


def flat(row):
    return clean({k: v for k, v in row.items() if k not in ("twist", "net", "evidence", "crossings")})


def save(directory, code, reading):
    directory.mkdir(exist_ok=True, parents=True)
    file = directory/(code+".npz")
    trace = reading.traces
    write_npz(file, **trace)
    row = dict(flat(reading.row), code=code, evidence_hash=file_hash(file))
    dump(directory/(code+".json"), dict(row=row, **reading.details))
    return row
