"""Paired G1 hand clearance experiment on a completed scale pipeline.

python experiment.py RUN DEST --workers 4
Only source "hands" events affect the inter-wrist clearance. Use the standard
review, audit and dense replay on DEST. No selection or control export is replaced.
"""
import argparse
import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np

from roto import kin
from roto.quality.evidence import Evidence
from roto.quality.files import dump, export, load
from roto.quality.source import file_hash
from roto.quality.verify import validate_g1
from roto.retarget.clip import versions, write_npz
from roto.scale import package, pipeline
from roto.scale.motion import COSTS, MotionSolver
from roto.scale.seed import load_path
from roto.scale.study import execute, input_motion, robot
from roto.scale.targets import construct

HANDS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
MINIMUM_M = .001
RAMP_S = .050
ITERATIONS = 16
MODE = "glide-hands"
CONTROL = "glide-lm"


def check(ok, label):
    if not ok:
        raise ValueError(f"unexpected hand-clearance evidence: {label}")


def hand_windows(motion, r):
    """Inclusive windows on the unmodified source, independent of all solver outputs."""
    events = Evidence(motion, r, pipeline.REGULAR).touch
    return [[int(a), int(b)] for a, b, part in events if part == "hands"]


def clearance(frames, fps, nominal, windows):
    """Raised cosine inside each event. A boundary at a clip endpoint needs no fade."""
    check(np.isfinite(nominal) and nominal >= MINIMUM_M and np.isfinite(fps) and fps > 0., "margin or clock")
    schedule = np.full(frames, nominal, float)
    ramp = max(1, round(RAMP_S*fps))
    for a, b in windows:
        check(0 <= a <= b < frames, "window bounds")
        t = np.arange(a, b+1)
        width = min(ramp, (b-a+2)//2)
        lead = t-a+1 if a else width
        tail = b-t+1 if b < frames-1 else width
        u = np.minimum(1., np.minimum(lead, tail)/width)
        target = MINIMUM_M + (nominal-MINIMUM_M)*(.5 + .5*np.cos(np.pi*u))
        schedule[t] = np.minimum(schedule[t], target)
    return schedule


class HandSolver(MotionSolver):
    """Vary one margin where the base solver consumes its signed-distance query.

    The linearization, merit pass, trial and correction all query the current frame
    before reading the margins. The active-pair search uses the original wider band.
    Distances, witness points, Jacobians and cached queries stay physical.
    """
    def __init__(self, r, plan, *, human, seed, windows):
        super().__init__(r, plan, COSTS["glide"], human=human, seed=seed, max_iter=ITERATIONS)
        ids = sorted(self.model.body(name).id for name in HANDS)
        matches = np.flatnonzero(np.all(np.sort(self.coll.body_pairs, axis=1) == ids, axis=1))
        check(len(matches) == 1, "expected exactly one wrist pair")
        self.hand_pair = int(matches[0])
        self.nominal = float(self.margin[self.hand_pair])
        self.hand_margin_m = clearance(self.T, self.fps, self.nominal, windows)
        self._vary = False

    @contextmanager
    def _scheduled(self):
        # correction_stages can call trial_rows. Restore the caller's state on either exit.
        original, self._vary = self._vary, True
        saved = self.margin[self.hand_pair]
        try:
            yield
        finally:
            self.margin[self.hand_pair] = saved
            self._vary = original

    def frame_query(self, t, qt, cutoff, pairs=None):
        if self._vary:
            self.margin[self.hand_pair] = self.hand_margin_m[t]
        return super().frame_query(t, qt, cutoff, pairs)

    def _pass(self, q, with_jac, delta, coll_cutoff):
        with self._scheduled():
            return super()._pass(q, with_jac, delta, coll_cutoff)

    def trial_rows(self, t, q_trial, step):
        with self._scheduled():
            return super().trial_rows(t, q_trial, step)

    def correction_stages(self, stages, q_full, dq, frames):
        with self._scheduled():
            return super().correction_stages(stages, q_full, dq, frames)


def cohort(run):
    cfg, records = package._settings(run)
    check("team" in cfg["scales"] and cfg["cost"] == asdict(COSTS["glide"])
          and cfg["refinement_iterations"] == ITERATIONS, "control settings")
    r = robot()
    windows, specs, chosen = {}, {}, []
    for record in records:
        key = record["id"]
        root = run/key
        motion, _ = package._input(root, cfg, record)
        specs[key] = file_hash(root/"input.json")
        spans = hand_windows(motion, r)
        if spans:
            windows[key] = spans
            chosen.append(record)
    check(chosen, "no source hand events")
    return cfg, chosen, windows, specs


def prepare(run, out, cfg, record, spec_hash):
    src, dst = run/record["id"], out/record["id"]
    motion, source = package._input(src, cfg, record)
    r = robot()
    model = kin.load_model(r.model_path)
    validate_g1(model)
    package._verify_scale(run, cfg, record, "team", motion, source, model, file_hash(r.model_path))
    folder = dst/"team"
    check(folder.resolve() == folder, "linked output")
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in (("input.json", spec_hash), ("human.npz", source),
                         ("targets.npz", load(src/"input.json")["targets_sha256"])):
        dest = dst/name
        check(not dest.is_symlink() and file_hash(src/name) == digest, name)
        if not dest.exists():
            copyfile(src/name, dest)
        check(file_hash(dest) == digest, dest)


def solve(record, windows, args):
    key = record["id"]
    src, root = args.run/key, args.out/key
    folder = root/"team"
    spec = load(root/"input.json")
    check(spec["input_record"] == record and spec["targets_sha256"] == file_hash(root/"targets.npz"), key)
    raw, seed_hash, warm_s = load_path(src, "team/hierarchy")
    control = load(src/"team"/(CONTROL+".json"))
    stages = src/"team"/(CONTROL+"-stages.npz")
    check(control["trace_sha256"] == file_hash(stages) and control["initial_sha256"] == seed_hash
          and control["source_hash"] == spec["human_sha256"], "control")
    identity = dict(method=MODE, scale="team", input_record=record, version=args.version,
                    source_hash=spec["human_sha256"], targets_sha256=spec["targets_sha256"],
                    seed="hierarchy", seed_scale="team", initial_sha256=seed_hash,
                    config=asdict(COSTS["glide"]), max_iter=ITERATIONS,
                    implementation=args.code, control_trace_sha256=control["trace_sha256"],
                    control_export_sha256=control["output_sha256"], hand_windows=windows,
                    pair=list(HANDS), minimum_m=MINIMUM_M, ramp_s=RAMP_S)
    file, trace, dest = folder/(MODE+".npz"), folder/(MODE+"-stages.npz"), folder/(MODE+".json")
    if dest.exists():
        old = load(dest)
        if (any(old.get(k) != v for k, v in identity.items()) or old["output_sha256"] != file_hash(file)
                or old["trace_sha256"] != file_hash(trace)):
            raise FileExistsError("changed hand-clearance job")
        return dict(clip=key, scale="team", method=MODE, reused=True)
    if file.exists() or trace.exists():
        raise FileExistsError("partial hand-clearance output")
    motion, r = input_motion(root), robot()
    check(hand_windows(motion, r) == windows, "changed source windows")
    plan = construct(motion, r)["team"]
    with np.load(root/"targets.npz", allow_pickle=False) as z:
        for k, v in (("time", motion.time), ("source_frame", motion.source_frame),
                     ("team", plan.xyz), ("rotations", plan.rot)):
            np.testing.assert_allclose(z[k], v, atol=1.e-12, rtol=0.)
    # Start with the archived, already projected primary trajectory, including its root.
    with np.load(stages, allow_pickle=False) as z:
        initial = z["initial"]
    check(initial.shape == raw.shape and np.isfinite(initial).all(), "control start")
    start = perf_counter()
    solver = HandSolver(r, plan, human=motion, seed=initial, windows=windows)
    refined, log = solver.refine(initial)
    elapsed = perf_counter()-start
    write_npz(trace, initial=initial, refined=refined, hand_margin_m=solver.hand_margin_m)
    export(file, refined, motion, r, identity)
    dump(dest, dict(**identity, output_sha256=file_hash(file), trace_sha256=file_hash(trace), solver=log,
                    hand_pair=solver.hand_pair, nominal_m=solver.nominal, warm_s=warm_s, solve_s=elapsed,
                    extra_s=elapsed, max_projection_rad=np.max(np.abs(initial[:, 7:] - raw[:, 7:]))))
    return dict(clip=key, scale="team", method=MODE, seconds=round(elapsed, 2), windows=len(windows),
                iters=log["iterations"], reason=log["reason"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    args.run, args.out = args.run.resolve(strict=True), args.out.resolve()
    if args.workers < 1 or args.out.is_relative_to(args.run) or args.run.is_relative_to(args.out):
        parser.error("use disjoint directories and positive workers")
    args.version = versions(robot())
    if args.version["git_dirty"] is not False or not args.version["git_commit"]:
        parser.error("use a clean checkout")
    args.code = {"experiment.py": file_hash(Path(__file__))}
    cfg, chosen, windows, specs = cohort(args.run)
    settings = dict(settings_sha256=file_hash(args.run/"settings.json"), implementation=args.code,
                    version=args.version, control=CONTROL, method=MODE, scale="team", iterations=ITERATIONS,
                    scanned=specs, ids=[r["id"] for r in chosen], windows=windows,
                    pair=HANDS, minimum_m=MINIMUM_M, ramp_s=RAMP_S)
    path = args.out/"hand-clearance.json"
    if args.out.exists() and any(args.out.iterdir()) and not path.is_file():
        parser.error("use a fresh output or an existing hand-clearance run")
    pipeline.write_once(path, settings)
    for record in chosen:
        prepare(args.run, args.out, cfg, record, specs[record["id"]])
    pipeline.write_once(args.out/"manifest.json", chosen)
    jobs = [(r, windows[r["id"]], args) for r in chosen]
    if args.workers != 1:
        return execute(solve, jobs, args.workers)
    results = []
    for i, job in enumerate(jobs, 1):
        results.append(solve(*job))
        print(json.dumps(dict(done=i, total=len(jobs), **results[-1])), flush=True)
    return results


if __name__ == "__main__":
    main()
