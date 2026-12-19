"""Equal-budget comparison of unmodified SQP continuation and evidence-directed window refinement."""
import argparse
import copy
import json
import shutil
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .. import kin
from ..retarget import Solver, SqpConfig, problem_from_source, warm
from ..retarget.clip import versions
from .accept import active, compare, guard, matches, windows
from .audit import fingerprint, geometry
from .constraints import Modules
from .evidence import Policy
from .files import dump, export, load
from .refine import Refiner
from .search import cheapest
from .selection import distinct, generate, score
from .source import Motion, file_hash
from .verify import Verifier


def local_path(refiner, part):
    """Reseed from the opposite elbow direction and propagate in both time directions. Freeze the two-frame halo."""
    from .. import ocp

    sv = refiner.sv
    bank = generate(sv)
    paths = {"retained": refiner.reference, **{n: bank.q[:, k] for k, n in enumerate(bank.names)}}
    side = "left" if part.startswith("left") else "right"
    name = side + ("_shoulder_roll_joint" if part.endswith("arm") else "_hip_roll_joint")
    index = sv.model.joint(name).qposadr[0]
    for step, t in ((1, 0), (-1, sv.T - 1)):
        q = refiner.reference.copy()
        q[t, index] += (1. if q[t, index] < 0. else -1.) * 1.3
        q[t, sv.hinge_qpos] = sv.clip_hinges(q[t, sv.hinge_qpos])
        cache = ocp.DenseCache()
        q[t] = warm.FrameProblem(sv, t, True).solve(q[t], warm.WARM_ITER_FIRST, cache)[0]
        empty = np.zeros(sv.T)
        paths[f"reseed_{step}"] = warm.sequential_pass(sv, step, cache, (q, empty, empty, empty), 1)[0]
    names, poses = distinct(paths)
    costs = score(sv, poses, np.arange(sv.T) / sv.fps)
    costs.node[~refiner.active, 1:] = np.inf
    route = cheapest(costs)
    if route.pick is None:
        return None, dict(first_break=route.first_break, labels=names)
    q = refiner.v.r.q.copy()
    q[refiner.begin:refiner.end] = poses[np.arange(sv.T), route.pick]
    return q, dict(labels=names, pick=route.pick)


def settings(category, weight=1.):
    return Modules(geometry=True, support=category == "support", adaptive=category == "jitter",
                   peaks=category == "peak", relations=category == "relations", weight=weight,
                   endpoints=category in ("endpoint", "support", "relations", "peak"))


def retry_modules(category, attempts, ids):
    """Respond to a rejected proposal without changing either the hard bounds or the comparison policy."""
    failed = [a for a in attempts if not a["accepted"] and set(a["targets"]).intersection(ids)]
    module = settings(category, .5 if failed else 2.)
    if failed and category in ("peak", "relations"):
        reasons = failed[-1]["reasons"]
        if any("float" in r or "slip" in r or r.startswith("support:") for r in reasons):
            module = replace(module, support=True)
    if failed and category == "support":
        if any(r.startswith(("phase:", "attenuation:")) for r in failed[-1]["reasons"]):
            module = replace(module, preserve_lift=True)
    return module


def trial_poses(model, old, new, shorten):
    """At most three exports per round. Retractions use the same root convention as the replay."""
    yield 1., new
    if shorten:
        step = kin.differentiate(model, old, new)
        for fraction in (.75, .5):
            yield fraction, kin.integrate(model, old, step, fraction)


def summarize_events(original, final, attempted):
    def summarize(e):
        remaining = active(final["events"], [e])
        state = "unchanged"
        if not remaining:
            state = "cleared"
        elif remaining[0]["value"] < e["value"]:
            state = "reduced"
        return dict(id=e["id"], kind=e["kind"], part=e["part"], attempted=e["id"] in attempted, state=state,
                    remaining=[r["id"] for r in remaining])
    return [summarize(e) for e in original["events"]]


def run_arm(v, original, initial, out, mode, seconds, provenance, *, force_modules=None, max_rounds=2):
    """Wall clock includes candidate generation, export and full independent replay. Do not admit late trials."""
    out.mkdir(parents=True, exist_ok=True)
    attempts, attempted = [], set()
    tic = time.perf_counter()
    deadline = tic + seconds
    best, path, current = original, initial, v
    rounds = Counter()
    reason = "no_more_hypotheses"
    while (best["events"] or (force_modules is not None and not attempts)) and time.perf_counter() < deadline:
        if mode == "continue":
            if attempts:
                reason = "native_stop"
                break
            targets = best["events"]
            region = dict(first=0, last=best["frames"] - 1, family="continue")
            module = None
        elif force_modules is not None:
            if attempts:
                break
            targets = best["events"]
            region = dict(first=0, last=best["frames"] - 1, family="ablation")
            module = force_modules
        else:
            region = None
            for block in windows(best, v.fps):
                # Each original event can only fund two attempts, even if its peak frame or ID changed.
                ids = [e["id"] for e in original["events"] if active(block["events"], [e])]
                if not ids or max(rounds[i] for i in ids) >= max_rounds:
                    continue
                region = block.copy()
                targets = region.pop("events")
                retry = max(rounds[i] for i in ids)
                category = region["family"]
                if retry:
                    grow = round(.32 * v.fps)
                    region["first"] = max(0, region["first"] - grow)
                    region["last"] = min(best["frames"] - 1, region["last"] + grow)
                module = retry_modules(category, attempts, ids) if retry else settings(category)
                break
            if region is None:
                break
        ids = [e["id"] for e in original["events"] if active(targets, [e])]
        attempted.update(ids)
        rounds.update(ids)
        index = len(attempts) + 1
        begin = time.perf_counter()
        log = dict(index=index, **region, targets=ids, accepted=False, modules=asdict(module) if module else None,
                   candidates=[])
        attempts.append(log)
        old = current.r.q
        try:
            if module is None:
                solver = Solver(problem_from_source(v.motion.source, v.robot), SqpConfig())
                q, info = solver.refine(old, deadline=deadline)
                log.update(iterations=info["iterations"], stop=info["reason"], history=info["history"])
            else:
                refiner = Refiner(current, best, region["first"], region["last"], module)
                seed = None
                if region["family"] == "branch":
                    seed, log["local_dp"] = local_path(refiner, targets[0]["part"])
                q, history = refiner.solve(initial=seed, max_iter=7, deadline=deadline)
                log.update(history=history, iterations=len(history))
            log["solve_s"] = time.perf_counter() - begin
            if time.perf_counter() >= deadline:
                log.update(reasons=["time_limit"])
                reason = "time_limit"
                break
            if np.array_equal(old, q):
                log.update(reasons=["stationary_or_infeasible"])
                continue
            shorten = mode == "targeted" and region["family"] in ("support", "relations", "peak", "jitter", "endpoint")
            for alpha, proposal in trial_poses(v.g.model, old, q, shorten):
                suffix = "" if alpha == 1 else f"-{round(100 * alpha)}"
                candidate = out / f"try-{index:02d}{suffix}.npz"
                export(candidate, proposal, v.motion, v.robot,
                       dict(mode=mode, versions=provenance, input=initial.name, parent_sha256=best["export_sha256"],
                            modules=log["modules"], window=[region["first"], region["last"]], fraction=alpha),
                       frozen=(path, region["first"], region["last"]))
                trial = copy.copy(current)
                record = trial.check(candidate)
                dump(candidate.with_suffix(".json"), record)
                verdict = compare(original, best, record, targets, replay=trial)
                verdict.update(file=candidate.name, fraction=alpha, sha256=record["export_sha256"],
                               max_changed_rad=float(np.abs(proposal[:, 7:] - old[:, 7:]).max()))
                if time.perf_counter() >= deadline:
                    verdict["accepted"] = False
                    verdict["reasons"].append("time_limit")
                    reason = "time_limit"
                log["candidates"].append(verdict)
                log.update(verdict)
                if verdict["accepted"]:
                    best, path, current = record, candidate, trial
                    break
                if reason == "time_limit" or not (verdict["cleared"] or verdict["improved"]):
                    break
            if reason == "time_limit":
                break
        except (ValueError, RuntimeError, FloatingPointError) as ex:
            log.update(reasons=["solver_error"], error=str(ex))
        finally:
            log["seconds"] = time.perf_counter() - begin
    if not best["events"]:
        reason = best["status"]
    elif time.perf_counter() >= deadline:
        reason = "time_limit"
    elapsed = time.perf_counter() - tic
    # The selected bytes are exactly the bytes assessed above, including the original on fallback.
    dest = out / "best.npz"
    shutil.copyfile(path, dest)
    if file_hash(dest) != best["export_sha256"]:
        raise ValueError("best replay mismatch")
    dump(out / "best.json", best)
    result = dict(clip=v.id, mode=mode, budget_s=seconds, seconds=elapsed, stop=reason, retained=path.name,
                  status=best["status"], attempts=attempts, events=summarize_events(original, best, attempted),
                  rejected=sum(not a["accepted"] for a in attempts), remaining=len(best["events"]),
                  regressions=guard(original, best), final_hash=best["export_sha256"],
                  new_severe=[a for a in best["events"] if a["severity"] == "severe"
                              and not any(matches(a, e) for e in original["events"])])
    dump(out / "attempts.json", result)
    return result


def job(args):
    human, runs, audit, out, label, seconds, mode = args
    name = human.parent.name
    dst = out / name
    try:
        info = load(runs / name / "solve.json")
        original = load(audit / name / (label + ".json"))
        if original.get("fallback") or info["methods"][label]["fallback"]:
            return dict(id=name, status="unresolved")
        if not original["events"] and mode in ("paired", "continue", "targeted"):
            return dict(id=name, status=original["status"], skipped=True)
        file = runs / name / (label + ".npz")
        if file_hash(human) != original["input_sha256"] or file_hash(file) != original["export_sha256"]:
            raise ValueError("changed source or export")
        geo = geometry()
        provenance = versions(geo.robot)
        cfg = Policy(**load(audit / "policy.json")["policy"])
        if load(audit / "policy.json") != fingerprint(cfg):
            raise ValueError("changed verifier")
        v = Verifier(geo.robot, Motion.load(human), cfg, geo)
        check = v.check(file)
        if check["events"] != original["events"] or check["metrics"] != original["metrics"]:
            raise ValueError("failed to reproduce original verification")
        dst.mkdir(parents=True, exist_ok=True)
        config = dict(versions=provenance, start=label, budget_s=seconds, policy=cfg.fingerprint,
                      source=original["input_sha256"], original=original["export_sha256"], mode=mode)
        if (dst / "config.json").exists() and load(dst / "config.json") != config:
            raise FileExistsError("different experiment in output directory")
        dump(dst / "config.json", config)
        shutil.copyfile(file, dst / "original.npz")
        dump(dst / "original.json", original)
        picked = {}
        for arm in (("continue", "targeted") if mode == "paired" else (mode,)):
            dest = dst / arm
            if (dest / "attempts.json").is_file():
                res = load(dest / "attempts.json")
                if file_hash(dest / "best.npz") != res["final_hash"]:
                    raise ValueError("stale repair")
            else:
                modules = None if arm in ("continue", "targeted") else Modules(**{arm: True})
                res = run_arm(v, check, file, dest, arm, seconds, provenance, force_modules=modules)
            picked[arm] = dict(remaining=res["remaining"], status=res["status"], seconds=res["seconds"],
                               rejected=res["rejected"], attempted=len(res["attempts"]))
        return dict(id=name, status="ok", before=len(check["events"]), **picked)
    except Exception:
        fail = dict(id=name, status="error", error=traceback.format_exc())
        dump(dst / "failure.json", fail)
        return fail


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "runs", "audit"):
        p.add_argument(name, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=45.)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--start", choices=("v0", "v1a", "v1b"), default="v0")
    p.add_argument("--split", choices=("dev", "probe", "blind"), required=True)
    p.add_argument("--mode", choices=("paired", "continue", "targeted", "geometry", "support", "adaptive",
                                      "peaks", "relations"), default="paired")
    p.add_argument("--clip", nargs="+")
    args = p.parse_args()
    names = sorted(args.inputs.glob(f"{args.split}-*/human.npz"))
    if args.clip:
        names = [x for x in names if x.parent.name in args.clip]
    if not names or args.seconds <= 0 or args.workers < 1 or (args.clip and len(names) != len(set(args.clip))):
        p.error("require inputs and a positive time budget")
    jobs = [(x, args.runs, args.audit, args.out, args.start, args.seconds, args.mode) for x in names]
    errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(job, jobs):
            print(json.dumps(result), flush=True)
            errors += result["status"] == "error"
    if errors:
        raise SystemExit(f"{errors} failures")


if __name__ == "__main__":
    main()
