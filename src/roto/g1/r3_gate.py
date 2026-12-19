"""R3 candidate ledger. Score whole exports at the original clock and keep each unsuccessful attempt."""
from dataclasses import asdict
from time import perf_counter

import numpy as np

from roto.g1 import shoulder_trial
from roto.g1.r3_metrics import Reading, checked, save
from roto.g1.r3_repair import Assist, trial
from roto.g1.r3_select import decide
from roto.g1.r3_solver import replay, retries, solve, trigger
from roto.quality.files import dump
from roto.quality.source import file_hash

SEEDS = ("firm", "arms")
CUE = Assist(gain=2.)
AXIS = .35


def axis_checks(pre, post):
    """Require a measurable local and full-side reduction in projected cancellation, not only a missed flag."""
    pairs = list(zip(pre, post, strict=True))
    for a, b in pairs:
        if any(a[k] != b[k] for k in ("side", "start", "stop")):
            raise ValueError("shoulder evidence windows changed")
    if len(pairs) < 3:
        raise ValueError("no local shoulder observation")
    affected = {a["side"] for a, _ in pairs[:-2]}
    for side in affected:
        local = [(a["cancellation"], b["cancellation"]) for a, b in pairs[:-2] if a["side"] == side]
        if max(a-b for a, b in local) < .25 or any(b > a+.1 for a, b in local):
            return ["weak_axis_local"]
        (before, after), = [(a, b) for a, b in pairs[-2:] if a["side"] == side]
        if after["cancellation"] > .9*before["cancellation"]:
            return ["weak_axis_full"]
    return []


def panels(primary, candidates, allowance, *, compare=False, axis=None):
    """Compute every protection once. A continuation never participates in the deployed decision."""
    start = perf_counter()
    keys = list(candidates)
    if "base" in keys or not set(keys) <= {*SEEDS, "cue", "more", "axis"}:
        raise ValueError("invalid candidate name")
    all_items = {"base": primary, **candidates}
    _, result = decide(primary, list(candidates.values()), allowance)
    scores = dict(zip(all_items, result.pop("scores"), strict=True))
    if "axis" in candidates:
        scores["axis"]["reasons"].extend(axis_checks(axis["pre"], axis["post"]))
    groups = dict(seed=SEEDS, cue=("cue",), axis=("axis",), noaxis=(*SEEDS, "cue"), full=(*SEEDS, "cue", "axis"))
    if compare:
        groups["more"] = ("more",)
    selected = {}
    for name, group in groups.items():
        eligible = [k for k in ("base", *group) if k in scores and not scores[k]["reasons"]]
        selected[name] = min(eligible, key=lambda k: (bool(scores[k]["alerts"]), scores[k]["loss"]))
    for field in ("selected", "changed", "remaining", "sha256"):
        result.pop(field)
    return dict(**result, scores=scores, selected=selected, decision_s=perf_counter()-start)


def as_result(item, *, attempted=False, changed=False, work=0., review=0., choice=0., code=None):
    """Keep standalone costs in addition to total worker time including unused retries."""
    row = item.row
    alone = row["seconds"]
    screened = not trigger(row)
    extra = work+review+choice
    updated = dict(row, released=int(screened), alerts=trigger(row), retry=attempted, changed=changed,
                   selected=row["method"], selectedSeconds=alone, parentSeconds=alone, retryGeneration=work,
                   retryCheck=review, decisionSeconds=choice, seconds=alone+work+choice,
                   measuredSeconds=row["measuredSeconds"]+extra, trace_key=code)
    return Reading(updated, item.traces, item.details)


def resolved(primary, trials, report, code, track_keys):
    """Each route pays for all of its trials, even if they fail or the original solution wins."""
    key = report["selected"][code]
    included = report["included"][code]
    work = sum(report["work_s"][k] for k in included)
    review = sum(report["review_s"][k] for k in included)
    choice = report["decision_s"]
    other = primary if key == "base" else trials[key]
    result = as_result(other, attempted=bool(included), changed=key != "base", work=work,
                       review=review, choice=choice, code=track_keys[key])
    result.row.update(parentSeconds=primary.row["seconds"], seconds=primary.row["seconds"]+work+choice,
                      measuredSeconds=primary.row["measuredSeconds"]+work+review+choice)
    if code == "full" and result.row["released"] < (not trigger(primary.row)):
        raise ValueError("attempted to replace a clean primary")
    return result


def evaluate(ctx, args, profile, base, directory):
    """Run alternate starts on R3 first. A source-guided trial is independent of both alternate solutions."""
    record = ctx.spec["input_record"]
    trials, work, inspection, metadata = {}, {}, {}, {}
    cue = axis = None
    if trigger(base.row):
        pairs, receipts, extra = retries(ctx, args, profile, SEEDS)
        for scale, name in pairs:
            key = name.split("-", 1)[1]
            trials[key] = checked(ctx, scale, name)
        work["seed"] = extra
        cue = trial(ctx, args, profile, base, CUE, "cue")
        if cue is not None:
            name, meta = cue
            work["cue"] = meta["solve_s"]
            receipts["cue"] = meta
            replay(record, args, [("r3", name)])
            trials["cue"] = checked(ctx, "r3", name)
        events = shoulder_trial.windows(base)
        if events:
            name, axis = shoulder_trial.refine(ctx, args, profile, base, events, "axis", AXIS)
            work["axis"] = axis["solve_s"]
            receipts["axis"] = axis
            replay(record, args, [("r3", name)])
            trials["axis"] = checked(ctx, "r3", name)
        if args.continuation:
            name, meta = solve(ctx, args, profile, "more", budget=sum(work.values()))
            work["more"] = meta["solve_s"]
            receipts["more"] = meta
            replay(record, args, [("r3", name)])
            trials["more"] = checked(ctx, "r3", name)
        for key, receipt in receipts.items():
            if receipt.get("skipped"):
                metadata[key] = receipt
                continue
            path = ctx.root/"r3"/(receipt["method"]+".json")
            row = trials[key].row
            if receipt["output_sha256"] != row["exported"]:
                raise ValueError("trial changed after replay")
            metadata[key] = dict(method=row["method"], receipt=file_hash(path), initial=receipt["projected"],
                                 output=row["exported"], iterations=receipt["solver"]["iterations"],
                                 solve_s=receipt["solve_s"], budget_s=receipt.get("budget_s"))
        inspection["seed"] = sum(trials[k].row["measuredSeconds"]-trials[k].row["seconds"]
                                  for k in SEEDS if k in trials)
        for k in ("cue", "axis", "more"):
            if k in trials:
                inspection[k] = trials[k].row["measuredSeconds"]-trials[k].row["seconds"]
    report = panels(base, trials, ctx.allowance, compare=args.continuation, axis=axis)
    if not all(np.isfinite(x) and x >= 0. for x in (*work.values(), *inspection.values())):
        raise ValueError("invalid timing")
    included = {k: [k] if k in work else [] for k in report["selected"] if k != "full"}
    included["noaxis"] = included["seed"] + included["cue"]
    included["full"] = included["noaxis"] + included["axis"]
    report.update(profile=profile, trials=metadata, work_s=work, review_s=inspection, included=included,
                  cue=asdict(CUE), axis=AXIS, active=None if cue is None else cue[1]["active"])
    keys = dict(base=profile)
    for key, item in trials.items():
        keys[key] = profile+"_try_"+key
        save(directory, keys[key], as_result(item, code=keys[key]))
    dump(directory/(profile+"-decision.json"), report)
    output = {profile+"_"+k: resolved(base, trials, report, k, keys) for k in report["selected"]}
    return output, report
