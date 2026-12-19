# G1 kinematic quality

This optional workflow compares exported motions on the Unitree G1 29-DoF model with sphere hands.
It covers single-person, flat-floor motion. Passing means that the clip cleared the selected kinematic
checks. Dynamics, torques, balance, control and training suitability remain untested.

## One recording

Use this branch from its source checkout. The archived `python -m roto.archive.cli one` command and Python `roto.solve` keep
their existing behavior. The quality workflow has its own module entry point.

```sh
uv sync --locked --group quality
.venv/bin/python -m roto.quality --help
.venv/bin/python -m roto.quality walk.bvh --dataset lafan --out out/walk
.venv/bin/python -m roto.quality pose.bvh --dataset boneseed --rig "$SOMA_RIG" --out out/pose
.venv/bin/python -m roto.quality kick_stageii.npz --dataset amass --smplx "$SMPLX" --out out/kick
```

- Use a fresh output directory. A completed run writes `result.json`, even for a rejected clip.
  A passing clip exits with 0. An unresolved, failed or review-only clip exits with 2.
  A usage error can also exit with 2, so check that the result exists.
- `--method v0` is the default. Use `--method v1a` or `--method v1b` to select another initialization.
  Use `--no-repair` for the native SQP result alone. `--seconds 45` caps additional work per recording.
  The initial solve and final admission checks have separate costs.
- `--start-frame` and `--frames` refer to raw source samples for LAFAN1 or AMASS. BONES-SEED uses whole files.
  Choose `--scene unknown` for stairs, props or other missing geometry. The native solve still assumes a floor,
  but the verifier skips the unobservable ground and stance checks and the clip cannot enter the library.
- Install FFmpeg with libx264 and a MuJoCo rendering backend only for the diagnostic films.
  The solve, checks and constrained repair use the CPU.

### Read the output

| File | What to look for |
|---|---|
| `human.npz` | Original clock, source FK, mapped landmarks, slot targets, scale and source metadata |
| `trace.npz`, `solve.json` | Full candidate poses, native and selected paths, stages, cost, timing and termination |
| `initial.npz`, `original.npz` | Before and after the unchanged full-trajectory SQP |
| `targeted/attempts.json` | If repair ran, each window, target ID, candidate, rejection reason and elapsed time |
| `best.npz`, `best.json` | Retained whole motion and its fresh report, including remaining failures |
| `replay.npz`, `dense.json` | FK, supports, witnesses and sampled subframes, plus the denser admission result |
| `library/<stem>.npz` | Exact copy of the retained export only after admission |

The trajectories keep the [standard replay fields](output.md). The quality `info` field records provenance for
the specific stage. Independent QA lives in the matching JSON. Additional arrays are `time` in seconds,
fractional `source_frame` and `qvel` computed from the quantized poses. Root quaternions use scalar first.
Velocities use backward differences and the first interval at frame zero. A single pose has zero velocity.

### How the three inputs differ

BONES-SEED reuses the [SOMA loader](sources.md) with an explicit rig from `roto prepare`. The rig in
`tests/data/soma_rig.npz` represents the public MHR mean identity and is suitable for a proxy experiment only.
Report its use and the discrepancy between raw BVH FK and mapped markers.

LAFAN1 uses BVH channel order, centimetres and Y up. AMASS takes SMPL-X stage II files, with
`SMPLX_MALE.npz`, `SMPLX_FEMALE.npz` or `SMPLX_NEUTRAL.npz` from the user's model directory.
Its shape-dependent FK uses the 22 body joints, axis angles in radians and translations in metres.
These two adapters place G1 slot offsets on source segments. They are new correspondences in this branch.
All methods use the same bound targets within each input. The upstream equality check starts at those targets.

The common representation uses metres, Z up, 30 Hz and the [scale-dependent clock](output.md).
BVH metadata preserves parents, offsets, channel order and frame time. The segment adapters estimate one
floor offset using slowly moving feet and log estimated drift. They never translate each frame to its minimum.
When stance evidence is absent, the support state is unknown and admission is disabled. Source sole and hand
patches are geometric proxies. In particular, a small hand gap is evidence of proximity.

## Matched study

The reference check uses Git object `1f715f3891b9ca5178818079d50aa68139ea9634`. Use a checkout with that
history, an unchanged native core and G1 assets, and commit tracked edits before the run.
Keep licensed recordings, models and results in private storage. The following example uses a local archive root.

```text
DATA/
  boneseed/soma_uniform.tar.gz
  boneseed/metadata/seed_metadata_v004.csv
  lafan/lafan1.zip
  amass/ACCAD.tar.bz2
  amass/SFU.tar.bz2
  amass/Transitions.tar.bz2
```

```sh
.venv/bin/python archive/scripts/quality_sample.py "$DATA" --out out/sample --seed 20261219
.venv/bin/python archive/scripts/quality_study.py out/sample/manifest.json --out out/study \
    --rig "$SOMA_RIG" --smplx "$SMPLX" --workers 4 --seconds 45
```

The sampler hashes within predefined action pools. It takes 24 development clips in four groups, a separate
24-clip branch probe and 12 held-out recordings split equally between ordinary and difficult actions.
It considers a bounded prefix of 3,000 BONES-SEED BVHs and excludes prop and mirrored examples.
Each LAFAN1 input is a predeclared 240-frame excerpt starting at frame 240. Each method solves that entire
excerpt. The panels target specific failure modes and cannot estimate prevalence in the full archives.

A custom manifest is a JSON array with one entry per recording. Each needs a unique `id` starting with
`dev-`, `probe-` or `blind-`, the corresponding `split`, a `group`, `action`, `dataset`, `scene`, `sha256`
of the original file, its relative `path`, a raw `start` and a `count` or null for the rest. Include development
and held-out recordings. Use `archive` and consistent action families for related takes. Deduplicate recordings
and keep neighbours on the same side of the split.

### What the driver does

1. `roto.quality.prepare` creates one human archive per clip. The driver extracts the original Python
   solver with `git archive` inside the study folder, imports it in isolation and runs
   `archive/scripts/quality_baseline.py`. Each solve must reproduce the restored initial and final V0 arrays exactly.
2. `roto.quality.run` saves the three full initializations and refinements under `runs/<id>/`.
   `roto.quality.audit --calibrate` writes development distributions for inspection. It never adjusts
   thresholds automatically. `archive/scripts/quality_freeze.py` locks the inputs, assets, implementation hashes,
   policy and budgets before any held-out solve. It checks duplicate bytes, action families and
   aligned or mirrored short-window distances. The distance screen is a heuristic.
3. `roto.quality.audit --stages` replays all six exports independently. A second replay checks all final
   methods with 16 equal subdivisions of every interval. `roto.quality.repair --mode paired` starts from
   the same V0 on both arms. `roto.quality.library` checks parents, exterior frames, hashes and retained bytes.
   Every split gets its own `release/<split>/index.json` and `library/`.
4. `roto.quality.report` writes `summary.json` and tables of clips, paired differences, events, attempts,
   errors and unresolved cases in `reports/<split>/`. Missing and fallback clips remain in the denominator.
   See `residuals.csv` for the maximum left inside each original interval. A short burst can outlive an alarm.
   The driver records exact stage commands and output in `logs/`. Use a new folder for a new study.

To add development-only post-SQP controls to that study, compare raw proposals with the frozen guards.

```sh
S=out/study
.venv/bin/python archive/scripts/quality_controls.py "$S/inputs" "$S/runs" "$S/audit" "$S/freeze.json" \
    --out "$S/controls" --workers 4 --iterations 7 --seconds 90
```

These controls test fixed regularization, geometry, support, adaptive smoothing, peaks, relations and all
modules together. The flags in `roto.quality.constraints.Modules` select terms in one constrained solve.
The controls retain raw regressions for inspection. They have no admission step.

## Search, verification and repair

### What changes at initialization

V0 already runs forward, reverse and branch-limited IK, dynamic programming and native warm-start cleanup.
The bank contains this restored warm start plus distinct IK passes. Each candidate contains the whole body
and floating base. V1a selects one constant path. V1b minimizes the same objective with two consecutive
indices as its state, taking cubic time in the candidate count and linear time in the clip length.
Neither method charges for changing a label. The native SQP configuration stays fixed.

Node costs use native frame merit. Edges account for actual velocity, task displacement, contact and
compensating motion. The robust three-frame cost uses actual time differences. Relative root rotations use
the rotation logarithm. G1 limited hinges use their signed travel. Invalid nodes and excessive velocity edges
have infinite cost. A disconnected route records its first break. V1b tries wider local bridges with
two-sided IK, and a failed path preserves V0 for inspection with an unresolved status.

### What a pass means

The verifier reloads the exported bytes, reconstructs velocities and reruns FK. Its decisions use the
source, the robot and the fixed policy in `roto.quality.evidence.Policy`. Solver losses are excluded.
The default policy uses the following measurements.

| Check | Evidence and default threshold |
|---|---|
| Geometry | Lowest visual mesh vertices and signed distances on configured self pairs. Limits are 1 mm for ground and 2 mm for self penetration |
| Motion | Hinge, velocity and fixed tendon bounds, quiet-motion acceleration and potentially compensating excursions of at least 1.5 rad |
| Support | Heel and toe corners with hysteresis, confidence and contact mode. Persistent 36 mm float or 4 cm additional slip triggers an event |
| Fidelity | Bound wrist and ankle patch centres, prolonged 175 mm error, local peak retention below 70%, timing and torso-relative forearm order |
| Proximity | A sustained extra gap above 70 mm during a source patch encounter |

The main geometry grid uses four or eight subdivisions, retaining the earlier sample times. Admission checks
sixteen. Finite sampling can still miss a collision. A branch alarm is a hypothesis. Motion can reverse
within the interval, so compare every source increment and the nearby joint curve before assigning a cause.
An original branch alarm blocks automatic admission even when a later candidate clears it.

### How retries stop

Continuation uses the original SQP from the exported solution. Targeted repair merges related events,
extends through a complete support or crossing, and starts with a quarter second of context on either side.
The local SQP freezes the exterior and uses two neighbouring poses for seam derivatives. Depending on the
defect it re-seeds IK, adds subframe constraints, optimizes shared stance anchors, tracks sliding motion,
adapts the acceleration cost or protects peaks and contact order.

Each original defect can fund two rounds with at most three proposals per round. A late proposal is discarded.
An in-progress iteration or a full replay can finish after the deadline. The selected export must pass
whole-clip guards against both the original and the retained motion. The guards check new, moved and worsened
events, endpoint and support drift, peak attenuation and phase. Rejected candidates remain in the trial log.
A clear event alone cannot admit a clip.

## Inspect a case

Run the following in the study layout above. The film shows a fixed world camera, a 20 cm grid,
the human and two robots, and a shared measurement scale.

```sh
S=out/study
MUJOCO_GL=egl .venv/bin/python -m roto.quality.diagnose "$S/inputs" "$S/runs" "$S/audit" \
    dev-branch-03 "$S/media/hands" --repairs "$S/repairs" --after targeted \
    --peak 74 --seconds 1 --measure hands --chain right_arm --view front
```

Use `--after v1a` or `--after v1b` to inspect selection. Use `--blind` for masked columns and open
`key.json` after review. For a stance example, choose `--view feet`, `--measure left_toe_inner_drift`
and `--anchor` at contact onset. Other signals include `right_lift`, `left_reach`, `right_bend`, `turn`
and `left_heel_outer_height`. The output includes `compare.mp4`, `peak.png`, `views.png`, `trace.csv`
and `event.json`. The trace retains unmasked method names.

The report accepts `--reviews reviews.json`. Use an `events` dictionary keyed by `method/event-id` with
`decision` and `note` strings. Record `confirmed`, `false_alarm` or `uncertain` only after inspecting the
matched case. A `fast` dictionary maps each reviewed normal-fast clip ID to its `methods` list.
An incomplete review leaves the confirmed rate unavailable.

For a separate long-recording diagnostic, `archive/scripts/quality_stress.py` reads an AMASS review archive.
Run the same preparation, reference, solve and audit stages in its own folder. Run continuation on
the branch-positive clips with `roto.quality.repair --mode continue`, then use
`archive/scripts/quality_branch_probe.py` with the same budget. `archive/scripts/quality_compensation.py` screens
out fast source intervals before testing a local arm velocity term. Its `--protect` flag adds endpoint
and relation terms. Inspect the full trial with `--after trial --trial PATH.npz`.
These exploratory controls do not change the frozen detector or the release library.
