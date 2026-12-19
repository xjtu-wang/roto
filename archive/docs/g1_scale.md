# G1 Scale study

Run one or more recordings through the 29-DoF Unitree G1, inspect exported poses at the original speed,
and compare spatial mappings and solver variants. The [kinematic quality workflow](kinematic_quality.md)
remains available with its own sampling clock, surface metrics and initialization controls. Its numerical
results belong to a separate experiment.
The [recorded study protocol](../studies/g1-scale/README.md) lists the fixed comparison arms,
cohorts and selection criteria for the 48-recording evaluation.

## Run one motion

Use a clean checkout. Install the quality group and set paths to the models you own. A matching SOMA
rig matters even for motions with the same joint names. The test fixture rig is for tests only.
The optimizer runs on the CPU. Use one BLAS thread per worker.

```sh
uv sync --locked --group quality
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m roto.scale --help
.venv/bin/python -m roto.scale walk.bvh --dataset lafan --start 240 --count 240 --out out/walk --dense
.venv/bin/python -m roto.scale reach.bvh --dataset boneseed --rig "$SOMA_RIG" --out out/reach
.venv/bin/python -m roto.scale kick_stageii.npz --dataset amass --smplx "$SMPLX" --out out/kick
.venv/bin/python -m roto.scale.package out/walk out/walk-g1
```

- Use a single person on level ground. All three mappings share the recording's time in seconds at
  120 Hz. The time grid is interpolated and carries the corresponding fractional source-frame numbers.
  More samples do not increase capture bandwidth. `--start` and `--count` refer to original samples.
  The SOMA adapter reads a full BVH. AMASS takes SMPL-X stage II records and the corresponding
  `SMPLX_FEMALE.npz`, `SMPLX_MALE.npz` or `SMPLX_NEUTRAL.npz` body file.
- The default path uses the `team` mapping with the `glide` profile. The latter optimizes the full
  pose including both arms. To reproduce all three mappings, pass `--scales native team r3`.
  `--controls` adds three comparison outputs per mapping. `--dense` replays each final pose stream
  at 16 subdivisions per sample interval, plus the hierarchy control if requested.
- A completed invocation can have unresolved clips. Check `screened.json` and `pending.json`.
  The archives contain only G1 poses, velocities, clock, frame numbers, joint names, a stem and a
  reduced receipt. The archive writer verifies sources, selected and rejected candidates, the decision
  and export digests, then reads each archived pose and velocity back. Keep the run and its source
  files together until packaging has finished. It writes separate ZIP and CSV files per mapping
  and review status, plus `index.json` with hashes.
- `screened` means the configured kinematic checks cleared. It gives no guarantee of physical
  stability, balance, controllability, actuator feasibility or safety on hardware. Geometric sampling
  can miss motion between queried instants. Self-clearance uses the model's declared collision pairs.

## Three targets on a common clock

The two wrists are the wrist-yaw body origins and the two ankles are the ankle-roll body origins.
Distances use both sides and are reported separately for the arms and legs. `wrist95` and `ankle95`
use a single external reference, the `team` target, across all solvers and mappings. `ownW95` and
`ownA95` use the active solver's reference. `relativeW95` and `relativeA95` subtract each pelvis
position before comparing world vectors. This removes translation and keeps changes in heading.
Compare these numbers together with the pelvis position, body rotations and source limb directions.

| Mapping | Construction |
|---|---|
| `native` | Retain ROTO's uniform scale and surface binding. Compute joint references from the uniformly scaled human. |
| `team` | Use 0.77 for body and lower limbs. From the corrected G1 base, place each shoulder at 0.77 times the human pelvis-to-shoulder vector. Add the shoulder-to-elbow and shoulder-to-wrist vectors at 0.66. |
| `r3` | Divide the G1 bind hip-knee-ankle length by the median human two-segment length over both sides and all frames of this clip. Construct the shoulder from G1 pelvis, waist and thorax offsets. Follow human arm directions at 184.500 and 184.281 mm and bound shoulder-to-wrist distance to 125.399–363.754 mm. |

The world anchor is the first native mid-hip XY. For `team` and `r3`, infer one vertical correction
from the predicted G1 sole heights. Map the rotating G1 hip-pitch midpoint to the human hip midpoint to
locate the floating base. These compensation choices and the per-clip leg ratio are explicit modeling
assumptions. Changed targets move the corresponding skin patches. Scaling does not change replay time,
the surface normals or the independent human evidence. A reference can be incompatible with a
pose, especially near full extension. A small error to a new target alone cannot establish better
tracking of the old target.

## What each control tests

| Output name | Initialization and refinement |
|---|---|
| `plain` | ROTO warm start and a 30-iteration SQP allowance on this mapping and time grid. Use `native/plain` for the uniform-scale control on the new clock. |
| `firm` | Same warm start and solver with direct wrist and ankle precisions of 12,000 and 24,000 per square metre. |
| `hierarchy` | Reconstructed hierarchy control. Three elastic priorities, 32 initial seeds, four arm seeds every fourth sample, 50 ms orientation filtering and a banded whole-trajectory LM solve. |
| `<profile>-lm` | The same exported hierarchy initialization, velocity feasibility projection and up to 16 whole-motion SQP iterations with motion terms. |
| `team/selected` | The preferred team-scale export, including any accepted retry. Every compared initialization optimizes the same team-scale targets. |

The hierarchy is an experiment based on written descriptions. Its missing weights, compensation
constants, regularization and priority implementation were inferred. The original team's solver and
reference outputs were unavailable. The R3 mapping uses the described geometry. The full R3 cleaning
pipeline, elbow solver, dynamic program and production cutoffs are outside this comparison.

The soft endpoint loss multiplies the squared-distance gradient by
`0.08 + 0.92 r² / (r² + 0.010²)` for a displacement of norm `r` metres.
The incentive to reduce a small discrepancy falls smoothly. No wrist or ankle distance is a direct
admission threshold. Geometry, support, stance and event review are independent checks. The older
surface-cluster endpoint alarm is retained for diagnostics and excluded from this admission rule.

Whole-motion terms include source-conditioned support anchors, velocity tracking, pelvis and chest
orientation, wrist and ankle orientation, arm segment vectors, temporal regularization, source peaks,
joint travel and proximal arm twist. Segment-vector terms also depend on the effective link lengths.
Within each contiguous contact interval the solver smooths tangential displacement targets with
a reflected 18 ms Gaussian. The unweighted sum of these displacements is preserved per contact slot.
Fading confidence, robust loss and conflicting goals can still change the actual displacement.
The verifier uses the original motion. `glide-no-filter` reproduces the earlier `feet` profile.
To see a contact error before and after mapping, run `python -m roto.scale.slidecheck RUN DEST
--methods team/hierarchy team/selected r3/glide-lm`. It uses the original source windows throughout,
with separate references for source-to-robot, mapped-to-robot and source-to-mapped displacement.

In `phases.csv`, `target_*` always uses the common team scale and `mapped_*` uses the active mapping.
The three fixed samples (left, top and right) describe the curve at the original event.
Prominence is remeasured in the same search radius and source window as the verifier. Turns use
signed excursion. Ratios to a mapped prominence at or below 5 mm, 0.05 m/s or 5 degrees are blank.

Forearm order, projected intersection and separation are distinct measurements. Projected intersections
refer to the central 12%–95% of each elbow-wrist line in the chest plane. A projected intersection
does not imply physical contact. Only trusted order windows activate these residuals.
The exact parameters for each run are in `settings.json`.

## Compare a manifest

Use a JSON array. Every record supplies a unique `id`, `split`, `dataset`, relative `path` and the
file's SHA-256 digest in `sha256`. `group` and `action` label the tables. The accepted `scene` is
`flat`. Optional `start` and `count` refer to original samples. The sampler in
[archive/scripts/scale_sample.py](../scripts/scale_sample.py) excludes recordings used in previous manifests
by ID, archive member and file digest. It deliberately includes repeat actions by different LAFAN subjects.
A split by recording alone cannot establish generalization to unseen subjects or actions.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python
M=out/samples/manifest.json
R=out/comparison
"$PY" -m roto.scale "$M" --split test --out "$R" --scales native team r3 \
    --rig "$SOMA_RIG" --smplx "$SMPLX" --workers 4 --controls --dense
"$PY" -m roto.scale.package "$R" out/archives
PRIMARY=$("$PY" -c "from roto.scale.pipeline import PRIMARY; print(PRIMARY)")
"$PY" -m roto.scale.tables "$M" --split test --out "$R" --dest out/tables --label checked \
    --scales native team r3 --methods plain firm hierarchy "$PRIMARY" team/selected \
    --compare team/hierarchy "team/$PRIMARY" --iterations 10000
"$PY" -m roto.scale.matched out/tables/summary.json out/paired \
    --baseline team/hierarchy --methods team/selected "team/$PRIMARY" team/firm
```

The `.tables` command also takes `--ids` when the run covers part of a manifest. For a single-file
run use its generated `source.json`, split `dev`, ID `clip` and the scales and methods actually computed.
A table destination must be fresh. Interrupted runs can resume with the original revision, input
bytes, manifest, flags, models and output path. A receipt mismatch stops reuse. `timing.json` retains
the first successful invocation's wall time and whether input caches already existed. A resumed
invocation measures only the work done during that invocation.

### Match accuracy without changing the sample

The first comparison includes every paired recording. Report a separate descriptive subset for each
slack of 0, 2 and 5 mm. Both the wrist and ankle P95 of each candidate must fit within the corresponding
recording's `max(10 mm, reference P95) + slack`. This is a sensitivity analysis of the result.
It has no effect on optimization, retry selection or archive membership. Compare the subset size,
its intersection with each review flag, and the outcomes for the full set. The subset varies by method.
A failure to meet a descriptive band does not identify an unsafe motion.

- `summary.csv` pools the available samples of each measurement. Time derivatives marked `Clip`
  summarize per-recording measurements. `recordings.csv` retains all individual cases.
- `all.csv` gives each paired recording one vote. A difference is candidate minus reference.
  The paired bootstrap resamples recording IDs 10,000 times, seed 197703, and returns a percentile
  interval for the median difference. These are descriptive intervals on the selected recordings.
  Missing support or event evidence is excluded from that measurement with its own denominator.
- `sensitivity.csv` and `coverage.csv` expose the three bands and their membership. `passed` is
  the independent regular check, `clear` additionally requires no local short or long alerts, and
  `screened` additionally requires no strict sustained elbow or knee windows. The archive also
  checks the 16-substep replay whenever `--dense` was enabled.
- `symmetric.csv` separately limits the description to recordings where **both** methods meet
  10 mm for both wrist and ankle P95. Its membership can differ from the zero-slack subset.
- `timePerMin` is summed generation time per minute of motion. `measuredPerMin` adds measured
  candidate and final review and audit time where available. Both use worker time. Neither includes
  data preparation, shared setup, dense verification or scheduling. Use the cold run's
  `timing.json` for end-to-end wall time including all requested controls.

### Isolate the extra SQP budget

The following variants reuse exactly the same hierarchy export, velocity projection and iteration
allowance. `position` uses the original ROTO weights plus direct wrist and ankle residuals at the
profile's precision. The `-no-soft` variant changes only the gradient multiplier to 1, yielding
ordinary quadratic endpoint tracking. Equal iteration limits can yield different solve times.

```sh
PROFILE=$("$PY" -c "from roto.scale.pipeline import PROFILE; print(PROFILE)")
"$PY" -m roto.scale.improve "$M" --split test --out "$R" --scales team --workers 4 \
    --initial hierarchy --methods position "$PROFILE-no-soft" --tag lm --iterations 16
"$PY" -m roto.scale.review "$M" --split test --out "$R" --scales team --workers 4 \
    --methods position-lm "$PROFILE-no-soft-lm"
"$PY" -m roto.scale.audit "$M" --split test --out "$R" --scales team --workers 4 \
    --methods position-lm "$PROFILE-no-soft-lm" --label checked
"$PY" -m roto.scale.tables "$M" --split test --out "$R" --dest out/controls --label checked \
    --scales team --methods hierarchy position-lm "$PROFILE-no-soft-lm" "$PRIMARY" selected \
    --compare team/hierarchy team/position-lm "team/$PRIMARY"
```

## Inspect a difficult motion

```sh
D=out/comparison/test-bones-01
MUJOCO_GL=egl .venv/bin/python -m roto.scale.render \
    "$D/human.npz" "$D/team/hierarchy.npz" "$D/team/selected.npz" out/replay \
    --start 0 --labels HIERARCHY SELECTED --view front --metric left_swivel
```

FFmpeg with libx264 and a MuJoCo rendering backend are needed for the film. Start with `normal.mp4`,
then check `quarter.mp4` and `metric.npz` on the same camera. Human and robot traces share one clock.
Frame limits include both endpoints. Missing arm-plane measurements leave gaps in the plot.
Use `--follow` to track just the human pelvis in XY for long locomotion. The same world translation
applies to all cameras, and the viewing direction, magnification and ground grid stay fixed.
Available signals include `left_twist` and `right_twist` for signed chest-relative rotation,
`left_knee` and `right_knee` for human geometric bend and G1 signed hinge angle, and `overlap`
for the signed crossing margin.

With `--controls`, generate a counterbalanced A/B review sheet and batches using the following commands.

```sh
"$PY" -m roto.scale.masked "$R" out/anonymous --views front side
MUJOCO_GL=egl "$PY" -m roto.scale.render --batch out/anonymous/batch-01.json --follow --speed normal
```

For anonymous viewing use just the video files and blank `ratings.csv`. The JSON files reveal the
identities. Balance is per dataset. Both views share the assignment.

Review the following channels separately.

1. Recomputed FK of the reloaded G1 poses, including limit, tendon, speed, ground and self checks.
   The ordinary geometry replay samples 4 to 8 subdivisions per interval. The tolerances for ground
   and self penetration are 1 and 2 mm. A positive clearance below the solver's preferred safety
   distance has no penetration depth.
2. World-frame fast excursions at the output clock and across every 30 Hz subphase. Only subphase
   alarms without an overlapping same-chain predecessor add to the world count. Local evidence
   subtracts chest or pelvis motion and checks fast changes, detours and excess rotation. Long
   windows detect accumulated changes missed by a velocity threshold. The channels can overlap.
   They flag motions for inspection. A detector count does not equal the number of confirmed flips.
3. A persistent elbow on the wrong side can coincide with accurate wrist positions. Align the
   shoulder-to-wrist axes by the minimum rotation and compare the elbow-plane directions. Strict
   windows require both levers above 40 mm, both axes above 120 mm and an axis mismatch under
   30 degrees. A discrepancy above 90 degrees for 0.15 s warrants review. Report observability.
   G1 knee offsets can give a nonzero lever even at zero flexion. Check the actual knee angles,
   near-limit dwell and zero-flexion correction before interpreting a knee alert.
4. Track the signed local rotation about each upper arm as well as the extra absolute path. Several
   return trips can have high angular travel and little net discrepancy. Short and long windows,
   rotation paths and projected arm order are stored separately.
5. Check supported foot heights, changes in stance displacement, intentional sliding, source proximity,
   speed landmarks, spatial peaks, both flanks and timing. Keep failures and unavailable events visible.

The team retry compares a second team initialization and the arms of the R3 hierarchy seed, leaving
the team targets fixed. Triggering requires a regular issue, a short or long alert or a strict elbow
window. The selector checks supported events, compares matched limbs and times, vetoes displaced
suspicions and checks measurable regressions before accepting a lower aggregate cost. The selected
trajectory is a whole export. Inspect `team/selected.json` for the candidate scores and rejection
reasons. A retained original with unresolved issues goes to `pending`. The experimental local repair
and multi-path controls remain separate so they can be measured independently.

## Additional diagnostic replays

```sh
"$PY" -m roto.scale.doccheck "$R" out/frame-criteria --mirror \
    --methods team/hierarchy team/selected "native/$PRIMARY" "r3/$PRIMARY"
"$PY" -m roto.scale.linkcheck "$R" out/link-sensitivity \
    --methods team/hierarchy team/selected
"$PY" -m roto.scale.episodes "$R" out/events --label checked \
    --baseline team/hierarchy --methods team/selected
"$PY" -m roto.scale.strata out/tables/summary.json out/leg-sizes --run "$R" --methods team/selected
```

`doccheck` measures how the same exports fare under the six frame criteria in the R3 description.
It checks wrist and ankle maxima of 80 and 20 mm, self penetration of 5 mm, visual-floor penetration
of 1 mm, joint and tendon limits and a maximum 15-degree hinge step. The 2e-6 rad tolerance for a
float32 joint or tendon residual is also audited at zero tolerance. Two further warnings cover the
pelvis and per-endpoint deviations from the midpoint of neighboring samples. `--mirror` exchanges
left and right hinges, reflects poses and goals in the world XZ plane and repeats FK, mesh and
self-collision queries on the asymmetric G1 model. `reflection.json` reports both orientations.
These counters serve only as a sensitivity check. They cannot be used to compare retention against
a separately cleaned corpus.

`linkcheck` holds the points and source evidence fixed and substitutes the terminal yaw link for
the proximal shoulder or hip rotation in the local detector. Review both newly appearing and missing
alerts. This substitution does not enter the selection rule.

`episodes` pairs overlapping alerts from the same detector and limb within 75 ms of each peak.
It first maximizes the number of matches and then minimizes total peak offset. Newly appearing
and disappearing alerts appear in separate files. `strata` compares the same recordings by
dataset and absolute discrepancy between the team leg reference and G1 bind leg length.

For a controlled retry study, `roto.scale.continuation` can restart the same solver from the primary
export. Give it the primary name with `--initial`, its profile with `--cost`, the selection receipt
name with `--selection`, and a new `--tag`. It charges the time spent generating alternate candidates
as a per-recording allowance. The deadline is checked between iterations. Recheck the resulting poses
with `.review`, `.audit` and the same decision function. Report early stops, overruns and actual
generation times along with the allowance. Rejected attempts count toward the cost.
