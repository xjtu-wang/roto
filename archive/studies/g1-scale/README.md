# G1 experiment on three motion sources

This is the protocol for a single evaluation of the G1 pipeline. For a new motion or an unrelated
manifest use the [general workflow](../../docs/g1_scale.md). This directory contains the experiment
driver and the secondary cohort labels. The source motions, licensed body assets, local paths and
robot exports remain outside the repository.

## Comparison and fixed choices

The primary question is whether the team mapping can preserve motion better while tracking wrists
and ankles near the accuracy of a reconstruction of the documented hierarchy. We have no executable
or reference trajectories from the team. We estimate missing parameters. An effect measured here
applies to this reconstruction. The R3 comparison implements the spatial mapping. It does not
estimate retention in a different data-cleaning pipeline.

* The primary pair is `team/hierarchy` and `team/selected`. Both use the same mapped world targets,
  body frames, input time and 120 Hz output grid. The comparison includes all 48 recordings.
  Report any failed run, unresolved motion, rejected retry and early stop. Keep the original export
  if retry costs do not improve under the frozen protections.
* Compare `native`, `team` and `r3` using `plain`, `firm`, `hierarchy` and `glide-lm` separately.
  Only `team` runs the retry policy. Split changes in target placement from changes in solver quality
  by reporting errors to each method's own goal and to the common team reference. Also report
  pelvis-relative position and source limb directions. Original ROTO on a resampled clock is a
  reference in this experiment. Earlier 30 Hz runs used a different clock and surface measurements.
* After the hierarchy, `glide-lm` allows 16 SQP iterations. Positions have smooth precision increasing
  with residual size, with a 10 mm characteristic length and multiplier floor of 0.08. The nominal
  wrist and ankle precisions are 42,000 and 80,000 per square metre. The upper arm and forearm
  vector terms retain source directions at nominal G1 lengths. Leg terms keep mapped vectors.
  Velocities use smoothed reference displacements with reflected boundaries. Other terms cover
  body and end orientation, clearance, stance, limb travel, axial rotation rate and integral, quiet
  motion, spatial landmarks, near contacts and forearm projection. Exact coefficients are recorded
  in `freeze.json`. No hard end-distance threshold is used for archive admission.
* The development choice used 24 development and 24 difficult recordings. Before filtering the within-contact
  displacements, halving the two position precisions worsened paired endpoint accuracy. Doubling them raised pelvis
  P95 on all 48 recordings and added two short-window flags. Ordinary review and additional screening
  counts were tied across the three settings. We chose the middle setting. In a separate paired
  test on these 48 recordings, 18 ms reflected smoothing of the tangential displacement within each
  active contact reduced joint jerk RMS in 42 recordings and left six unchanged. Mean extra stance
  displacement increased by about 0.4 mm in each group. The review counts were unchanged. Retain
  the original support verification and the unfiltered control. The 31 longer stress
  recordings and the old 12 held-out motions also count as previously seen.
* Select 18 BONES-SEED Uniform, 18 AMASS and 12 LAFAN recordings with seed 197703.
  LAFAN uses 240 original samples starting at index 240. Other recordings use their full range.
  Keep all windows of a recording together. Reject any repeated archive member, byte digest or ID.
  Compare source-only 1.2 s windows at 0.2 s stride with nine instants and 14 landmarks, aligned
  to initial pelvis and heading, including reflection. Two initial samples fell below 12 mm RMS
  relative to the history. Retain them separately for diagnostics and take the next isolated sample
  from each original action pool. No test solution enters sampling. The final manifest digest is
  `4a4bf76153f8bedd44e2c81e0c834ed4fe54e672504a605a3dafbca507975f14`.
  The recording split includes repeated actions and may include repeated performers.
* `cohorts.json` assigns 21 ordinary and 27 challenge recordings using source action names.
  The first set covers ordinary locomotion, standing gestures and light activity. The second
  emphasizes substantial turns, jumps, kicks, changes of support and self-proximity. These are
  descriptive strata, independent of manifest group and method performance. The experiment assumes
  level ground. Props, ball contact, balance, forces, an RL controller and hardware are unevaluated.

## Readouts

1. Report wrists and ankles separately in millimetres at G1 wrist-yaw and ankle-roll origins.
   Report pooled P50, P95, P99 and maximum alongside equal-recording P95 changes. For each recording
   compare each endpoint class to `max(10 mm, corresponding hierarchy P95) + slack`. At 0, 2 and 5 mm
   slack report both-class coverage and its intersection with each screen. These are descriptive
   subsets, never a method selection rule. Also report the common subset on which **both** methods
   achieve P95 at or below 10 mm for both wrists and ankles. Include all four individual P95
   values. The conditional sample changes across methods.
2. Compare regular validation, short and long branch windows, strict sustained elbow and knee events
   and dense replay. Report excessive upper-arm rotation path and maximum signed discrepancy over all
   intervals up to 2 s. Distinguish world and moving-body alarms and count their overlap by chain.
   At the same detector, require overlapping windows on the same chain with peaks within 75 ms for
   pairing. A disappearing flag can be a boundary shift. Keep clips with flags pending and inspect
   source motion, alternative poses and playback. Do not infer a confirmed flip from one threshold.
3. Measure supported foot height, extra stance and intentional sliding displacement, near-contact
   loss, forearm order, projected intersections, sampled and interpolated penetrations, limits and
   margin dwell, pose, jerk, quiet motion, amplitude and timing. Check common valid fractions when
   comparing elbow and knee planes. Record lost speed and amplitude events. Use only measurements
   with actual evidence. Report denominators and cases with the largest regressions.
4. Keep full-set and stratified effects. A bootstrap resamples recording IDs 10,000 times, seed
   197703, to describe uncertainty in median paired changes. It makes no correction for correlated
   actions or multiple endpoints. Use source dataset and absolute mapped leg length mismatch
   below 20, from 20 to below 40, or at least 40 mm as descriptive groups.
5. Expose generation, verification and wall time separately. Iteration caps and actual times can differ.
   Track attempts as well as accepted retries. A continued original trajectory receives a generation
   time allowance equal to the time spent on alternatives, excluding scoring and audit. Compare
   that outcome after applying the same whole-export protections.
6. A/B presentations use a deterministic order balanced within dataset. Show each comparison at
   normal speed first. Preserve original source frame labels on the 120 Hz grid and use a
   quarter-speed replay for follow-up. Only recordings with actual review evidence should be
   described as visually checked. This protocol does not assume a human preference study.

## Reproduction

Run from the repository root. Use the same release of each source archive and a matching SOMA rig.
Point `RIG`, `BODY` and `DATASETS` at those inputs. The fixed evaluation driver validates these
manifests. It intentionally rejects a different cohort, altered settings or a different frozen revision.
The sampler and manifest commands require fresh destinations.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
S=out/scale
PY=.venv/bin/python
H=out/data/v1/manifest.json
L=out/data/stress/manifest.json
"$PY" archive/scripts/scale_sample.py "$DATASETS" --out "$S/test" --history "$H" "$L"
"$PY" archive/scripts/scale_freeze.py "$S/test/manifest.json" --history "$H" "$L" \
    --rig "$RIG" --smplx "$BODY" --out "$S/preflight.json"
"$PY" archive/scripts/scale_replacements.py "$S/test/manifest.json" "$S/preflight.json" "$DATASETS" \
    --history "$H" "$L" --rig "$RIG" --smplx "$BODY" --out "$S/held"
D=archive/studies/g1-scale/run.py
"$PY" "$D" freeze solve --root "$S" --history "$H" "$L" --rig "$RIG" --smplx "$BODY" --workers 8
"$PY" "$D" package visual summary diagnostics --root "$S"
"$PY" "$D" ablate continuation routes --root "$S" --workers 8
for batch in "$S"/visual/batch-*.json
do
    MUJOCO_GL=egl "$PY" -m roto.scale.render --batch "$batch" --follow --speed normal
done
```

The three controls and final profile share a motion clock. `ablate` uses the same hierarchy start
and velocity projection, once per variant. It includes direct tracking only, half and double
position precision at fixed velocity precision, and 25 leave-one-group-out variants. For a two-by-two
contact comparison, `glide` and `glide-no-filter` use the nominal displacement weight with smoothing
on and off. `glide-light` and `light` use 15% of that weight with smoothing on and off. In particular,
`no-soft` restores a quadratic position cost. `no-smoothing` and `no-skin` restore the original
regularization and surface weights. `no-body` drops both position and orientation of the trunk.
The pose bank in `routes` samples every fifth frame plus the last. It compares a complete path with
second-order selection from the same eight candidates and a four-candidate subset. Only the chosen
path enters the final 16-step refinement. Bank scoring and hard transition limits stay fixed.

Only the `solve` invocation is timed as the full multi-scale run. Reports require fresh destinations.
A restarted solve with identical inputs checks completed products and reports a resumed invocation.
The `invocations` directory has one JSON file per subcommand, with its start, arguments, wall time
and exit code. After an interruption, check the last incomplete command and its products. For example,
if report writing has completed step 4 and step 5 has no output yet, restart at step 5 with
`python archive/studies/g1-scale/run.py ablate --root out/scale --from-step 5`.
An existing report is never overwritten. Use a new destination for a separate report.
Use the version recorded in each earlier study to reopen its caches. Keep JSON replay keys and
`answers.json` away from anonymous viewers.
