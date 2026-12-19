# G1 R3 paired confirmation and choice of default

Lock the code, draw and settings before producing any G1 trajectory on this sample. The older 48
recordings, the previous 24-recording confirmation and historical branch examples are development data.
Keep their results separate. No selection of frames, changes to thresholds or replacement of test files
based on the generated motions.

## Sample and clock

- Seed 197705, 96 distinct recordings and 64,845 samples on the original 120 Hz timeline. Use
  44 BONES-SEED SOMA Uniform, 45 AMASS and 7 LAFAN. Include ordinary motion (28), branch
  challenges (22), contact (23) and fast motion (23) as defined in `draw.py`. The distribution
  deliberately stresses the pipeline. It cannot estimate prevalence in motion libraries.
- Exclude 185 previously processed recordings and 55 additional reserve members by name, member
  and content hash. Check 1.2 s pelvis-centred landmarks every 0.2 s after heading alignment including
  the mirrored comparison, against previous evaluated windows and earlier accepted recordings.
  Require RMS at least 12 mm. Six rejected candidates used the original next rank. Actors and actions
  can recur. The sample seal is `8b97bb78f91ec17ecd2228043bb58f7b58195735f5cd1d4c68edc49ed6d80439`.
- Use the full matching BONES clip, up to 8 s from the beginning of AMASS or original LAFAN frames
  240 through 479. Use the calibrated SOMA Uniform rig and the per-recording SMPL-X model. These
  motions assume level ground. Rendered material and human or robot data stay outside the code branch.

## Paired controls

T is the team document reconstruction with segmented scaling, base and ankle compensation, hierarchical
IK and whole-clip smoothing from `roto.scale.reference`. The actual team executable was unavailable.
H uses that same reconstruction on R3 targets. TB40 and TQ40 apply each refinement to T.
B40 and Q40 use H, with identical projected starts, 16 SQP iterations at most and a 40 ms
hand angular-velocity reference. For either scale the position gradient precision is 42000 at the
wrists and 80000 at the ankles, multiplied by `f+(1-f)*r²/(r²+0.01²)` for error r in metres.
B sets f to 0.08 and Q sets f to 1. Both use finite penalties. The 10 mm scale never discards a motion.
The other coefficients, mappings and units are fixed by the serialized protocol and code revision.

Hold each R3 objective fixed while changing the initial estimate to either sequential IK with a
preliminary firm solve, or H with the two arm chains replaced by T. Compare projected starts by digest.
Deduplicate identical starts. Keep the separate correction trial for low hand-speed prominence,
slipping support points or excess hand rotation, starting from the primary export with `Assist(gain=2.)`.
It changes the corresponding soft motion terms. It keeps R3 joint targets and all geometry constraints.
For a short or long arm suspicion, also test a shoulder trial starting from the primary solution.
For each affected side freeze the pitch–yaw axis dot product c at each primary interval midpoint.
Apply precision 0.35 × c⁴ to the rate along the weak direction (1, −sign(c))/√2. Verify real G1
axes on the result. Require the integral of √max(0, −2cΔpitchΔyaw) over intervals to decrease by
at least 0.25 rad in one original window per side and by 10% over that whole arm. No other flagged
window on that side may increase by more than 0.10 rad. This is a cancellation diagnostic.
It cannot prove an anatomical branch switch.
Compare fixed, alternate starts only (`_seed`), correction only (`_cue`), shoulder only (`_axis`),
the union of seeds and correction (`_noaxis`), the union of all three
(`_full`), and continuation only (`_more`). Continuation uses the measured additional generation time of the
full set of attempted trials as a ceiling. It may terminate early or finish its last iteration late. It cannot
enter the full selection. Report all trial costs, including rejected ones.

## Verification and rollback

Reopen the quantized exports, recompute FK and replay the interpolated states with the ordinary
4–8 subdivisions and a second 16-way check. Use the larger measured violation. The standard screen
includes source events, world and subphase checks, local, long and strict persistent bend evidence.
The release check (`released`) adds three independent review leads above 1.5 rad. They are the largest
extra smoothed hand arc over 2 s (full duration for shorter clips), maximum joint return in any 0.25–2 s
span after source travel allowance, and signed upper-arm twist discrepancy within 2 s. Apply both
screens unchanged to every method. Keep contact, speed and phase evidence anchored to the same original
human recording. Report the mapping contribution separately. Legacy surface/other-target endpoint
notifications are excluded from the quality decision. Unobservable arms or knees remain unclassified.

On any release lead run the candidate trials. Compare whole exports using `r3_select.py` and
`roto.scale.decision`. Reject new or migrated events, lost observability without evidence of progress,
physical violations and excessive regressions. Require a score decrease beyond 1e-5. Prefer a cleared
solution, then the lowest loss, then the earlier proposal. Retain the primary if none qualify. Never
splice individually selected frames. Send every residual lead to the pending group with its reasons.

## Primary comparisons and estimands

Use T versus B40_full and T versus Q40_full over *all* 96 clips, each relative to its **own** wrist
and ankle targets. H versus T separates changing the scale under the same solver. H versus each fixed
R3 result separates the refinement. Compare fixed R3 against the same-profile team variant, and full
versus fixed, seeds, cue and continuation. Report indicator changes with both transitions. Report
candidate minus baseline paired medians and paired 95% percentile intervals from 10,000 draws of
whole recordings (seed 197705). For rates use the arithmetic mean of the paired indicator difference.
Retain the common valid denominator for each measure. Report pooled sample tails separately.

- Wrist and ankle P95 pool left and right within each endpoint family for each motion. Report P50,
  P95, P99, maximum, pelvis-relative errors and inter-target offsets. Keep absolute world deviations
  from team targets as a diagnostic. Include the overlap of both methods having both P95s ≤10 mm,
  both absolute P95 differences ≤2 mm, the T-only passing cohort, datasets and four draw strata.
  These are descriptive slices. They do not replace the full sample.
- Check planted and sliding supports, float, collision, limit reserve, coupled joints, rate, joint jerk,
  configuration and temporal branch evidence, upper-arm twist, hand rotation in the chest frame, 100 ms
  rotation increments, rapid turns, amplitude, timing, rejected candidates, and runtime. For opposite
  elbows report common observability as well as separately valid frames, continuous lateral discrepancy
  and prolonged windows. A frame count is not an event count. Missing support or peak evidence never
  counts as zero error. Uncertainty intervals are descriptive and do not correct for multiple comparisons.

## Selection rule

Use `protocol.choose` exactly once on the two full R3 results, without filtering the sample.
These are engineering priorities for this run. The margins below are not significance tests.

1. Prefer fewer recordings outside the physical tolerances (ground 1 mm, self 2 mm, joints and ankle
   coupling 2e-6 rad, velocity tolerance 8e-5). Missing geometry also counts against a method.
2. Prefer more released clips when their counts differ by at least three. Smaller differences are
   within two cases on this sample and proceed to the quality comparison.
3. Prefer lower mean excess of the larger per-clip wrist/ankle P95 over 10 mm (zero below) when
   the two means differ by more than 2 mm. This is a cohort statistic.
4. Otherwise prioritize breadth of improvement across seven families in `protocol.FAMILIES`.
   Each statistic votes by the sign of its paired median difference. Each family votes by majority
   of the available statistics. Ties within 1e-8 and empty statistics abstain. Negative extra return
   is clipped to zero. Fewer errors are preferred. A tied family vote defaults to B40.
   This decides the new default. Separately state where it underperforms T or the other profile.
