# Paired position and hand-motion confirmation

Lock this plan and the recording manifest before producing any robot solutions on this set.
The 48-recording three-scale study informed this follow-up. Do not combine denominators.

## Sample

Use the fixed pools and seed 197704 in `confirmation.py`. Assign the first qualifying member in
each pool after sorting by the seeded digest. Include eight BONES-SEED Uniform, eight AMASS
(four SSM, four Transitions) and eight LAFAN. Include whole BONES clips, the first eight seconds
or less of AMASS, and LAFAN original frames 240 to 479. Assume level ground. Keep all days, actors
and action names if eligible, even when an earlier recording contained the same action or actor.
Use the first 3,000 BVH members in the same SOMA archive with the existing metadata filter.
This is a balanced stress sample and cannot estimate prevalence.

Exclude previous training, development, challenge, benchmark and reserve members from the
project's four original sample manifests. Require disjoint ID, archive path and file digest.
For each candidate compare pelvis-centred, initial-heading-normalized human landmark windows to
the entire history and all earlier accepted candidates. Reject distances below 12 mm RMS over
14 landmarks and nine instants, 1.2 s duration, 0.2 s stride, allowing reflection. Retain an
attempt manifest. Stop on a source error or a depleted pool. No replacements after sealing.

## Primary comparison

Use the original calibrated team world targets and a common 120 Hz clock. Reference is the
document-based reconstruction `team/hierarchy`. The new candidate is `team/quadratic-track40`.
Keep constant quadratic soft position precision at 42,000/80,000 for the wrists/ankles with
0.35 s²/rad² tracking of hand angular velocity relative to the chest. Apply a 40 ms reflected
Gaussian to the reference increments. Use the same projected initial poses and 16 iterations
as all other refinement cells. No best-of selection within the grid. Never count fallback as
a new success. Report failed and pending clips out of all inputs.

First report all 24 paired recordings individually and as equally weighted pairs. Compare
screened counts, gains, losses and the individual checks including dense interpolation at
16 substeps. Measure pooled and per-recording P95 of bilateral wrist and bilateral ankle
error. Summarize contact height, extra slide, limb direction, pelvis position, jerk and
sustained elbow, short and long events. Also report per-recording mean hand angular velocity
vector error after matched 40 ms matrix smoothing and projection to SO(3). Independently
measure 100 ms net hand rotations without filtering by composing 12 adjacent relative-frame
increments and taking the SO(3) angular distance to the source. Pool hands and starting
samples within a clip, then weight recordings equally.

Use the subset already screened under hierarchy as a check for harm. Describe paired coverage
and improvement when both methods have both endpoint P95s at most 10 mm, and when the absolute
change of each P95 is at most 2 mm. The latter two groups condition on observed outcomes.
They are descriptive. Use the frozen screening rules for every method, with no positional cut.
Report medians of paired differences and percentile intervals with 10,000 paired resamples
and seed 197703. Correlated observations and small strata preclude broad inference.

## Diagnostics

Cross original and full quadratic position precision with no extra rate term, 18 ms tracking
and 40 ms tracking. Estimate effects from paired quantities on common recordings. Additionally
score the already frozen selection procedure `team/selected` separately, including its retries.
Measure fast gesture error at source speed at least 4 rad/s where the seven-step window centred
on that interval has net rotation at least 80% of total rotation. Preserve missing evidence.
Compare the source and output peak speed and timing on the largest integrated coherent run of
at least 12 consecutive intervals per recording. Report variability and unresolved regressions.
No retuning or swapping methods on the basis of these results.
