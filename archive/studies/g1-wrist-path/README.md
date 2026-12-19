# Hand trajectories in a moving chest frame

This is a supplementary experiment motivated by repeated wrist rotations visible in the completed
[scale study](../g1-scale/README.md). These recordings have already been inspected. Use the paired
results for diagnosis only. The earlier study and its release criteria remain unchanged.

The reference uses the calibrated wrist-yaw orientation in the torso frame. Each sample gives
`R = R_chest.T @ R_hand`. The rotation vector of `R[i+1] @ R[i].T` divided by the sample period
estimates the spatial angular velocity in chest coordinates. At 120 Hz the experiment uses the
principal logarithm, requiring inter-sample rotation below π. Reference increments alone are
filtered with an 18 ms Gaussian and reflective edges. A new term sums half the squared difference
of angular velocities times the precision. The logarithm's inverse left Jacobian acts on both frames
in the existing block-sparse SQP. No post-filter is applied to exported motions.

| Variant | Change to glide-lm |
|---|---|
| `rerun` | Zero rate weight. Check the archived refined trajectory to 1e-10. |
| `pose` | Wrist axis precision 22 to 44. |
| `damp` | Weight 0.35 s²/rad² on wrist angular velocity about a zero reference. |
| `track` | Same weight using the measured reference. Equivalent timescale √(0.35/22) ≈ 126 ms. |

A second, separate development comparison uses `--variants track40`. It changes only the Gaussian
width on the reference increments, from 18 to 40 ms at the same rate precision. Run in a new
directory. The evaluator still scores the original samples and can separately compare both motions
after equal smoothing of their rotation matrices. The original 18 ms experiment is archived at
`af0d3db`. Do not mix its cached outputs with a later checkout.

Every solve uses the original hierarchy result, velocity projection and 16-iteration allowance. The
script verifies the input files, controls, mapping and initialization, then writes a separate output
tree. Runtime can differ. No retry or final candidate selection enters the comparison.

## Run

Use the scale study environment. Set the input to a run containing hierarchy and glide-lm for all
requested recordings. Keep the new destination separate. Example for one 120 Hz split.

```sh
PY=.venv/bin/python
SRC=out/scale/evaluation
NEW=out/wrist
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" archive/studies/g1-wrist-path/experiment.py "$SRC" "$NEW" --workers 6
methods="team/glide-lm team/wrist-pose team/wrist-damp team/wrist-track"
for name in review audit
do
    "$PY" -m "roto.scale.$name" "$NEW/manifest.json" --out "$NEW" --split test --workers 6 --methods $methods
done
"$PY" -m roto.scale.tables "$NEW/manifest.json" --out "$NEW" --split test --methods $methods \
    --compare team/glide-lm --dest out/wrist-tables
```

Use `--ids` to constrain the subset or `--scales r3` to test an R3 control with matching inputs and
method prefixes. The separate `rerun` check runs with `--variants rerun`. A single call to
`python -m pytest archive/studies/g1-wrist-path` runs the tests. Judge maximum excursions, high-speed
motion fidelity, position, stance, geometry and continuity together. The angular term cannot
disambiguate redundant solutions that preserve the entire wrist frame.

## Crossing temporal tracking and position precision

The supplementary controls use the original grid of trials after the observations above. They are
exploratory. No primary screening, trigger or retry decision changes. The two position profiles are
the original saturating gradient multiplier near zero and the full quadratic precision at every
distance. Both are finite soft position penalties. In each profile compare no new velocity term to
the matched rate term at 18 and 40 ms. All six cells use the same projected hierarchy, calibrated
targets, contact references, relative limb penalties and 16-iteration limit.

Run the second row in a separate tree using the archived `glide-no-soft-lm` from the position study.

```sh
"$PY" archive/studies/g1-wrist-path/experiment.py "$SRC" out/quadratic \
  --control glide-no-soft --variants track track40 --workers 6
methods="team/glide-no-soft-lm team/quadratic-track team/quadratic-track40"
```

Repeat the evaluation commands above with `NEW=out/quadratic`, these methods,
`--compare team/glide-no-soft-lm`, and a separate table directory. A zero-rate
`--variants rerun` checks the body motion against the parent in either profile.
Report all recordings, the subgroup screened by the original hierarchy and the subgroup whose
two endpoint P95 differences from the hierarchy are at most 2 mm. The latter is outcome dependent.
Compare within each recording before pooling. Include hand angular velocity error, joint jerk,
pelvis, stance, extrema, short/long branch flags and sustained elbow orientation.

## Apply a single profile

`gesture.py` takes the same file or manifest as `python -m roto.scale`. It generates a
document-inspired hierarchy seed, projects its velocity, solves the chosen cost directly,
then verifies the export with the regular checks and with 16 substeps per interval.
No alternate seed, control run, or best-of decision is needed. This path leaves the standard
`roto.scale` defaults and existing reports intact. Run in a clean checkout with the same
G1 assets and environment as in the scale study.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=.venv/bin/python
GESTURE=archive/studies/g1-wrist-path/gesture.py
"$PY" "$GESTURE" --profile q40 input.bvh --dataset lafan --out out/gesture
"$PY" "$GESTURE" --profile b18 motions.json --split test --out out/gestures \
  --rig path/to/soma_rig.npz --smplx path/to/smplx --workers 4 --scales team r3 --controls
```

Choose one of the six profiles per run directory. The choices are `b` and `q` for the
original reduced gradients near each position goal or full quadratic precision, respectively.
Both remain soft costs. Add `18` or `40` to either code to track chest-relative hand
velocity with a Gaussian width in milliseconds. For example, `q40` uses quadratic
position costs plus 40 ms reference filtering. `--controls` adds a separate evaluation
of the hierarchy already produced for each scale. All profiles use 120 Hz and a
16-iteration cap. Use `--start` and `--count` in original frames for a single LAFAN
or AMASS clip. Supply a matching `--rig` for BONES-SEED and `--smplx` for AMASS.

Use `screened.json` and `pending.json` for the file paths, hashes, geometry, errors and
reasons for review. Only the compact `robot/` exports exclude human data and input paths.
The internal run tree also contains human motion, mapped goals, solver stages and reports.
A completed run may contain pending motions. None of the checks measure dynamic balance,
forces or physical deployment readiness.

The [follow-up protocol](PROTOCOL.md) preselects the comparison of `q40` to the documented
hierarchy on 24 additional recordings, using the separate grid experiment above.
