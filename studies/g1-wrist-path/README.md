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
"$PY" studies/g1-wrist-path/experiment.py "$SRC" "$NEW" --workers 6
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
`python -m pytest studies/g1-wrist-path` runs the tests. Judge maximum excursions, high-speed
motion fidelity, position, stance, geometry and continuity together. The angular term cannot
disambiguate redundant solutions that preserve the entire wrist frame.
