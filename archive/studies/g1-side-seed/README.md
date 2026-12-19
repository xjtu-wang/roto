# Single-arm restarts on G1

This is a post hoc initialization experiment for the 8 team-scale recordings
that triggered retries in the frozen study at `0c30c08`. Keep that run and
its selection history intact. From a clean checkout with the same assets
and environment, use a new directory outside the completed pipeline.

```sh
RUN=out/scale/evaluation
OUT=out/scale/sideTrial
python archive/studies/g1-side-seed/experiment.py "$RUN" "$OUT" --workers 3
for job in review audit
do
    python -m roto.scale.$job "$OUT/manifest.json" --out "$OUT" --split test \
        --methods team/glide-r3-left team/glide-r3-right --workers 3
done
python -m roto.scale.review "$OUT/manifest.json" --out "$OUT" --split test \
    --methods team/glide-r3-left team/glide-r3-right --workers 3 --substeps 16 --label dense
```

The primary initialization comes from the team hierarchy. Replace just
the chosen side's seven arm hinges with their R3 hierarchy values.
The initial projection, team world targets, full-body solver and 16-step
limit are shared. The other arm is free to move during refinement.
Each receipt attributes the cost of both hierarchy solves to its seed.
When both arms are evaluated separately, count shared solves once.
Candidate selection is a separate analysis. No run replaces a pipeline
selection or changes the original screening rules.

## Holding the rest of the body fixed

A second diagnostic uses the archived primary refinement at full precision.
For each arm, `free` and `hold` start with the same seven hinges from the
projected R3 start of the original two-arm retry. The other coordinates come
from the primary refinement. The `repeat` control starts at the unchanged
primary. The restricted QP in `hold` and `repeat` has seven tangent variables
per frame. It retains the full temporal terms, evaluates the original merit,
and rejects trial poses outside the ground tolerance in place of a root lift.
The common 16-step ceiling is per solve. No trajectory is spliced for release.

```sh
OUT=out/scale/fixedBody
python archive/studies/g1-side-seed/restricted.py "$RUN" "$OUT" --workers 10
methods="team/glide-free-left team/glide-hold-left team/glide-repeat-left team/glide-free-right team/glide-hold-right team/glide-repeat-right"
for job in review audit
do
    python -m roto.scale.$job "$OUT/manifest.json" --out "$OUT" --split test \
        --methods $methods --workers 10
done
python -m roto.scale.review "$OUT/manifest.json" --out "$OUT" --split test \
    --methods $methods --workers 10 --label dense --substeps 16
```

Use the original per-clip vetoes and independent dense replay to evaluate
the candidates. These tests follow inspection of the held-out clips and
do not change the frozen method or the original headline result.
