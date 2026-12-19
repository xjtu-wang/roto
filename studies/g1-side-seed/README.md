# Single-arm restarts on G1

This is a post hoc initialization experiment for the 8 team-scale recordings
that triggered retries in the frozen study at `0c30c08`. Keep that run and
its selection history intact. From a clean checkout with the same assets
and environment, use a new directory outside the completed pipeline.

```sh
RUN=out/scale/evaluation
OUT=out/scale/sideTrial
python studies/g1-side-seed/experiment.py "$RUN" "$OUT" --workers 3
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
