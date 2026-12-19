# Source-dependent clearance between the hands

After reviewing the main trial we observed two clapping motions in which the hands
stayed about 10 mm apart. This separate experiment covers every recording in
the same set that has a source hand-proximity window, including other motions.
It reuses the original team-scale initial trajectories. At the two hand
colliders only, the positive clearance objective falls to 1 mm in a source
window with a 50 ms raised-cosine transition. The original query distance
and the penalty slope for penetration remain unchanged. The 16-step budget,
other costs and independent verification procedure are shared.

From a clean checkout with the completed frozen pipeline and all required assets,
write into a separate destination.

```sh
RUN=out/scale/evaluation
OUT=out/scale/palmTrial
python archive/studies/g1-hand-clearance/experiment.py "$RUN" "$OUT" --workers 4
for job in review audit
do
    python -m roto.scale.$job "$OUT/manifest.json" --out "$OUT" --split test \
        --methods team/glide-hands --workers 4
done
python -m roto.scale.review "$OUT/manifest.json" --out "$OUT" --split test \
    --methods team/glide-hands --workers 4 --label dense --substeps 16
```

Compare minimum per-window hand collider distances and the motion between
approaches, with the original full-body checks. A small simulated distance
alone cannot establish contact force, intent or hardware feasibility.
