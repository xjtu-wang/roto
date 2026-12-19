# R3 for the Unitree G1

`g1-r3-v1` exports 120 Hz kinematic trajectories from an entire recording or a specified clip.
The recommended profile is **B40**. Q40 gives the same position gradient precision near and far from
the target. The alternative is exposed for workloads that value those last few millimetres.
Both profiles keep branch detection, re-solving, independent verification and clip-level rollback on.

## Run

Start at the root of this Git checkout. The drivers live in `archive/studies/g1-r3` and reuse the compiled
ROTO backend, `src/roto/scale` and the angular velocity term in `src/roto/g1/wrist.py`.
Set up the environment once using `uv sync --locked --group quality`. The run manifest binds the
commit, solver sources, Python package sources, compiled backend and input models. Use a clean
checkout and a fresh run directory. Data, human models and generated outputs stay outside Git.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
R=archive/studies/g1-r3/retarget.py
.venv/bin/python "$R" walk.bvh --dataset lafan --out out/r3-walk
.venv/bin/python "$R" motion.npz --dataset amass --smplx /path/to/smplx --out out/r3-amass
.venv/bin/python "$R" uniform.bvh --dataset boneseed --rig /path/to/uniform/soma_rig.npz --out out/r3-bones
```

For AMASS use SMPL-X motion NPZs and matching body models. For the SOMA Uniform edition of
BONES-SEED supply the calibrated Uniform rig. The mean test model is unsuitable. For LAFAN or
AMASS `--start` and `--count` select original frames. Use level-ground recordings. The quality
checks include support and floor evidence. Absent evidence must remain visible to the reviewer.

For a JSON manifest use `--split test` with entries in this form. File paths are relative to
the manifest. Replace the digest with the exact SHA-256 of the input file.

```json
[
  {"id":"walk-01","action":"walk","group":"ordinary","dataset":"lafan",
   "path":"walk.bvh","split":"test","start":0,"count":240,"scene":"flat","sha256":"REPLACE"}
]
```

```sh
.venv/bin/python "$R" manifest.json --split test --out out/paired --profile both --controls --workers 4
```

Add `--ids walk-01` to restrict the split. Repeat the identical command after an interruption.
Settings mismatches, missing evidence and modified exports stop reuse. `--controls` adds T and H.
`--profile q40` runs only Q40. `--continuation` adds a time-capped refinement control that can never
be selected. `--benchmark` includes controls, matched fixed team-scale refinements and continuation.
It is unnecessary for normal use. The older `roto.quality`, `roto.scale.pipeline` and `gesture.py`
entry points run their original protocols.

## Read the result

- `robot/index.csv` and `robot/index.json` give the selected method, retry status, group, remaining
  reasons and exported digest. The profile directory is uppercase, for example
  `robot/B40/screened/clip.npz` or `robot/B40/pending/clip.npz`. A successful invocation may contain
  pending clips. Reserve the latter for review. Screening is kinematic only. Playback has no torque,
  balance, dynamic feasibility or hardware safety guarantee.
- Robot products keep `qpos` (metres, wxyz quaternion, radians), `qvel`, `time`, `source_frame`, `fps`,
  `stem`, `joint_names` and a small JSON `info`. Read with `numpy.load(path, allow_pickle=False)`.
  Verify time and joint order before conversion. Intermediate human and target data stay in the run.
- `results/ID/B40-decision.json` records the trigger, evaluated starts, term-by-term scores,
  vetoes and final choice. `results/ID/B40_full.json` is the selected row. The fields `wrist95`,
  `ankle95` and `base95` use **that scale's own** world joint targets. Both left and right are
  pooled within each family for the clip. `released` is the final criterion. `screened` in the
  detailed rows is the earlier screen before the three extra angular checks. The output directory
  called `screened` uses `released`. `complete/` protects the raw evidence including rejected solves.
- `settings.json` specifies all coefficients and tolerances. `timing.json` covers this invocation.
  Generation costs include retries even when they are rejected. Shared controls and initialization
  appear in multiple standalone accounting rows. Adding those rows overestimates elapsed time.

## Algorithm

1. `targets.construct` uses the G1-to-human leg-length ratio for the recording, aligns the floor,
   and places the shoulder using pelvis and chest rotations and the robot's link offsets.
   It lays out nominal 184.500 and 184.281 mm arm vectors along the human directions. Clamping
   shoulder-to-wrist reach to 125.399–363.754 mm moves the wrist only. The resulting elbow-to-wrist
   distance can change. No exact reachability is assumed.
2. Start with the projected R3 hierarchy solution. Run up to 16 SQP iterations with the cost in
   `roto.scale.motion.COSTS` (`glide` or `glide-no-soft`) plus a hand-in-chest angular rate term
   of precision 0.35 and reference filter sigma 40 ms. For distance `r` in metres multiply the
   position gradient by `f + (1-f) r²/(r²+0.01²)`, with `f=0.08` for B40 and `1` for Q40.
   Base precisions are 42,000 for wrists and 80,000 for ankles. The 10 mm reference is soft.
3. Reopen the quantized output for regular and 16-subdivision checks. Any remaining issue or
   angular lead triggers alternate starts. The diagnostics cover world and subphase motion,
   local and long excursions, persistent opposite bend directions, and three extra tests above
   1.5 rad for joint returns, hand travel and signed upper-arm twist. Ambiguous nearly straight
   limbs can be unobservable. An alert is a review lead.
4. Re-solve with R3 sequential/firm and team-arm starts after deduplication. For appropriate
   events separately try a targeted soft correction (`Assist` with gain 2) or the shoulder
   cancellation term (precision 0.35). Keep identical R3 targets, source clock and physical checks.
   Require improvement, guard both sides, neighboring windows, losses of visibility and new physical
   violations. Keep one whole trajectory. Leave the primary in place when all retries are vetoed.
   Every residual issue goes to `pending`.

## Reproduce the paired study

See [the frozen procedure](PROTOCOL.md). The paired study used solver commit `5184db9`. T
is a reconstruction of a team document with assumed weights and offsets. It differs from ROTO V0.
H uses the same reconstructed hierarchy on the R3 scale. The original team program was unavailable.

On a sealed sample, run `retarget.py` with `--profile both --benchmark --prepare-only`, record the
settings digest, call `protocol.py DRAW RUN`, then replace `--prepare-only` by `--expected DIGEST`
and finish with `protocol.py DRAW RUN --rank` at that same commit. The seal checks exactly the
predeclared cohort. Use `retarget.py` directly for other data. The following readers also work on
the original sealed experiment. Provide new destinations for regenerated tables.

```sh
.venv/bin/python archive/studies/g1-r3/r3_analysis.py RUN REPORT/evidence --workers 4
.venv/bin/python archive/studies/g1-r3/r3_certify.py RUN REPORT/packs --workers 4
.venv/bin/python archive/studies/g1-r3/r3_viewdata.py RUN REPORT/traces --workers 4
cp RUN/{choice,preregistered}.json REPORT/evidence/
cp archive/studies/g1-r3/PROTOCOL.md REPORT/evidence/
.venv/bin/python archive/studies/g1-r3/reader/build.py REPORT
```

Run `.venv/bin/python archive/studies/g1-r3/reader/verify.py REPORT` to check the copied archives,
arrays, recording identities, clocks and release groups against the certification records.
Open `REPORT/index.html` in a browser from disk. The reader consumes already verified
tables, replay traces and robot-only packages. Pre-rendered fixed comparisons are optional.
The research report and local operating notes are separate deliverables.
