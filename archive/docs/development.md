# Development

## Layout

The command and optional quality workflow sit above the readers, retargeter and core. Imports point down only.
`tests/test_api.py` checks that `import roto`,
the core and `roto.retarget` load no module above them.

```
roto.cli         the roto command; imports any layer, and only the tests import it
roto.quality     optional G1 study and replay tools, loaded explicitly
roto.datasets    the motion readers; import the core and roto.retarget
roto.retarget    the retarget formulation; imports the core only
roto (core)      kin, collision, ground, hull, ocp and the C++ module _core; numpy, scipy and mujoco only
```

The files of the checkout; [Tools](#tools) describes `tools/`, and [Speed](#speed) `archive/scripts/bench.py`:

```
src/roto/
  __init__.py     the public names, which load roto.retarget on first use: `import roto` imports no submodule
  kin.py          kinematics: Jacobians, tangent-space integration, the model cache
  collision.py    the self-collision pairs (tree_pairs), pair distances and gradients, rest clearances
  ground.py       the static ground of a clip: boxes, and the distance and ground normal of points
  hull.py         the convex hull distance of the collider and hand-hull tools
  ocp.py          the HPIPM step QPs: the trajectory QP of the SQP and the one-frame QP of the warm start
  cli.py          the G1 command
  g1/             the current G1 release
  archive/cli.py  the archived single-clip and batch drivers
  quality/        G1 source adapters, whole-pose search, independent replay, local repair and reporting
  retarget/       problem.py (Source, Problem, Robot), clip.py (Clip, build_problem, solve_clip), config.py
                  (SqpConfig), solver.py (the SQP), warm.py (the warm start), contacts.py (the ground contact
                  rule), qa.py (the QA record)
  datasets/       soma.py (with the source floor of BONES-SEED), parc.py: one reader per source, each with load_clip;
                  timing.py, the time rule of every source
cpp/              the C++ of roto._core, the HPIPM patch and the license texts of the linked code
tools/            the scripts that build the asset files and the fixture clip of the tests
archive/scripts/bench.py  the speed bench
archive/scripts/quality_* optional G1 study, source sampling, reference checks, calibration and controls
archive/examples/         the quickstarts and one script per source
tests/            the pytest suite; tests/data/soma_ref.npz is the fixture clip, soma_rig.npz its SOMA rig
```

## Tests

```
uv run pytest -q -n 16            # 16 processes (pytest-xdist); a test on real data skips where its data is absent
```

`uv sync` installs the default group `dev`: pytest, pytest-xdist and ruff ([installation.md](installation.md#steps)).
Use `uv sync --locked --group quality --group doc` and `.venv/bin/pytest` to include the optional constrained
repair and diagnostic tests. See [G1 kinematic quality](kinematic_quality.md).

The tests on real data read their data from environment variables (`tests/conftest.py`). With the variable unset or
the data absent, the test skips with a reason ending in `(set ROTO_<VAR>)`.

| variable | value |
|---|---|
| `ROTO_BVH` | the BONES-SEED SOMA BVH tree (`<date>/<key>.bvh`); its tests also need the SOMA rig of `roto prepare` |
| `ROTO_CLIPS` | the clip of each role of the tests on `ROTO_BVH`, `<role>=<date>__<key>` pairs separated by commas; the roles are `crawl`, `jump`, `pirouette`, `dusting`, `sit`, `stand_up` and `crouch` |
| `ROTO_PARC` | PARC's `dec_release` directory |

The repository names no BONES-SEED clip of these roles; their tests check values of the maintainers' clips.

`tests/test_bind.py` tests `tools/bind_robot.py` and skips without torch and trimesh ([Tools](#tools)): the fields
it writes into `soma_targets.npz` against the shipped files, and, with embreex, its snap to the exterior of the robot
meshes.

The other tests solve the fixture clip `tests/data/soma_ref.npz`: a synthetic 160-frame SOMA BVH at 120 fps (40
output frames on the A3) in which the body takes two steps, swings its arms and crouches. Its human is
`tests/data/soma_rig.npz`, the SOMA rig at the MHR mean identity of the public SOMA-X model (all shape parameters
zero), so the tests need no data of a dataset. `tools/build_fixture_clip.py` writes the rig, the clip, its source targets and its A3 solve after 3 SQP
iterations (dependency group `prepare`):

```
uv sync --group prepare
uv run python tools/build_fixture_clip.py tests/data
```

## Lint

```
uv run ruff check                 # pycodestyle errors, pyflakes and import order at 120 columns (pyproject.toml)
```

roto does not run `ruff format`.

## Docs

The pages of `archive/docs/` are Markdown that GitHub renders. Sphinx builds them into HTML with MyST, plus an API reference
from the docstrings (`archive/docs/api.rst`):

```
uv sync --group doc
uv run --group doc sphinx-build -W archive/docs out/archive-html
```

`-W` turns every warning into an error, so a broken link between pages fails the build. The build imports roto and
runs no solve. CI builds the current user guide separately.

## Tools

`tools/` holds the scripts that build the asset files (slots, normals, joint limits, hand hulls, colliders); they are
not part of the package. Run one from the checkout with `uv run python tools/<name>.py`; `--help` gives its arguments.
`tools/bind_robot.py` runs in an environment of its own (`tools/bind_requirements.txt`) and needs torch also for
`--help`.
[robots.md](robots.md#adding-a-robot) gives the steps for a new robot.

## Speed

`archive/scripts/bench.py` compares the end-to-end speed of a base and a candidate code tree. It runs the command line on each
clip of a list with each tree, in ABBA order, on one core per clip. The env file of a tree is a shell file that sets
`PY` to the interpreter of the tree's environment (`uv sync` in the tree), for example
`export PY=BASE_TREE/.venv/bin/python`.

```
archive/scripts/bench.py run clips.txt runs.jsonl --base BASE_TREE BASE_ENV.sh --cand CAND_TREE CAND_ENV.sh --repeats 3
archive/scripts/bench.py report runs.jsonl    # per clip: median wall ratio, same qpos; per cell: median, min, geomean
```

Use the archived script when both trees have the current layout. A line of `clips.txt` then looks like this.

```
g1 jog {code}/archive/examples/soma_bvh_a3.py /data/bvh/jog.bvh {out} --robot unitree_g1
```

The bench replaces `{code}` with the tree of the run and `{out}` with its output file.
The older `one` shorthand only works when both trees still provide the original command in `roto.cli`.
