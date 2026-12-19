# Contributing

## Set up

Use a [source checkout](docs/index.md) to install the test and documentation dependencies.

```
uv sync --locked --group quality --group doc
```

`uv run` builds the C++ core again after a change under `cpp/` or to `CMakeLists.txt`.

## Checks

```
uv run --no-sync pytest -q -n 4             # the tests; a test on real data skips where its data is absent
uv run --no-sync ruff check                  # the lint
uv run --no-sync sphinx-build -W docs _html  # the docs
```

The tests on real data read their data from the `ROTO_*` environment variables
([archive/docs/development.md](archive/docs/development.md#tests)). A change of a reader or of the solver also runs those tests.

CI runs on pushes and pull requests to `main` and `wang`. It checks lint, the C++ build, the test suites,
the documentation and the source and wheel packages. Run each archived study test directory in its own pytest
process so study-local module names remain distinct.

## Rules

- A change that keeps the formulation keeps the `qpos` of every output bit for bit, and every info field except the
  times and `versions`. A change of the formulation names the outputs it changes and why.
- Every commit keeps the README and `docs/` true: a commit that changes what they state also edits that text.
- Docs and docstrings state what the code is, for a reader who has not seen earlier versions.
- One part per commit. The subject is an imperative sentence ("Add ...", "Describe ..."), and the body says why.
- A change that a user can see adds a line to the top section of [CHANGELOG.md](CHANGELOG.md).
