# Contributing

Thanks for taking the time. Issues and pull requests are welcome.

## Before you start

- For a bug, open an issue with the steps to reproduce it.
- For a feature, open an issue first, so we agree on it before you write code.

## Making a change

1. Fork, then create a branch from `main`: `git switch -c fix/short-name origin/main`.
2. Set up and run the checks as [Development](#development) says. They must pass.
3. Commit in [Conventional Commits](https://www.conventionalcommits.org) style: `fix: handle empty input`.
4. Open a pull request against `main` and fill in the template.

Keep a pull request to one change. Add a test for a fix, and a line to `CHANGELOG.md` under `Unreleased`.

## Development

Building needs Rust 1.89+ and [uv](https://docs.astral.sh/uv/).

```bash
uv venv && source .venv/bin/activate
uv pip install maturin numers scipy pytest
maturin develop                                        # build sciers into the environment; --release to time it
```

The first build takes minutes, because numers is large; later ones take seconds. With `--release`, numers is optimized too,
which takes several times as long.

The checks CI runs:

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p sciers
python -m pytest -q tests
```

SciPy's own tests, with sciers in place of SciPy, take less than a minute on a `--release` build. They print what fails and
is not in `tests/scipy_suite_known.txt`:

```bash
uv pip install pytest-timeout hypothesis
python tests/scipy_suite.py                            # or some modules: linalg/test_basic optimize/test_zeros
python tests/scipy_suite.py --progress                 # writes PROGRESS.md
```

Benchmarks against SciPy, of the released wheel in a project of its own next to the repository:

```bash
uv init --bare sciers-bench && cd sciers-bench
uv add sciers scipy
uv run python ../sciers/bench/readme.py    # three full runs, about an hour each: writes bench/results.json; add --one-thread to pin all threads
uv run python ../sciers/bench/charts.py    # redraws docs/assets/bench-*.svg and bench/results.md
```

`python bench/scipy_speed.py linalg` is the quick look at one module, with a build of your own.
