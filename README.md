<!-- TODO: add logo assets -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/partum55/sciers/main/docs/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/partum55/sciers/main/docs/assets/logo-light.svg" alt="sciers" width="420">
  </picture>
</p>

<p align="center">
  <b>SciPy for Python and Rust, written in Rust.</b><br>
  Scientific computing on top of <code>numers.Array</code> behind the SciPy API you know.
</p>

<p align="center">
  <a href="https://pypi.org/project/sciers/"><img src="https://img.shields.io/pypi/v/sciers?label=pypi" alt="PyPI"></a>
  <a href="https://crates.io/crates/sciers"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fcrates.io%2Fapi%2Fv1%2Fcrates%2Fsciers&amp;query=%24.crate.max_stable_version&amp;label=crates.io&amp;prefix=v" alt="crates.io"></a>
  <a href="https://pypi.org/project/sciers/"><img src="https://img.shields.io/badge/python-3.12%2B-3776ab" alt="Python 3.12+"></a>
  <a href="https://crates.io/crates/sciers"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fcrates.io%2Fapi%2Fv1%2Fcrates%2Fsciers%2Fversions&amp;query=%24.versions%5B0%5D.rust_version&amp;label=rust&amp;suffix=%2B&amp;color=b7410e" alt="Rust 1.89+"></a>
  <a href="https://docs.rs/sciers"><img src="https://img.shields.io/docsrs/sciers" alt="docs.rs"></a>
  <a href="https://github.com/partum55/sciers/actions/workflows/ci.yml"><img src="https://github.com/partum55/sciers/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/partum55/sciers/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/sciers" alt="License"></a>
</p>

<p align="center">
  <b>Docs</b>: <a href="https://docs.rs/sciers">Rust API</a> · <a href="https://github.com/partum55/sciers/blob/main/docs/rust-guide.md">Rust guide</a> · <a href="https://docs.scipy.org/doc/scipy/reference/">Python (SciPy's API)</a> · <a href="https://github.com/partum55/sciers/blob/main/COMPATIBILITY.md">Compatibility</a>
  &nbsp;|&nbsp; <a href="https://github.com/partum55/sciers/blob/main/CHANGELOG.md">Changelog</a>
  &nbsp;|&nbsp; <a href="https://github.com/partum55/sciers/releases/latest">Releases</a>
</p>

sciers is a reimplementation of SciPy in Rust built directly on top of
[`numers::Array`](https://github.com/partum55/numers) (instead of `ndarray`), powered by
[`faer`](https://github.com/sarah-quinones/faer-rs) and [`rayon`](https://github.com/rayon-rs/rayon). Both Python and
Rust call one core.

## Install

**Python**

```bash
pip install sciers
```

```bash
uv add sciers
```

**Rust**

```bash
cargo add sciers
```

## Quick start

```python
# TODO: add quick start example once SciPy submodules are implemented
import sciers

print(sciers.__version__)
```

- **The SciPy API.** TODO: mirror SciPy submodules and semantics on top of `numers`.
- **Built on `numers.Array`.** Uses [`numers::Array`](https://github.com/partum55/numers) instead of `ndarray` so arrays stay compatible with `numers` across Python and Rust.
- **One library, two languages.** `crates/sciers` holds the core implementation; `crates/sciers-py` converts arguments and calls it.
- **`faer` + `rayon` backend.** Linear algebra and parallel routines build on `faer` and `rayon`, sharing the same dependency versions as `numers`.

## Not supported yet

- TODO: track unimplemented SciPy modules and functions.

## Usage

### Python

TODO: document Python usage and interoperability with `numers.Array`.

### Rust

```rust
// TODO: add Rust usage example once modules are implemented
use sciers::Array;

let a = Array::from_vec(vec![1.0_f64, 2.0, 3.0], &[3])?;
assert_eq!(a.shape(), &[3]);
```

### Threads

TODO: document thread pool configuration and interaction with `numers` / `rayon`.

## Benchmarks

TODO: add benchmarks against SciPy.

## Roadmap

- `linalg`
- `optimize`
- `integrate`
- `interpolate`
- `signal`
- `special`
- `stats`
- `spatial`
- `sparse`

## Contributing

Issues and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md)
for how to build and test. Report security issues as [SECURITY.md](SECURITY.md) says.

## Acknowledgements

sciers is built on [numers](https://github.com/partum55/numers), [faer](https://github.com/sarah-quinones/faer-rs),
[rayon](https://github.com/rayon-rs/rayon), and [PyO3](https://github.com/PyO3/pyo3), and follows the behaviour of
[SciPy](https://scipy.org).

## License

[MIT](LICENSE)
