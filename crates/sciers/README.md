<!-- TODO: add logo assets -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/partum55/sciers/main/docs/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/partum55/sciers/main/docs/assets/logo-light.svg" alt="sciers" width="420">
  </picture>
</p>

<p align="center">
  <b>SciPy for Rust, in pure Rust.</b><br>
  Scientific computing built on <code>numers::Array</code>, powered by <code>faer</code> and <code>rayon</code>.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/status-beta-orange" alt="Status: beta">
  <a href="https://github.com/partum55/sciers/actions/workflows/ci.yml"><img src="https://github.com/partum55/sciers/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://crates.io/crates/sciers"><img src="https://img.shields.io/crates/v/sciers" alt="crates.io"></a>
  <img src="https://img.shields.io/badge/rust-1.89%2B-b7410e" alt="Rust 1.89+">
  <a href="https://docs.rs/sciers"><img src="https://img.shields.io/docsrs/sciers" alt="docs.rs"></a>
  <a href="https://github.com/partum55/sciers/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
</p>

<p align="center">
  <b>Docs</b>: <a href="https://docs.rs/sciers">API</a> · <a href="https://github.com/partum55/sciers/blob/main/docs/rust-guide.md">Rust guide</a> · <a href="https://github.com/partum55/sciers/blob/main/COMPATIBILITY.md">Compatibility</a>
</p>

sciers is an independent project, not affiliated with or endorsed by SciPy or its developers.

```rust
use sciers::{Array, linalg};

let a = Array::from_vec(vec![4.0_f64, 1.0, 1.0, 3.0], &[2, 2])?;
let b = Array::from_vec(vec![1.0_f64, 2.0], &[2])?;
let x = linalg::solve(&a, &b)?;
```

- **Built on `numers::Array`.** Uses [`numers::Array`](https://github.com/partum55/numers) directly rather than `ndarray`.
- **SciPy's scope.** So far the solvers and decompositions of `scipy.linalg`, minimization, roots and least squares from `scipy.optimize`, `quad` and `solve_ivp` from `scipy.integrate`, the splines and interpolators of `scipy.interpolate`, and 126 functions of `scipy.special`; other modules follow.
- **Pure Rust.** The same crate is the core of the `sciers` Python package.
- **Powered by `faer` and `rayon`.** Shares dependency versions with `numers`.

## Install

**Rust**

```bash
cargo add sciers
```

## Usage

See the [API documentation](https://docs.rs/sciers), whose examples run as tests.

## License

[MIT](LICENSE). Parts follow SciPy, MINPACK, QUADPACK, FITPACK and Boost: see `THIRD_PARTY.md`.
