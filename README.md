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
  <img src="https://img.shields.io/badge/status-beta-orange" alt="Status: beta">
  <a href="https://pypi.org/project/sciers/"><img src="https://img.shields.io/pypi/v/sciers?label=pypi" alt="PyPI"></a>
  <a href="https://crates.io/crates/sciers"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fcrates.io%2Fapi%2Fv1%2Fcrates%2Fsciers&amp;query=%24.crate.max_stable_version&amp;label=crates.io&amp;prefix=v" alt="crates.io"></a>
  <a href="https://pypi.org/project/sciers/"><img src="https://img.shields.io/badge/python-3.12%2B-3776ab" alt="Python 3.12+"></a>
  <a href="https://crates.io/crates/sciers"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fcrates.io%2Fapi%2Fv1%2Fcrates%2Fsciers%2Fversions&amp;query=%24.versions%5B0%5D.rust_version&amp;label=rust&amp;suffix=%2B&amp;color=b7410e" alt="Rust 1.89+"></a>
  <a href="https://docs.rs/sciers"><img src="https://img.shields.io/docsrs/sciers" alt="docs.rs"></a>
  <a href="https://github.com/partum55/sciers/actions/workflows/ci.yml"><img src="https://github.com/partum55/sciers/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/partum55/sciers/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/sciers" alt="License"></a>
</p>

<p align="center">
  <b>Docs</b>: <a href="https://docs.rs/sciers">Rust API</a> · <a href="https://docs.scipy.org/doc/scipy/reference/">Python (SciPy's API)</a> · <a href="https://github.com/partum55/sciers/blob/main/COMPATIBILITY.md">Compatibility</a>
  &nbsp;|&nbsp; <a href="https://github.com/partum55/sciers/blob/main/CHANGELOG.md">Changelog</a>
  &nbsp;|&nbsp; <a href="https://github.com/partum55/sciers/releases/latest">Releases</a>
</p>

sciers is a reimplementation of SciPy in Rust built directly on top of
[`numers::Array`](https://github.com/partum55/numers) (instead of `ndarray`), powered by
[`faer`](https://github.com/sarah-quinones/faer-rs) and [`rayon`](https://github.com/rayon-rs/rayon). Both Python and
Rust call one core.

sciers is an independent project, not affiliated with or endorsed by SciPy or its developers.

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
import numers as nm
from sciers import linalg, optimize

a = nm.array([[4.0, 1.0], [1.0, 3.0]])
b = nm.array([1.0, 2.0])

x = linalg.solve(a, b)  # array([0.09090909, 0.63636364])

lu = linalg.lu_factor(a)  # factor once, solve many times
linalg.lu_solve(lu, b)

r = optimize.minimize(lambda x: ((x - b) ** 2).sum(), [0.0, 0.0])
r.x  # close to b
```

- **The SciPy API.** The names, arguments and results of SciPy, tested against it. So far: all of `scipy.fft`, `scipy.ndimage`, `scipy.signal`, `scipy.sparse` and `scipy.cluster`; distances, kd-trees and rotations from `scipy.spatial`; `scipy.linalg` but for its access to BLAS and LAPACK and `interpolative`; all of `scipy.optimize`, `scipy.special`, `scipy.stats` and `scipy.differentiate`; `quad`, `tanhsinh`, `nsum` and `solve_ivp` from `scipy.integrate`; and the splines and interpolators of `scipy.interpolate`.
- **Built on `numers.Array`.** Uses [`numers::Array`](https://github.com/partum55/numers) instead of `ndarray` so arrays stay compatible with `numers` across Python and Rust.
- **One library, two languages.** `crates/sciers` holds the core implementation; `crates/sciers-py` converts arguments and calls it.
- **`faer` + `rayon` backend.** Linear algebra and parallel routines build on `faer` and `rayon`, sharing the same dependency versions as `numers`.

## Not supported yet

The Qhull classes of `scipy.spatial` and parts of the other modules. [PROGRESS.md](https://github.com/partum55/sciers/blob/main/PROGRESS.md) shows how much of each
module of SciPy is there, by its functions and its own tests, and [COMPATIBILITY.md](https://github.com/partum55/sciers/blob/main/COMPATIBILITY.md) lists what is
there, what is missing and what differs from SciPy.

## Usage

### Python

Functions take whatever `numers.asarray` does (arrays of numers and NumPy, lists) and return `numers.Array`. Arrays are
passed on without a copy, both ways, and never written to.

### Rust

```rust
use sciers::{Array, linalg};

let a = Array::from_vec(vec![4.0_f64, 1.0, 1.0, 3.0], &[2, 2])?;
let b = Array::from_vec(vec![1.0_f64, 2.0], &[2])?;
let x = linalg::solve(&a, &b)?;
```

### Threads

Large factorizations, distances, tree queries, interpolations and filters use a pool of threads:
`SCIERS_NUM_THREADS` of them, else
`NUMERS_NUM_THREADS`, else one per logical processor. The variables are read once, at the first such call. `numers` has
a pool of its own.

## Roadmap

- `fft`, `ndimage`, `signal`, `sparse`, `cluster`: done
- `spatial`: distances, kd-trees and rotations done, convex hulls and triangulations (Qhull) to come
- `linalg`: done, but for `get_blas_funcs`, `get_lapack_funcs`, `find_best_blas_type` and `interpolative`
- `optimize`: every function done, `sobol` and `halton` sampling and a few options to come
- `integrate`: `quad`, `tanhsinh`, `nsum`, `solve_ivp` and the rules for samples done, `solve_bvp`, `LSODA` and `cubature` to come
- `interpolate`: splines, piecewise polynomials, grids and radial basis functions done, `griddata` to come
- `special`: every function done, though they are not NumPy ufuncs; complex arguments of a few to come
- `stats`: every function done, the `lloyd` optimization of `qmc` to come
- `differentiate`: done

## Contributing

Issues and pull requests are welcome: see [CONTRIBUTING.md](https://github.com/partum55/sciers/blob/main/CONTRIBUTING.md)
for how to build and test. Report security issues as [SECURITY.md](https://github.com/partum55/sciers/blob/main/SECURITY.md) says.

## Acknowledgements

sciers is built on [numers](https://github.com/partum55/numers), [faer](https://github.com/sarah-quinones/faer-rs),
[rayon](https://github.com/rayon-rs/rayon), and [PyO3](https://github.com/PyO3/pyo3), and follows the behaviour of
[SciPy](https://scipy.org).

## License

[MIT](https://github.com/partum55/sciers/blob/main/LICENSE). Parts follow SciPy, MINPACK, QUADPACK, FITPACK and Boost: see [THIRD_PARTY.md](https://github.com/partum55/sciers/blob/main/crates/sciers/THIRD_PARTY.md).
