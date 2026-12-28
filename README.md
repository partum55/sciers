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

- **The SciPy API.** The names, arguments and results of SciPy, tested against it. All public functions of SciPy 1.18 are there, but for those that SciPy deprecates; some lack an option.
- **Built on `numers.Array`.** Uses [`numers::Array`](https://github.com/partum55/numers) instead of `ndarray` so arrays stay compatible with `numers` across Python and Rust.
- **One library, two languages.** `crates/sciers` holds the core implementation; `crates/sciers-py` converts arguments and calls it.
- **`faer` + `rayon` backend.** Linear algebra and parallel routines build on `faer` and `rayon`, sharing the same dependency versions as `numers`.

## Not supported yet

Some options, and what SciPy deprecates, such as `scipy.odr`. [PROGRESS.md](https://github.com/partum55/sciers/blob/main/PROGRESS.md) shows how much of each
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

## Benchmarks

Each bar is SciPy's median time divided by sciers' on the same data, so above 1x sciers is faster. Each result is
checked against SciPy before it is timed. The bar chart shows 30 of the most used functions, chosen before timing, not by
the result.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/partum55/sciers/main/docs/assets/bench-ops-dark.svg">
  <img src="https://raw.githubusercontent.com/partum55/sciers/main/docs/assets/bench-ops-light.svg" alt="Speedup of sciers over SciPy for 30 common functions on 1,000,000 float64 elements and 1000 by 1000 matrices: from 7 times faster for optimize.brentq to 0.42 times for a Cholesky factorization; 17 faster, 13 slower">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/partum55/sciers/main/docs/assets/bench-sizes-dark.svg">
  <img src="https://raw.githubusercontent.com/partum55/sciers/main/docs/assets/bench-sizes-light.svg" alt="Speedup of sciers over SciPy from 100 to 1 million elements for solve, fft, gaussian_filter and erf">
</picture>

Measured on sciers 0.5.2 with numers 2.3.0, the wheels from PyPI, against SciPy 1.18.1 with its OpenBLAS. The machine is
a cloud virtual machine, not a quiet desktop: 4 logical cores of an Intel Xeon at 2.1 GHz with AVX-512, 16 GiB RAM,
Python 3.13. Both libraries run with their defaults: sciers uses all cores in many functions where SciPy uses one. The
benchmark has 1,618 calls of 1,230 public functions and 6,619 timings, from 100 to 1 million elements; 155 names are not
timed yet. Three full runs gave geometric-mean speedups of 1.386, 1.426 and 1.416; the median run is kept.

sciers is faster on 4,040 of the 6,619 timings, and runs at less than half of SciPy's speed on 777. By size, the geometric mean
is 1.74x at 100 elements, 1.35x at 1,000, 1.10x at 10,000, 1.32x at 100,000 and 1.47x at 1,000,000. By module it goes from
3.2x for `integrate` and 2.3x for `signal` to 0.75x for `fftpack` and 0.34x for `linalg.blas`.
[bench/results.md](https://github.com/partum55/sciers/blob/main/bench/results.md) has every number. Where sciers is slower:

- **Large matrices:** of 1000 by 1000, `schur`, `eigvalsh` and `det` run at 0.24x, `cholesky`, `inv` and `lu_factor` at
  0.4x to 0.5x, `svd` and `solve` at 0.65x to 0.75x (faer against OpenBLAS). `pascal(exact=False)` of 316 rows takes 1.2 s
  against 4 ms.
- **`linalg.blas` and `linalg.lapack`:** calls on 100 elements run at 0.1x to 0.45x, the fixed cost of a call from Python.
  `daxpy`, `dscal` and others that SciPy does in place make a copy.
- **Distributions of 100,000 elements and more:** `norm.cdf` runs at 0.4x, `lognorm`, `weibull_min` and `pareto` at 0.2x to
  0.3x; at 100 elements they are 3x to 5x faster. `boxcox` and `yeojohnson` run at 0.1x to 0.2x, `gmean` at 0.1x.
  `vonmises.cdf` and `nct.cdf` run at 0.03x to 0.07x from 1,000 elements.
- **`special` up to 10,000 elements:** `erf` and `expit` run at 0.5x to 0.6x. At 10,000 elements threads start, and times
  there change most from run to run. `sph_legendre_p_all` and `assoc_legendre_p_all` of many points run at 0.1x,
  `roots_hermite` of order 1000 at 0.05x, `mathieu_a` and `mathieu_b` at 0.05x to 0.15x.
- **Cosine and sine transforms:** `dct` runs at 0.5x to 0.7x from 100,000 elements, `dctn` at 0.35x to 0.5x from 10,000.
- **Sparse arrays:** products with a vector run at 0.35x to 0.7x, `C + C` and `C * C` of a million rows at 0.4x.

17 more calls are not timed at the sizes where the results differ from SciPy's. In 15 of them sciers has the better value,
checked with mpmath or by putting the result back: `itairy`, `obl_rad2`, `pro_rad2`, `levy_stable.pdf` and others.
`fftpack.shift` differs on purpose, and `det` of a complex matrix that overflows is NaN in place of infinity. `sparse.random_array` of 100,000 by 100,000 runs out of memory.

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
