# Compatibility

What sciers implements of SciPy, and where it deliberately differs. The reference is SciPy 1.18; the tests in
`tests/` compare against it.

## `linalg`

| SciPy | Rust (`sciers::linalg`) | Python (`sciers.linalg`) |
| --- | --- | --- |
| `solve` (all of `assume_a`, `lower`, `transposed`) | `solve`, `solve_with` | yes |
| `inv` | `inv`, `inv_with` | yes |
| `det` | `det` | yes |
| `lu`, `lu_factor`, `lu_solve` | `lu`, `lu_factor`, `lu_solve` | yes |
| `cholesky`, `cho_factor`, `cho_solve` | `cholesky`, `cho_factor`, `cho_solve` | yes |
| `solve_triangular`, `solve_banded` | `solve_triangular`, `solve_banded` | yes |
| `expm` | `expm` | yes |
| `qr` (without `mode="raw"`) | `qr`, `qr_with` | yes |
| `svd`, `svdvals` | `svd`, `svdvals` | yes |
| `eigh`, `eigvalsh` (all of `b`, `type` and the subsets) | `eigh`, `eigh_with` | yes |
| `eig`, `eigvals` (without `b`) | `eig` | yes |
| `lstsq` | `lstsq` | yes |
| `pinv`, `pinvh`, `orth`, `null_space` | `pinv`, `pinvh`, `orth`, `null_space` | yes |
| `norm` | use `numers::linalg::norm` | yes, by `numers.linalg.norm` |

All of them take stacks of matrices and broadcast the leading axes, as SciPy's do.

### Differences

- **Results are `numers.Array`**, whatever the arguments were. `LinAlgError` is `numers.linalg.LinAlgError`.
- **Integers and booleans compute as `float64`.** SciPy computes `bool` and 8- and 16-bit integers as `float32` in some
  functions and `float64` in others.
- **`det` of `float32` and `complex64` multiplies in double precision**, so it does not overflow where SciPy's gives `inf`.
- **`overwrite_a`, `overwrite_b` and `overwrite_ab` are accepted and ignored.** Inputs are never written to.
- **`solve(transposed=True)` works for complex matrices** and solves `a.T @ x = b`. SciPy raises `NotImplementedError`.
- **Pivots of complex matrices** have the largest modulus; LAPACK takes the largest `|re| + |im|`. The factors that `lu`
  and `lu_factor` give can differ from SciPy's, and are as valid.
- **Elements of the triangle that `cho_factor` leaves undefined** are those of `a`. `cho_factor` returns `lower` as it was
  given, not as an array.
- **`trans` other than 0, 1, 2, `'N'`, `'T'` and `'C'` is a `ValueError`.** SciPy takes anything.
- **`assume_a="sym"` and `"her"`** mirror the triangle and use LU, not a symmetric indefinite factorization.
- **`driver` and `lapack_driver` are checked and change nothing.** `lstsq` always uses singular values, and `eigh` computes
  every eigenvalue before it picks a subset.
- **Signs and phases of singular vectors and eigenvectors** can differ from SciPy's, as they do between LAPACK libraries,
  and so can the order of the eigenvalues that `eig` gives.
- **Infinities and NaNs with `check_finite=False`** are a `LinAlgError` in the functions that iterate (`svd`, `eigh`, `eig`
  and those built on them).
- **`eigh` of a stack gives a tuple**, not a list, and `pinvh` gives the ranks of a stack as an array.
- **Error messages** say the same but are not always word for word SciPy's, and `rcond` in `LinAlgWarning` is an estimate
  that can differ from LAPACK's. For diagonal matrices it is right, where SciPy 1.18 reports its reciprocal.

### Not yet implemented

Generalized problems in `eig`, `schur`, `hessenberg`, `qz`, `ldl`, `polar`, matrix functions other than `expm`, special
matrices, banded and tridiagonal eigenvalue problems, `solveh_banded`, `cholesky_banded`, `solve_toeplitz`,
`solve_sylvester` and the other matrix equations, `subspace_angles`, the updates of factorizations (`qr_update` and
the like), and the `blas` and `lapack` modules.

## Not yet implemented

Decompositions (`qr`, `svd`, `eig`, `eigh`, `schur`, `hessenberg`, `qz`, `ldl`, `polar`), `lstsq`, `pinv`, `null_space`,
`orth`, `norm`, matrix functions other than `expm`, special matrices, `solveh_banded`, `cholesky_banded`,
`solve_toeplitz`, `solve_sylvester` and the other matrix equations, and the `blas` and `lapack` modules. For plain `qr`,
`svd`, `eigh`, `lstsq` and `pinv`, use `numers.linalg` meanwhile.

## Not yet implemented

- `optimize`
- `integrate`
- `interpolate`
- `signal`
- `special`
- `stats`
- `spatial`
- `sparse`
