# Compatibility

What sciers implements of SciPy, and where it deliberately differs. The reference is SciPy 1.18; the tests in
`tests/` compare against it.

`tests/scipy_suite.py` also runs SciPy's own tests of these modules with the functions of sciers swapped in. Of the 85,586
that SciPy itself passes, sciers passes 73,957; 7,013 pass but also call functions that only SciPy has, 1,119 need what is
listed as not implemented below, and 3,497 fail for known differences, most of them dtypes that numers does not have
(`longdouble`, objects, swapped byte order), that `overwrite_*` changes nothing, or that the functions of `special` are
not NumPy ufuncs. `tests/scipy_suite_known.txt` lists them. [PROGRESS.md](PROGRESS.md) counts against all of SciPy.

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
| `eig`, `eigvals` | `eig`, `eig_generalized` with `b` | yes |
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
- **Elements of the triangle that `cho_factor` leaves undefined** are those of `a`.
- **`lu` of a matrix without columns** gives a permutation of its rows; SciPy gives an empty one.
- **Strings, objects, times and `longdouble`** are a `TypeError`: numers does not turn them into numbers, or lacks them.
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

For the functions of BLAS and LAPACK by their names, and for `interpolative`, see [`linalg.blas`](#linalgblas),
[`linalg.lapack`](#linalglapack) and [`linalg.interpolative`](#linalginterpolative).

### Structured matrices and the updates of factorizations

| SciPy | Rust (`sciers::linalg`) | Python (`sciers.linalg`) |
| --- | --- | --- |
| `toeplitz`, `circulant`, `hankel`, `leslie`, `companion`, `fiedler`, `fiedler_companion`, `block_diag`, `convolution_matrix`, `khatri_rao` | the same names | yes |
| `hadamard`, `helmert`, `hilbert`, `invhilbert`, `pascal`, `invpascal`, `dft` | the same names | yes |
| `bandwidth`, `issymmetric`, `ishermitian` | the same names | yes |
| `cholesky_banded`, `cho_solve_banded`, `solveh_banded`, `solve_toeplitz`, `matmul_toeplitz`, `solve_circulant` | the same names | yes |
| `eig_banded`, `eigvals_banded`, `eigh_tridiagonal`, `eigvalsh_tridiagonal` | `eig_banded`, `eigh_tridiagonal` | yes |
| `ldl`, `polar`, `rq`, `qr_multiply`, `cossin`, `diagsvd`, `subspace_angles`, `orthogonal_procrustes`, `matrix_balance` | the same names | yes |
| `qr_insert`, `qr_delete`, `qr_update` | `qr_insert_rows`, `qr_insert_cols`, `qr_delete_rows`, `qr_delete_cols`, `qr_update` | yes |
| `clarkson_woodruff_transform` | `count_sketch` for dense matrices, with the rows and signs given | yes |

The Python functions take stacks where SciPy's do. The Rust functions take one matrix, but for `block_diag` and
`fiedler`, which take stacks.

#### Differences

- **`overwrite_a`, `overwrite_qr` and the other `overwrite_*` arguments change nothing**: inputs are never written to.
  The one exception in meaning is `qr_multiply(mode="left", overwrite_c=True)`, which multiplies by all of `q` as SciPy's
  does.
- **`bandwidth` of a matrix with more columns than rows counts its last row**, which SciPy 1.18 skips.
- **`matrix_balance` follows the published algorithm**, not LAPACK's `gebal`; scalings can differ by a power of 2 on
  some matrices.
- **`ldl`, `rq`, `qr_multiply`, `cossin`, `polar` and the updates are not LAPACK's**, so signs and phases of factors can
  differ. The results have the same shapes, dtypes and properties.
- **`eig_banded` finds eigenvectors on the dense matrix**, so they need memory of order `n * n`. Eigenvalues alone of a
  narrow band come from its reduction to a tridiagonal matrix. `max_ev` changes nothing.
- **`eigh_tridiagonal` computes subsets by bisection and inverse iteration** and everything by the QL family of `faer`.
  `lapack_driver` and `tol` are checked or accepted and change nothing.
- **`solve_toeplitz` computes in double precision**, as SciPy's does.
- **`ComplexWarning`** of `ldl` is `sciers.linalg._structured.ComplexWarning`: numers has none.

#### Not yet implemented

- `pascal` and `invpascal` with `exact=True` of orders whose elements do not fit 64 bits (above 34 or so; SciPy gives
  Python integers), and `invhilbert(exact=True)` above order 14. `exact=False` works.

### Schur decompositions, matrix equations and matrix functions

| SciPy | Rust (`sciers::linalg`) | Python (`sciers.linalg`) |
| --- | --- | --- |
| `hessenberg`, `schur`, `rsf2csf`, `cdf2rdf`, `qz`, `ordqz` | the same names | yes |
| `eig`, `eigvals` with `b` | `eig_generalized` | yes |
| `solve_sylvester`, `solve_continuous_lyapunov`, `solve_lyapunov`, `solve_discrete_lyapunov` | the same names, but for `solve_lyapunov` | yes |
| `solve_continuous_are`, `solve_discrete_are` | the same names | yes |
| `sqrtm`, `logm`, `funm`, `signm`, `fractional_matrix_power` | the same names | yes |
| `cosm`, `sinm`, `tanm`, `coshm`, `sinhm`, `tanhm`, `expm_frechet`, `expm_cond` | the same names | yes |

The Python functions take stacks where SciPy's do. The Rust functions take one matrix, but for `cdf2rdf`.

#### Differences

- **The Schur and QZ forms are not LAPACK's.** The Schur form comes from QR iterations of `sciers`, the QZ form from
  those of `faer`, so the order of the eigenvalues, and signs and phases in the factors, can differ from SciPy's. The
  results have the same shapes, dtypes and properties.
- **`qz` and `ordqz` raise `LinAlgError` where the iterations do not converge**; SciPy's `qz` warns.
- **Everything is computed in double precision** and given in the precision of the arguments. Where SciPy gives a
  double precision result for single precision arguments (`logm`, `fractional_matrix_power`, `expm_frechet`), the
  precision can differ.
- **`solve_sylvester` and the Lyapunov solvers do not scale against overflow**, as LAPACK's `trsyl` does.
- **`sqrtm` of a single number is its square root**; SciPy 1.18 gives the exponential of a scalar.
- **`sqrtm` of a matrix without a square root** (a nilpotent one) warns as SciPy does, and the entries that are not
  numbers can be `inf` where SciPy has `NaN`.
- **Long double input of `sqrtm`** is computed and given in double precision.
- **`lwork`, `overwrite_*` and `method="SPS"` change nothing**: inputs are never written to.
- **Some matrices that SciPy handles raise `LinAlgError`**: sorting by `schur(sort=...)` and `ordqz` where many
  eigenvalues are equal up to rounding (rank-deficient or strongly graded matrices), and rarely the iterations of the
  QZ form of large matrices of nearly uncoupled blocks. No wrong factorization is returned.
- **Ill-conditioned Riccati equations** can be solved less accurately: on one of SciPy's cases, whose solution is about
  1e12, the residual is 80 times SciPy's.
- **`eig` and `svd` agree with LAPACK to rounding, not to the last digit**, so where SciPy's own tests ask for exactly
  equal arrays or a few units in the last place (`eigs` and `eigsh` with `k` near `n`, one test of `svds`), they fail.

## `linalg.blas`

All 150 functions of SciPy's 59 families, by their names, with SciPy's signatures, defaults and checks.

| SciPy | Rust (`sciers::linalg::blas`) | Python (`sciers.linalg.blas`) |
| --- | --- | --- |
| the functions on vectors, such as `daxpy`, `zdotc`, `drotmg`, `idamax` | `axpy`, `dot`, `dotc`, `nrm2`, `asum`, `iamax`, `scal`, `scal_real`, `rot`, `rotg`, `rotm`, `rotmg` | yes |
| of a matrix and vectors, such as `dgemv`, `zhbmv`, `dtpsv` | `gemv`, `gbmv`, `ger`, `gerc`; `symv`, `hemv`, `syr`, `her`, `syr2`, `her2`, `trmv`, `trsv` of a `Triangle` that is full, banded or packed | yes |
| of matrices, such as `dgemm`, `zherk`, `strsm` | `gemm`, `symm`, `hemm`, `syrk`, `herk`, `syr2k`, `her2k`, `trmm`, `trsm` | yes |
| all of them by name | `call`, `names` | `get_blas_funcs`, `find_best_blas_type` |

### Differences

- **Nothing is written to.** `overwrite_*` arguments are accepted and ignored, and `axpy`, `swap`, `copy` and `scal`, which
  write to their arguments in SciPy without being asked, only give their results. The tests of `syr`, `her`, `syr2`, `her2`,
  `trmm` and `rot` in SciPy's suite that look for the result in the argument fail for this reason.
- **`error` is a public class.** It is raised where SciPy raises `_fblas.error`, for the same conditions, and its messages
  name the condition, the argument and the value as SciPy's do. SciPy's class has no public name.
- **Arguments that the library refuses are an `error`** too: `trans=1` of `herk` and `her2k`, `trans=2` of `syrk` and
  `syr2k` of complex matrices, matrices whose sizes do not fit each other in `syr2k` and `her2k`, and `gbmv` with fewer rows
  than `kl + ku + 1`. There SciPy's OpenBLAS prints a message and the result is not computed.
- **Functions for 64-bit sizes are always there.** `ilp64` only chooses the `int_dtype` and `module_name` that the function
  objects have; every function takes arrays of any size. SciPy raises `RuntimeError` for `ilp64=True` if it was built without them.
- **NaNs and infinities** in the matrices of `gemm`, `symm`, `trmm` and the like reach the result also where the other factor
  is 0, as they do in OpenBLAS for some sizes. `beta=0` and `alpha=0` do not read what they multiply, and triangles that are
  not used are never read.
- **Empty vectors in `ger`** are taken; SciPy's reads outside of them.
- **Lists with complex numbers for a real function** give a `ComplexWarning`, as arrays do, not a `TypeError`. `longdouble`,
  strings and `None` are a `TypeError`.
- **A call takes some 6 to 12 microseconds** more than SciPy's 0.1 to 1, as arrays are converted to those of `numers`, so
  work on small arrays is better written with array operations.

## `linalg.lapack`

All 623 functions of SciPy's 196 families, by their names, with SciPy's signatures, defaults, checks and order of results.

| SciPy | Rust (`sciers::linalg::lapack`) | Python (`sciers.linalg.lapack`) |
| --- | --- | --- |
| linear equations: `getrf`, `getrs`, `getri`, `gesv`, `gecon`, `potrf`, `sytrf`, `hetrf`, `trtrs`, the band, packed, tridiagonal and rectangular full packed kinds, and the expert drivers such as `gesvx` | by name | yes |
| orthogonal factorizations and least squares: `geqrf`, `geqp3`, `ormqr`, `tzrzf`, `tpqrt`, `gels`, `gelsd`, `gglse` | by name | yes |
| eigenvalues and singular values: `syevr`, `sygvd`, `stemr`, `geev`, `gges`, `trsen`, `tgsen`, `gesdd`, `gejsv`, `orcsd` | by name | yes |
| what these are made of: `larf`, `lartg`, `lasd4`, `laswp`, `lange`, `lamch`, `ilaver` | by name | yes |
| all of them by name | `call`, `names` | `get_lapack_funcs` |

### Differences

- **What other functions read is LAPACK's**: triangles, reflectors with their `tau`, pivots counted from 0 or 1 as in SciPy,
  the storage of bands and packed matrices, signs of the diagonal of `r`, and `info`. Factors of `sciers` can be given to
  functions of SciPy and the other way round.
- **What LAPACK leaves open can differ**: signs and phases of eigenvectors and singular vectors, the order of the eigenvalues
  of `geev`, `gees` and `gges`, the parts of arrays that LAPACK uses as work space, and `work` itself, of which only the size
  in the first element is given. One of SciPy's tests of `gejsv` expects a sign, and fails.
- **Nothing is written to.** `overwrite_*` arguments are accepted and ignored. Some functions of SciPy change an argument
  without being asked, such as `ap` of `ppsv`; SciPy's test of `ppcon` needs that, and fails.
- **Many drivers are one.** `syev`, `syevd`, `syevr` and `syevx` compute the same, and so do `gesdd` and `gesvd`, and `gelss`
  and `gelsd`. All eigenvalues are computed also where some are asked for. `gejsv` has the accuracy of the others: tiny
  singular values are not accurate relative to themselves, and `workout` and `iworkout` have the ranks and scales of that way.
  Band matrices with more than one off-diagonal are solved as full ones.
- **`abstol` changes nothing**, and `ifail` is always 0.
- **Estimates of condition** are those of LAPACK in most functions. `dif` of `tgsyl` and `tgsen` is closer to the smallest
  singular value than LAPACK's, and the second one that `ctgsen` and `ztgsen` give for `ijob` 3 and 5 is right where LAPACK
  mixes up two matrices.
- **`scale` of `trsyl` and `tgsyl` is always 1**, as they do not scale against overflow.
- **NaNs give NaNs or an `info`**, not a hang or a crash: `gesdd` gives -4 for them, `gesvd`, `geev`, `gees` and the drivers
  for symmetric matrices a positive one. Condition numbers of matrices with NaNs can be 0.
- **Matrices of order 0** are taken by more functions than in SciPy, whose LAPACK refuses some of them with `info`.
- **Work arrays do not exist.** `lwork` and the like are only checked, and `*_lwork` functions give the sizes that the
  reference has as the best ones, which can differ from those of an optimized library.
- **`larfg` with a negative increment** scales the vector; LAPACK leaves it as it is.

## `linalg.interpolative`

| SciPy | Rust (`sciers::linalg::interpolative`) | Python (`sciers.linalg.interpolative`) |
| --- | --- | --- |
| `interp_decomp` | `interp_decomp`, for operators with `row_space`, for random sampling with `sketch` and `estimate_rank` | yes |
| `reconstruct_interp_matrix`, `id_to_svd`, `estimate_spectral_norm` | `interp_matrix`, `id_to_svd`, `estimate_spectral_norm` | yes |
| `reconstruct_matrix_from_id`, `reconstruct_skel_matrix`, `svd`, `estimate_rank`, `estimate_spectral_norm_diff` | made of the above | yes |

For the same seed the random numbers are SciPy's.

### Differences

- **Real matrices of two rows and complex ones of one row** work with random sampling to a precision. SciPy raises
  `IndexError` and `ValueError` for them.
- **A rank above `min(A.shape)`** is a `ValueError` in `interp_decomp` as in `svd`, for operators too, and so are empty
  matrices and an `idx` that is no permutation.
- **`proj` of a matrix whose rank is lower than asked for** is finite.
- **Matrices of very large or small numbers** are scaled. SciPy finds a wrong rank where the squares of their elements
  overflow or underflow.
- **Of columns that are equally far from the others**, another one can come first in `idx`, as rounding decides.

## `optimize`

| SciPy | Rust (`sciers::optimize`) | Python (`sciers.optimize`) |
| --- | --- | --- |
| `minimize`: `BFGS`, `CG`, `Nelder-Mead`, `L-BFGS-B` | `bfgs`, `cg`, `nelder_mead`, `lbfgsb` | yes |
| `minimize`: `SLSQP`, `Powell`, `Newton-CG`; `LinearConstraint`, `NonlinearConstraint` | `slsqp` with `Constraint`, `powell`, `newton_cg` | yes |
| `minimize`: `dogleg`, `trust-ncg`, `trust-exact`, `trust-krylov` | `trust_region` with a `RegionMethod` | yes |
| `minimize`: `trust-constr` | `trust_constr` with `RangeConstraint` | yes |
| `minimize`: `COBYLA`; `fmin_cobyla` | `cobyla` | yes |
| `minimize`: `COBYQA` | `cobyqa` with `LinearIntervals`, `NonlinearInterval` | yes |
| `minimize`: `TNC`; `fmin_tnc` | `tnc` | yes |
| `HessianUpdateStrategy`, `BFGS`, `SR1` | `HessianStrategy`, `QuasiNewtonHessian` | yes |
| `nnls`, `lsq_linear`, also of sparse matrices and operators (`lsq_solver='lsmr'`) | `nnls`, `lsq_linear`, `lsq_linear_lsmr` | yes |
| `minimize_scalar`: `brent`, `golden`, `bounded`; `bracket` | `brent`, `golden`, `bounded`, `bracket` | yes |
| `brentq`, `brenth`, `ridder`, `bisect`, `toms748`, `newton`, `root_scalar` | the same, and `secant`, `newton_complex`, `newton_array` | yes |
| `fixed_point` | the same | yes |
| `differential_evolution`, `dual_annealing`, `basinhopping`, `brute` | the same; `brute` without its `finish` | yes |
| `fmin`, `fmin_powell`, `fmin_bfgs`, `fmin_cg`, `fmin_ncg`, `fmin_l_bfgs_b`, `fmin_slsqp`, `fminbound`, `brent`, `golden` | the methods of `minimize` and `minimize_scalar` above | yes |
| `direct` | the same | yes |
| `shgo` | `shgo` with the `Shgo` trait, which samples the points for `ShgoOptions::sampled` | yes |
| `line_search` | `line_search_wolfe` | yes |
| `rosen_hess`, `rosen_hess_prod`, `show_options` | no | yes |
| `root`: `broyden1`, `broyden2`, `anderson`, `linearmixing`, `diagbroyden`, `excitingmixing`, `krylov`, and the functions of those names, `newton_krylov`; `BroydenFirst`, `KrylovJacobian`, `InverseJacobian` | `nonlin_solve` with `Broyden` or `Krylov`, or your own `Jacobian` | yes |
| `root(method='df-sane')` | `df_sane` | yes |
| `root`: `hybr`, `lm`; `fsolve` | `hybrid`, `levenberg` | yes |
| `least_squares`: `trf` and `dogbox` (also with sparse Jacobians, operators, `jac_sparsity` and `tr_solver='lsmr'`), `lm`; `leastsq` | `trf`, `dogbox`, `levenberg` | yes |
| `curve_fit` | use `levenberg`, `trf` or `dogbox` | yes |
| `approx_fprime`, `check_grad`, `rosen`, `rosen_der`, `Bounds` | `approx_derivative`, `Bounds` | yes |
| `linprog`, `milp`, `linprog_verbose_callback` | `linprog` of a `LinearProgram`, `milp` | yes |
| `linear_sum_assignment`, `quadratic_assignment` (`faq`, `2opt`) | the same, `quadratic_assignment_faq`, `quadratic_assignment_2opt` | yes |
| `isotonic_regression` | the same | yes |
| `elementwise.find_root`, `find_minimum`, `bracket_root`, `bracket_minimum` | `optimize::elementwise` | `optimize.elementwise` |

These take the steps that SciPy takes, and as many of them, but for rounding. `L-BFGS-B`, `SLSQP` and `nnls` are
written anew from their papers: they find the same minima, in about as many steps.

### Differences

- **Functions are called with `numers.Array`**, and with a `float` where there is one variable.
- **`fsolve` and `leastsq` call the function once or twice less**, as they do not try it first. The `fjac`, `r` and `qtf` of
  `fsolve` can differ from MINPACK's in signs.
- **`function_calls` and `iterations`** are right where an end of the bracket is the root; SciPy 1.18 leaves the
  iterations unset there.
- **`Newton-CG` without a Hessian** does not compute the gradient at a point again, so its `njev` is lower. It takes
  `jac='2-point'`, which SciPy refuses.
- **`lsq_linear(method='trf')`** goes on from the point that a shortened step leads to; SciPy 1.18 stays where it was.
- **The complex step (`'cs'`)** asks for one variable at a time, also with `jac_sparsity`. The calls that a Hessian
  product makes are counted in `njev`, a few off SciPy's count. Where `TNC` takes differences of such a gradient, the
  path differs with its last digit.
- **`least_squares(method='dogbox')`** gives the gradient of all variables in `grad` when a rejected step ends the
  run; SciPy then has zeros for the variables on a bound. With `tr_solver='lsmr'`, what `x0` of LSMR holds for those
  variables does not enter its products.
- **`least_squares(verbose=2)` and `lsq_linear(verbose=2)`** print as `verbose=1` does. The callback of
  `least_squares` gets `x` and `cost`.
- **With `tr_solver='lsmr'`, the steps are SciPy's but for rounding**, and where they end depends on it: a few calls
  more or less, as for SciPy itself from a start moved by `1e-14`.
- **The columns that `jac_sparsity` lets differences move at once** are grouped in their order, SciPy's in a random one,
  so a `fun` can be called another number of times (`nfev` does not count these calls).
- **The sparse matrices and `LinearOperator`s are those of `sciers.sparse`**; a sparse `jac` of the result is a
  `csr_array`.
- **`workers=` is accepted and changes nothing.**
- **`Newton-CG` makes a sparse Hessian dense**; SciPy's multiplies with it as it is.
- **Everything is computed as `float64`**, also from a `float32` start, and results that are one number are a Python `float`.

Roots of systems and of arrays:

- **`newton` of an array does not count a NaN step as converged**, where SciPy returns the NaN as a root; it warns or
  raises as for other failures. A scalar `fprime` or `fprime2` is broadcast over an array `x0`; SciPy raises `IndexError`.
- **The solvers of large systems stop once both `x` and `f` hold a NaN**, and raise `NoConvergence`; SciPy goes on to
  `maxiter` first.
- **`KrylovJacobian` takes the methods of `sciers.sparse.linalg` by name** (or those functions), and of `inner_*` only
  `inner_m`, `inner_restart`, `inner_rtol` and `inner_atol`.
- **`df-sane` with `disp=True`** prints the norm only.

Trust regions and Hessian update strategies:

- **`trust-krylov` is written anew** (Lanczos vectors and the problem of their tridiagonal matrix), with the tolerances of
  trlib but without its hot starts, so that it can take other steps where the model is not convex. `disp` prints nothing
  of its inner iterations.
- **Conjugate gradients stop after `20 n + 20` steps**, and the search of `trust-exact` after 100000, also where a
  `maxiter` is larger. SciPy can go on for ever there, for example with NaN.
- **The private classes and functions** of `_trustregion*.py`, which SciPy's tests of them use, are not there.
- **`Newton-CG` with an update strategy** updates it from one iterate to the next only.
- **With both `hess` and `hessp`**, `hessp` is used, and the result has no `hess`.

`trust-constr`:

- **The counts can be far from SciPy's where rounding leads the steps apart.** As SciPy does, it updates `BFGS` and `SR1`
  from every point it looks at, also from two that differ in the last bits, and what they learn there is rounding. SciPy
  itself takes other numbers of steps from a start that is moved by `1e-13`.
- **Matrices of constraints and of `hess` are used as given**: sparse Jacobians are factorized by the sparse LU of
  `sciers.sparse`. There is no sparse Cholesky, so `factorization_method='NormalEquation'` is `'AugmentedSystem'`, as in
  SciPy without scikit-sparse.
- **`constr_nfev` with `finite_diff_jac_sparsity`** can differ, as SciPy groups the columns in a random order.
- **A Jacobian that is a `LinearOperator`** raises `ValueError`; SciPy fails later.
- **The private modules** of `_trustregion_constr` are not there.

`COBYLA`:

- **Points and counts can differ from SciPy's.** The method decides by the last bit of a sum wherever a radius is halved,
  and SciPy's own path changes when the start is moved by `1e-15`. The minima agree.
- **Fixed variables**: the constraint functions are given all the variables, and linear constraints lose the columns of the
  fixed ones. SciPy hands the functions the free variables only, and fails for linear constraints. So does the callback.
- **Bounds that fix all the variables** give the result of the one point; SciPy fails.
- **`disp`** prints one report at the end, whatever the level.

`COBYQA`:

- **Points and counts can differ from SciPy's**, where trials lie symmetrically and rounding chooses, as it does in
  SciPy. The minima agree.
- **The violation of nonlinear constraints is taken at the point itself.** SciPy takes it at the point without the fixed
  variables and before `scale` is undone, which fails or stops short of the minimum (seen with `scale=True`).
- **The constraint functions are not asked twice for a point**, so that they are called less often than by SciPy.
- **Models of all constraints are updated** also where the interpolation system is ill-conditioned; SciPy skips those
  after the first.
- **`disp`** prints one report at the end, not each call.

`TNC`:

- **A start outside the bounds is moved into them** before the first call. SciPy calls there first, and raises with
  finite differences.
- **Bounds with a lower one above the upper one raise `ValueError`** in `fmin_tnc` too, where SciPy returns `-1`.
- **`scale` and `offset` have a value for each variable**, the fixed ones too, and may be lists.
- **The printed log** writes `%g` numbers in another form.
- **Iterations are limited** to ten times `maxfun + n`, which only a run that stopped calling the function could reach.

Linear and integer programs:

- **One solver runs every method.** SciPy calls HiGHS; sciers has its own primal simplex method with a presolve, scaling
  and, for integers, branch and bound. `'highs'`, `'highs-ds'` and `'highs-ipm'` are the same, and so are the deprecated
  `'simplex'`, `'revised simplex'` and `'interior-point'`, which warn as in SciPy and give its `'highs'` results:
  `crossover_nit` is 0, and `x` is `None` where there is no solution. So what SciPy's own tests expect of those
  solvers does not happen: `x` of `inf` from their presolve, status 5, cycling without Bland's rule, warnings about a
  small `tol`, and errors for bounds of `inf`. `tol`, `bland`, `autoscale` and `rr` change nothing.
- **The solution and the marginals** are one of those that are optimal; where there are several, SciPy's may be others.
  `nit`, `mip_node_count` and the other counts differ.
- **The tolerance options, `simplex_dual_edge_weight_strategy` and `disp` of `linprog`** are checked and change nothing.
  `milp` has no other options than SciPy's five, and warns of others, which it ignores.
- **`node_limit` gives status 1** (limit reached), as SciPy documents; SciPy 1.18 gives 4.
- **An integer program whose relaxation is unbounded** has status 4 (unbounded or infeasible) also with
  `presolve=False`, where SciPy often says 3.
- **NaN in the bounds or the matrix of `milp`** raises `ValueError`; SciPy passes it to HiGHS. `linprog` refuses an
  `integrality` other than 0 to 3, which SciPy takes.
- **There are no cutting planes**, so that hard integer programs take many more nodes than HiGHS, and may run into
  `time_limit` where it does not. `milp` without a limit runs until it is done.
  Where the relaxation is unbounded and no whole point exists, that can be never; the common divisors of rows of whole
  variables round their limits first.
- **Large sparse linear programs are slower than with HiGHS**, which has a dual simplex method: from about 1000 rows,
  often 3 to 10 times, and more on some network flow problems.
- **Very badly scaled problems** (entries that span ten and more powers of 10) can end with status 4 where SciPy solves
  them, or differ from SciPy where neither answer satisfies the constraints exactly.

Assignments:

- **`quadratic_assignment` draws other random numbers**, from `numers.random`: `'2opt'` without a full
  `partial_guess`, `P0='randomized'` and `shuffle_input` give other permutations than SciPy with the same seed.

Global optimizers. A seed gives the random numbers of SciPy, and so its run, but for these:

- **NaN counts as infinitely bad** in `differential_evolution`, of the objective or of a constraint. SciPy keeps a
  member with NaN as the best one and never leaves it, or takes a NaN constraint as satisfied.
- **Integer variables of `differential_evolution` stay within their bounds.** SciPy scales them by the bounds as given,
  and can return 4 for the bounds `(-3, 3.7)`. So with `integrality` the runs differ.
- **The best point of `dual_annealing` is never one where the objective is NaN or `+inf`**; SciPy keeps NaN for good
  if the point given as `x0` has it. `maxiter=0` returns and a temperature that is not positive raises `ValueError`:
  SciPy loops for ever.
- **NaN is never the minimum of the grid of `brute`**, and `basinhopping` does not report success for it.
- **`direct` counts NaN as `+inf`** and reports no success where it found nothing below `+inf`. Where it stops because
  of its levels or its memory, `x` is the best point; SciPy gives the last one evaluated. Its `callback` receives the
  best point, as SciPy documents, and SciPy 1.18 the last one evaluated.
- **`shgo` samples SciPy's points where each iteration triangulates the box or halves all of its parts** (`iters=1` with
  `n` up to `2^d + 1`, or `n=None`). A part that is halved over several iterations gets its points in another order,
  so results of `iters` above 1, `maxev` and the like differ; SciPy's order of the parts is that of a Python `set`.
  Its `nfev` counts all evaluations (SciPy's is out of date where the last iteration found no new minimizer).
  `success` is false where every minimum is NaN. Without a limit of iterations, points or time it stops after 100000
  points, where SciPy goes on until memory ends. More than 16 variables need `n` below `2^d`.
  With `'sobol'`, many of the points lie on common spheres: the triangulation, and so the starting points of the local
  searches, may then be other ones than in SciPy. One test of SciPy, whose constraint has a Jacobian of twice its size,
  ends in another point for that.
- **`show_options` lists the names of the options**, not their descriptions.
- **`fmin_ncg(retall=True)` gives each point**; SciPy 1.18 gives the last one as often as there were points.

### Not yet implemented

`tr_options={'show': True}`; a function of your own as the `method` of `newton_krylov`, and `inner_callback` and other
arguments of its inner method; the complex step (`'cs'`) for the Hessian of a constraint of `'trust-constr'`; `callback=` of `linprog`, and
`x0=` with `method='revised simplex'`; the option `symmetry` of `shgo`.

## `integrate`

| SciPy | Rust (`sciers::integrate`) | Python (`sciers.integrate`) |
| --- | --- | --- |
| `trapezoid`, `cumulative_trapezoid`, `simpson`, `cumulative_simpson`, `romb`, `newton_cotes`, `fixed_quad` | the same | yes |
| `quad` | `quad`, with `weight=` `quad_weight` | yes |
| `dblquad`, `tplquad`, `nquad` | nest `quad` | yes |
| `solve_ivp`: `RK23`, `RK45`, `DOP853`, `Radau`, `BDF`, `LSODA`, their classes and `OdeSolution`, with sparse Jacobians and `jac_sparsity`; classes of your own | `solve_ivp`, `OdeSolver` | yes |
| `odeint` | `odeint`, `Lsoda` | yes |
| `ode`, `complex_ode` with `vode`, `zvode`, `lsoda`, `dopri5`, `dop853` | `Vode`, `Lsoda`, `dopri` | yes |
| `solve_bvp` | `solve_bvp` | yes |
| `quad_vec`, `cubature`, `lebedev_rule` | the same | yes |
| `tanhsinh`, `nsum` | `tanhsinh`, `nsum` | yes |

`quad` and the solvers take the steps that SciPy takes, but for rounding. `lsoda` and `vode` take about as many.

### Differences

- **If `solve_ivp` reaches no point of `t_eval`**, `t` and `y` are empty arrays; SciPy gives empty lists.
- **`rtol` with one value per element** also works for `Radau` and `BDF`.
- **`quad` with a NaN as a limit** is a `ValueError`; SciPy gives 0.
- **`cumulative_simpson` of `float32`** without `x` stays `float32`.
- **The mask of masked arrays** is ignored.
- **The columns that `jac_sparsity` lets differences move at once** are grouped in their order, SciPy's in a random one,
  so a `fun` that is not vectorized can be called another number of times (`nfev` does not count these calls). Sparse
  matrices are those of `sciers.sparse`, factorized by its `splu`.

- **`vode` with a Newton iteration** needs as many steps as `zvode`. That of SciPy 1.18.1 needs up to hundreds of times as
  many calls on stiff problems, and fails on some with an `nsteps` that is enough for `zvode`.
- **`jac` of `ode`** gets the arguments of `set_jac_params`; SciPy gives it those of `set_f_params` in `vode` and `lsoda`.
- **`integrate` to the current `t`** changes nothing; `dopri5` and `dop853` of SciPy call this an error.
- **`min_step` and `hmin`** hold for `lsoda`, `odeint` and `LSODA`; SciPy does not pass them on. `tcrit` also holds if `t`
  decreases, and `first_step` takes the sign of the direction.
- **A NaN from the function** ends `lsoda`, `odeint` and `LSODA` with an error; SciPy calls it success. The rows of
  `odeint` that were not reached are NaN, where SciPy leaves what was in the memory.
- **`LSODA` ends** if 100 steps in a row are too short to change `t`; SciPy goes on for ever.
- **Tolerances with one value per element** also work for `dopri5` and `dop853`, and functions with a wrong number of
  values are an error there.
- **`dop853` of `ode`** shortens the step after one that failed by as much as the error asks for, as the Fortran code
  does. SciPy 1.18.1 always shortens it by the full `dfactor`, so its number of calls and its error differ.
- **Complex values of a function of real `y`** are a `TypeError` in all solvers. SciPy's `RK45`, `RK23`, `DOP853`, `Radau`,
  `BDF` and `solve_bvp` drop the imaginary part with a warning.
- **`quad_vec` with `points`** uses them also if `b < a`.
- **`cubature` from minus infinity to a number** is right: SciPy 1.18.1 integrates `f(-x)`. The imaginary part of complex
  values stays, and an integral that is NaN or infinite has the status `"not_converged"`.
- **`quad` with `weight=`** adds up in another order than QUADPACK, so results differ in the last bits: one test of SciPy's
  Mathieu functions wants an integral of `8.6e-7` of a function around 1 to 10 digits, which is less than rounding.
- **`quad` with `weight="cos"`, frequency 0** and an infinite limit starts at the other limit; QUADPACK starts at 0.

### Not yet implemented

`LowLevelCallable` in `quad`; objects as the `rule` of `cubature`, whose classes are private in SciPy.

## `differentiate`, and the elementwise solvers

`differentiate.derivative`, `jacobian` and `hessian` (in Rust, `differentiate::derivative`), `integrate.tanhsinh` and
`nsum`, and `optimize.elementwise` solve many problems at once: the function is called with the points of those that
have not stopped. They take SciPy's steps, and give its statuses and counts of evaluations.

### Differences

- **`float32`** is computed in `float64` and rounded at every step: results can differ in the last unit, and the error
  estimates, which are of the size of the rounding, by more.
- **Sizes that do not fit in memory** (`maxlevel` over 24, `order` over 2000) raise `MemoryError`.

## `interpolate`

| SciPy | Rust (`sciers::interpolate`) | Python (`sciers.interpolate`) |
| --- | --- | --- |
| `PPoly`, `BPoly`, `CubicSpline`, `CubicHermiteSpline`, `PchipInterpolator`, `Akima1DInterpolator`, `pchip_interpolate` | yes | yes |
| `BSpline`, `NdBSpline`, `make_interp_spline`, `make_lsq_spline`, `make_smoothing_spline` | yes | yes |
| `splrep`, `splprep`, `splev`, `splint`, `splder`, `splantider`, `sproot`, `spalde`, `insert` | by `BSpline` and `smooth_fit` | yes |
| `UnivariateSpline`, `InterpolatedUnivariateSpline`, `LSQUnivariateSpline` | by `BSpline` and `smooth_fit` | yes |
| `interp1d`, `KroghInterpolator`, `BarycentricInterpolator` and their functions | yes | yes |
| `RegularGridInterpolator`, `interpn`, `RBFInterpolator` | yes | yes |
| `make_splrep`, `make_splprep`, `generate_knots` | `fit_with_knots`, `knot_sets` | yes |
| `griddata`, `LinearNDInterpolator`, `CloughTocher2DInterpolator`, `NearestNDInterpolator` | `Scattered`, `estimate_gradients` | yes |
| `SmoothBivariateSpline`, `LSQBivariateSpline`, `RectBivariateSpline`, `BivariateSpline`, `bisplrep`, `bisplev` | `surface_fit`, `grid_fit`, `Surface` | yes |
| `SmoothSphereBivariateSpline`, `LSQSphereBivariateSpline`, `RectSphereBivariateSpline` | `sphere_fit`, `sphere_grid_fit`, `Surface` | yes |
| `AAA`, `FloaterHormannInterpolator` | `aaa`, `floater_hormann`, `Rational` | yes |
| `NdPPoly` | `NdPPoly` | yes |
| `Rbf`; `interp2d`, which only raises `NotImplementedError` as in SciPy | no | yes |

### Differences

- **`NdBSpline.design_matrix`** has a column for every coefficient; SciPy's ends at the last column that a point needs.
  In Rust, `design_matrix` is that of `BSpline` alone.
- **`PPoly.roots` and `solve`** of several polynomials give nested lists: numers has no arrays of objects.
- **Splines on grids** are solved directly, so `solver` and `solver_args` change nothing.
- **`make_lsq_spline`** uses QR for both methods, and `set_smoothing_factor` fits from the start.
- **`BSpline.integrate`** works for complex coefficients, and without extrapolation the spline is 0 outside its knots.
- **`BarycentricInterpolator.add_xi`** is right for an even number of old points, where SciPy 1.18 mixes up signs.
- **`RegularGridInterpolator`** of integers with descending points does not cut off fractions.
- **`LinearNDInterpolator` and `CloughTocher2DInterpolator`** find points on the edge of the hull inside. SciPy gives NaN for
  some of them, and its tests expect that.
- **`task=1`** of `splrep`, `splprep` and `bisplrep` goes on from the knots of the last call. SciPy 1.18 raises
  `UnboundLocalError` for the first two and an error about its workspace for `bisplrep`. After `task=-1`, or with other
  numbers of points or degrees, it starts anew. `bisplrep` with `task=-1` works; SciPy 1.18 raises an error or crashes for it.
- **`bisplrep`** has no limit from integers of 32 bits, so there is no `OverflowError` for many points, which a test of SciPy's
  expects.
- **`make_splrep` and `generate_knots`** with `bc_type="periodic"` that stop at `nest` knots still repeat at the ends. SciPy's
  last set of knots there does not, and its spline jumps.
- **`RectSphereBivariateSpline`** with `pole_continuity` and `s > 0` is what SciPy finds in memory that is all zeros. SciPy 1.18
  reads some that it has not set, and gives other splines or NaN from call to call.
- **Data that a fit cannot use** (NaN, infinities, weights of 0 for a surface, points outside `bbox`) raise `ValueError` for
  all splines of two variables. SciPy's `SmoothBivariateSpline` and `LSQBivariateSpline` warn and hold numbers without a
  sense.
- **`RectBivariateSpline`** with an odd degree changes only the knots along the axis that has as many as there can be; FITPACK
  then overwrites those of the other axis too.
- **`AAA`** takes a column of zeros in its matrix as such, where SciPy divides by its norm.

## `special`

All 359 public names; the numerical ones are in Rust as plain functions of `f64` and, over arrays, as `Function`:

- **Gamma and beta**: `gamma`, `gammaln`, `loggamma`, `gammasgn`, `rgamma`, `multigammaln`, `digamma`, `psi`,
  `polygamma`, `poch`, `beta`, `betaln`, `gammainc`, `gammaincc`, `betainc`, `betaincc` and their inverses, `zeta`,
  `zetac`
- **Combinatorics**: `binom`, `comb`, `perm`, `factorial`, `factorial2`, `factorialk`, `stirling2`, `bernoulli`, `euler`
- **Error functions and their relatives**: `erf`, `erfc`, `erfcx`, `erfi`, `dawsn`, `erfinv`, `erfcinv`, `wofz`,
  `voigt_profile`, `fresnel`, `modfresnelp`, `modfresnelm`, `erf_zeros` and the zeros of the Fresnel integrals
- **Bessel functions**: `jv`, `yv`, `iv`, `kv`, their scaled forms, `jn`, `yn`, `kn`, the Hankel functions, those of
  the orders 0 and 1, the spherical ones, the functions of Riccati, `lmbda`, their derivatives `jvp` to `h2vp`, and
  their zeros
- **Airy, Kelvin and Struve functions**: `airy`, `airye`, `ber` to `keip` and `kelvin`, `struve`, `modstruve`, with
  the zeros of the first two families
- **Integrals of these**: `itj0y0`, `it2j0y0`, `iti0k0`, `it2i0k0`, `itairy`, `itstruve0`, `it2struve0`,
  `itmodstruve0`, `besselpoly`
- **Distributions**: `ndtr`, `log_ndtr`, `ndtri`, `ndtri_exp`, the `bdtr`, `chdtr`, `fdtr`, `gdtr`, `nbdtr`, `pdtr` and
  `stdtr` families, the noncentral `chndtr`, `ncfdtr` and `nctdtr` families, all their inverses, `kolmogorov`,
  `smirnov` and theirs, `owens_t` and `tklmbda`
- **Elliptic**: `ellipk`, `ellipkm1`, `ellipe`, `ellipkinc`, `ellipeinc`, `ellipj`, `elliprc`, `elliprd`, `elliprf`,
  `elliprg`, `elliprj`
- **Integrals**: `expi`, `exp1`, `expn`, `sici`, `shichi`, `spence`; and `lambertw`
- **Orthogonal polynomials**: the `eval_` functions, also of fractional degrees, the `roots_` functions and their old
  names, the polynomials as objects (`legendre`, `jacobi` and the others), `assoc_laguerre`
- **Hypergeometric and Wright**: `hyp0f1`, `hyp1f1`, `hyp2f1`, `hyperu`, `wright_bessel`, `log_wright_bessel`,
  `wrightomega`
- **Legendre**: `legendre_p`, `assoc_legendre_p`, `sph_legendre_p`, `sph_harm_y` with their `_all` forms, `lpmv`,
  `lqn`, `lqmn`
- **Parabolic cylinder**: `pbdv`, `pbvv`, `pbwa`, `pbdv_seq`, `pbvv_seq`, `pbdn_seq`
- **Mathieu, spheroidal and ellipsoidal**: the `mathieu_`, `pro_` and `obl_` functions, `ellip_harm`, `ellip_harm_2`,
  `ellip_normal`
- **Elementary**: `cbrt`, `exp2`, `exp10`, `expm1`, `log1p`, `cosm1`, `powm1`, `sindg`, `cosdg`, `tandg`, `cotdg`,
  `radian`, `round`, `sinc`, `diric`, `agm`, `softplus`, `expit`, `logit`, `log_expit`, `logsumexp`, `softmax`,
  `log_softmax`, `entr`, `rel_entr`, `kl_div`, `xlogy`, `xlog1py`, `exprel`, `huber`, `pseudo_huber`, `boxcox`,
  `boxcox1p`, `inv_boxcox`, `inv_boxcox1p`
- **Errors**: `errstate`, `seterr`, `geterr`, `SpecialFunctionError`, `SpecialFunctionWarning`

Most agree with SciPy to about 1e-14, relative to the value or, near a root, to the size of the function around it.
Those of Bessel and Airy functions of complex arguments agree to about 1e-12.

Complex arguments are taken by the gamma function, `loggamma`, `rgamma`, `digamma`, the error functions, `wofz`,
`ndtr`, `log_ndtr`, `exp1`, `expi`, `sici`, `shichi`, `spence`, `fresnel`, the hypergeometric functions `0F1`, `1F1` and
`2F1`, `wrightomega`, the `eval_` functions but those of Hermite, the Legendre functions, `pbdn_seq`, `xlogy`, `xlog1py`, `airy`, the Bessel and
Hankel functions with their spherical forms and derivatives, `lambertw`, `expm1`, `log1p`, `sinc` and `elliprc` to
`elliprj`.

### Differences

- **Integers of every size compute as `float64`.**
- **The functions are not ufuncs**: they take `out`, but not `where` or `dtype`, and have no methods. So `softplus`
  takes no `where`, and SciPy's tests of its ufuncs, their signatures and array backends do not apply.
- **Arrays of exact integers are `int64`**: beyond it, `factorial2`, `factorialk` and `stirling2` raise
  `NotImplementedError` where SciPy gives objects, as `factorial` does beyond 20!. Scalars are exact at every size.
- **NumPy's `longdouble` is not read.**
- **Masked arrays**: the functions of every element give a masked array that hides what their arguments hide. The
  others drop the mask.
- **Noncentral distributions** have their values deep in the tails, where some of SciPy's are 0, NaN or wrong. The
  chi-square and F ones are NaN for a noncentrality above 2e9.
- **Their inverses, and others**, give the root where SciPy gives the bound of its search although there is one. Where
  no root or more than one exists, such as at a probability of 0 or 1, the two can give different answers. Where a
  result is determined by the arguments to fewer digits than a test of SciPy asks, as `btdtrib` next to 1, it differs
  within that.
- **The elliptic integrals** are within a few ulp, where SciPy's compensated sums pass tighter tests. Of complex
  arguments they are NaN on the cuts and where the method does not hold, not always where SciPy is; for tiny or huge
  real arguments some have values where SciPy gives NaN. `powm1(x, -inf)` for `0 < x < 1` is infinite, where SciPy
  gives 0.
- **`errstate` works out its reports** from the arguments and results, for real functions only. The reports of SciPy
  that come from the flags of the processor ("floating point ...") are missing, as are some of loss of precision and of
  underflow inside the older functions, and at NaN, infinite or all zero arguments the two do not always agree.
- **`j0(inf)`, `kve(v, inf)`** and the like are 0, where SciPy gives NaN; so are the integrals and Struve functions
  at infinity.
- **Where SciPy is wrong or inexact**, the values here are those of higher precision:
  - `yve`, `kve`, `hankel1e` and `hankel2e` of orders above 86 far from the origin, where SciPy gives 0 and worse.
  - `fresnel` of complex numbers away from the origin, and the imaginary part of `modfresnelp` and `modfresnelm` of
    negative numbers.
  - `itairy` beyond 5, `itstruve0` beyond 30, `it2i0k0` of large arguments, and the other integrals, which SciPy has
    to 5 to 9 digits. The Kelvin functions near 10 and `keip` near 0, likewise.
  - The zeros of the Bessel and Kelvin functions, which SciPy has to about 11 digits.
  - `spherical_in` of tiny arguments, `riccati_jn` and `riccati_yn` of tiny and negative ones, and `lmbda` at 0 and
    of negative arguments.
- **`wofz` and `voigt_profile`** can differ in the last digits, about 2e-15.
- **`erfcinv(5e-324)`** is finite and `spence(inf)` is `-inf`.
- **Bessel and Hankel functions of orders above 86 at arguments of 1e10** are NaN.
- **`eval_gegenbauer(0, 0, x)`** is 1, as `C_0` is of every `alpha`, where SciPy gives 0.
- **Failures of SciPy's tests against mpmath**, which run only where mpmath is installed. Wrong at the edge of the range:
  `digamma` of complex numbers left of zero beyond about 1e16, `iv` and `spherical_in` at 1e307 (0 where the value is
  infinite), `wrightomega` at -9e307 and `hyp0f1` of orders and arguments of thousands (infinite). In the last digits:
  `hyperu` and `btdtria`, `pbwa` at `(5, 5)` (4e-9), and `eval_legendre` at its zeros (1e-16 instead of 0).
- **`jnjnp_zeros`** puts the zero of `J_1` before the equal one of `J_0'`; SciPy does not keep an order.
- **`log_ndtr` of complex numbers near its zeros** loses digits to cancellation, as SciPy's does.
- **`tol` of `lambertw`** changes nothing.
- **The beta family is NaN for parameters beyond about 1e10**, and Bessel functions of orders beyond 1e7 can be.
- **The hypergeometric functions** are more accurate than SciPy's where those lose digits. Of a few large parameters
  `hyp2f1` has only about 7 digits, and some of SciPy's tests of its last digits fail. Of polynomials of degree near
  500, rare cases are wrong in every digit, where SciPy loses fewer. At a pole `c` with `a = c` or
  `b = c` the series ends at that degree also for real `x`, where SciPy gives `(1 - x)^-b`. At infinite and NaN
  arguments the two do not always agree.
- **`wright_bessel` and `log_wright_bessel`** have values where SciPy gives NaN, at large `b` and `x` and at huge `a`
  or `b`.
- **The Legendre functions**: `legendre_p` of a negative degree `n` is `P_{-n-1}`, where SciPy gives `z`. `lqn` and
  `lqmn` are infinite at 1 and -1, where SciPy gives 1e300, and keep their digits below -1 and on `|z| = 1`, where
  SciPy's recurrence does not. Where a value of `assoc_legendre_p` is NaN, so are its derivatives, not 0.
- **Parabolic cylinder functions**: `pbdv` and `pbvv` have their digits where SciPy loses them. `pbdn_seq` of a complex
  number is right where SciPy's values are not, and of a negative `n` it gives all `1 - n` of them, not three.
  `pbdv_seq` and `pbvv_seq` give the derivatives that SciPy leaves 0 for some negative orders.
- **`pro_cv` and `obl_cv` of a negative `c`** are those of `-c`, where SciPy gives `n (n + 1)`.
- **The modified Mathieu functions of the second kind and `pbvv` at large negative `x`** are right where SciPy's are
  wrong by many orders of magnitude.
- **Mathieu functions**: for a few orders and `q` SciPy gives the characteristic value of another order, and functions
  of that one; here they are the right ones.
- **`pro_rad2`, `obl_rad2` and their `_cv` forms** satisfy the Wronskian with the first kind to about 1e-11 (1e-5 at
  `c = 30`). SciPy's often do not, those of the oblate functions in most of the cases tried.
- **`errstate` reports** of the hypergeometric, Wright, Legendre, parabolic cylinder, Mathieu, spheroidal and
  ellipsoidal functions only the underflow of `wrightomega`.
- **Some sizes are bounded**: the results are NaN beyond 1000 for the spheroidal `m` and `c` and the `m` of the
  Mathieu functions of an angle, 1e5 for the orders of the parabolic cylinder functions.
- **The polynomials as objects** are subclasses of `numers.poly1d`.

### Not yet implemented

`extend='complex'` of the factorials, and complex arguments of `zeta`, `expn` and the other functions not named above
that take them in SciPy.

## `fft`

All 41 public names, with SciPy's signatures.

| SciPy | Rust (`sciers::fft`) | Python (`sciers.fft`) |
| --- | --- | --- |
| `fft`, `ifft`, `rfft`, `irfft`, `hfft`, `ihfft` and their 2- and n-dimensional forms | the same, those of `numers::fft` but for `hfft2`, `hfftn`, `ihfft2`, `ihfftn` | yes |
| `dct`, `dst`, types 1 to 4, their inverses and n-dimensional forms | `dct`, `idct`, `dst`, `idst`, `dctn`, `idctn`, `dstn`, `idstn` | yes |
| `fht`, `ifht`, `fhtoffset` | the same, and `fht_is_singular` | yes |
| `fftfreq`, `rfftfreq`, `fftshift`, `ifftshift` | those of `numers::fft` | yes |
| `next_fast_len`, `prev_fast_len` | the same | yes |
| `get_workers`, `set_workers`, `set_backend` and the other backend functions | | yes |

### Differences

- **Results are `numers.Array`**, computed in `float32` for `float16`, `float32` and `complex64`, else in `float64`.
  `longdouble` and arrays of swapped byte order are a `TypeError`: numers lacks them.
- **`workers` is checked and changes nothing**, and neither does `overwrite_x`: inputs are never written to. numers picks
  the threads of the Fourier transforms itself.
- **The cosine and sine transforms go by Fourier transforms of numers**, so their last digits differ from SciPy's, and
  those of types 4 take several times as long.
- **`orthogonalize` also counts for complex input**; SciPy 1.18 leaves it out there.
- **`irfft`, `hfft` and their n-dimensional forms of no numbers** are a `ValueError` even with a length given; SciPy gives zeros.
- **There is one backend**, the functions of sciers, and `"scipy"` names it. `set_backend`, `set_global_backend` and
  `register_backend` accept that name and change nothing.
- **`next_fast_len` and `prev_fast_len`** are not cached.
- **Errors for wrong axes, `d=0` and the like** can be of another type than SciPy's.

### Not yet implemented

`plan=`, which SciPy does not support either; backends of your own, and so `skip_backend`; other array libraries than
numers, except that `xp=` of `fftfreq` and `rfftfreq` converts the result.

## `ndimage`

All 75 public functions are in Python. In Rust, `sciers::ndimage` has what computes: the other functions are a few
lines of Python on top of these.

| SciPy | Rust (`sciers::ndimage`) | Python (`sciers.ndimage`) |
| --- | --- | --- |
| `correlate1d`, `correlate`, `uniform_filter1d`, `minimum_filter1d`, `maximum_filter1d`, `generic_filter1d` | same names | yes |
| `minimum_filter`, `maximum_filter`, `rank_filter`, `generic_filter` | same names | yes |
| the `gaussian`, `sobel`, `prewitt`, `laplace`, `median`, `percentile`, `uniform`, `convolve` and `vectorized` filters | `gaussian_kernel1d`, and the above | yes |
| `generate_binary_structure`, `binary_erosion`, `binary_dilation` | same names | yes |
| the other binary and the grey morphology | the above and the filters | yes |
| `distance_transform_bf`, `distance_transform_cdt`, `distance_transform_edt` | same names | yes |
| `label`, `find_objects`, `value_indices`, `watershed_ift` | same names | yes |
| measurements of labelled regions | `label_positions`, `grouped_sums`, `grouped_order` | yes |
| `spline_filter1d`, `spline_filter`, `map_coordinates`, `affine_transform`, `geometric_transform` | same names | yes |
| `shift`, `zoom`, `rotate` | `zoom_shift`, `affine_transform` | yes |
| `fourier_gaussian`, `fourier_uniform`, `fourier_ellipsoid`, `fourier_shift` | `fourier_filter`, `fourier_shift` | yes |

### Differences

- Big-endian arrays are refused: numers has none.
- The functions given to `generic_filter`, `generic_filter1d`, `labeled_comprehension` and `vectorized_filter` receive
  numers arrays.
- numers has no arrays of objects: `labeled_comprehension` with `out_dtype=object`, and so `histogram` with an array of
  labels, give a list.
- Of several equal smallest or largest elements of a region, `minimum_position` and the like give the first smallest
  and the last largest. SciPy's choice among them follows its unstable sort.
- `map_coordinates` and the other interpolations first copy the whole input as `float64`. SciPy reads only the elements that
  it needs when `order` is 0 or 1, which matters for a few points of a very large array.
- Filters compute in `float64`, so `int64` and `uint64` values beyond 2^53 are rounded. SciPy's rank filters of one
  axis keep them exact.
- For infinite coordinates, and ones beyond what an integer holds, SciPy's results come out of conversions that C
  leaves undefined; those of sciers differ in the modes that repeat the array.
- For arrays of no dimensions, `distance_transform_cdt` and `center_of_mass` give a result where SciPy raises.
- `rotate` takes its sine and cosine from the C library, which can differ from `scipy.special.sindg` in the last bit.
- `map_coordinates`, `affine_transform`, `shift`, `zoom` and `rotate` use threads for large outputs.

### Not yet implemented

- `LowLevelCallable` as the function of `generic_filter`, `generic_filter1d` and `geometric_transform`.

## `signal`

### Windows, convolution and resampling

All of `scipy.signal.windows`, and these names of `scipy.signal`, with SciPy's signatures.

| SciPy | Rust (`sciers::signal`) | Python (`sciers.signal`) |
| --- | --- | --- |
| the windows and `get_window` | `windows::Window`, `get_window`, `windows::dpss` | yes |
| `convolve`, `correlate`, `fftconvolve`, `oaconvolve`, `choose_conv_method` | the same | yes |
| `convolve2d`, `correlate2d`, `deconvolve` | the same | yes |
| `correlation_lags` | | yes |
| `upfirdn`, `resample`, `resample_poly` | the same, and `upfirdn_len`, `low_pass` | yes |
| `detrend`, `hilbert`, `hilbert2`, `envelope` | the same | yes |
| `order_filter`, `medfilt`, `medfilt2d`, `wiener` | the same, `medfilt` for `medfilt2d` | yes |

#### Differences

- **Results are `numers.Array`.** `longdouble`, arrays of swapped byte order, and of objects such as `Fraction`, are not
  supported.
- **The windows are computed in Rust**; `xp=` converts the result. `dpss` finds the eigenvectors by bisection and inverse
  iteration.
- **Sums of integers and booleans** are taken in 64-bit integers and then cast to their dtype.
- **Which of the sums and the transforms `method='auto'` picks** follows SciPy's estimate, which was fitted to SciPy's
  speed, not to that of sciers.
- **`detrend` fits each segment with the closed form of least squares**, and never writes to `data`.
- **`wiener` computes in `float64`**, so squares of integers do not wrap as in SciPy, and does not take complex numbers.
- **`medfilt` and `order_filter` sort `nan` above every number.**

#### Not yet implemented

`wiener` of complex numbers; other array libraries than numers, except through `xp=` of the windows.

### Filters, their design and linear systems

Everything of `scipy.signal` for filtering, with SciPy's signatures.

| SciPy | Rust (`sciers::signal`) | Python (`sciers.signal`) |
| --- | --- | --- |
| `lfilter`, `lfiltic`, `lfilter_zi`, `sosfilt`, `sosfilt_zi`, `filtfilt`, `sosfiltfilt`, `decimate` | the same, and `filtfilt_gust` | yes |
| `firwin`, `firwin2`, `firls`, `remez`, `minimum_phase`, `firwin_2d`, `kaiserord`, `kaiser_beta`, `kaiser_atten` | the same, `firwin_2d_circular` for `firwin_2d` | yes |
| `iirfilter`, the families, their `*ap` and `*ord`, `iirdesign`, `iirnotch`, `iirpeak`, `iircomb`, `gammatone` | the same, on zeros, poles and gain | yes |
| `freqz`, `freqs`, `sosfreqz`, `freqz_sos`, `*_zpk`, `group_delay`, `findfreqs` | at given frequencies | yes |
| `bilinear`, `lp2*`, `normalize`, `tf2zpk`, `zpk2sos` and the other conversions, `residue`, `invres` | the same | yes |
| `abcd_normalize`, `tf2ss`, `ss2tf`, `zpk2ss`, `ss2zpk`, `cont2discrete`, `lsim`, `dlsim`, `place_poles` | the same, on `StateSpace` | yes |
| `lti`, `dlti`, `TransferFunction`, `ZerosPolesGain`, `StateSpace`, `impulse`, `step`, `bode` and the like | | yes |
| `cspline*`, `qspline*`, `spline_filter`, `gauss_spline`, `sepfir2d`, `symiirorder1`, `symiirorder2` | the same, `spline_eval` | yes |
| `savgol_coeffs`, `savgol_filter`, `whittaker_henderson` | the same | yes |

#### Differences

- **Results are `numers.Array`**, `BadCoefficients` is sciers' own class, and `place_poles` and `whittaker_henderson`
  return objects of their own with SciPy's attributes.
- **Filters are designed, systems discretized and converted in double precision**, also from integers: `invres` of
  integers gives `float64`.
- **`invresz` of integers** gives `float64` coefficients; SciPy can give integers.
- **`whittaker_henderson` with an infinite penalty** can give about 1e-17 where SciPy gives a smaller number still.
- **`remez` is written from the paper of McClellan, Parks and Rabiner**, not translated, and searches for the extremal
  frequencies as their program does. Where a design is well-conditioned it agrees with SciPy to rounding. Where it is
  not (taps of a large size, or a ripple near rounding, as with long filters and wide gaps between the bands), rounding
  decides the taps and the ripple of either library, and whether it raises: moving a band edge by 1e-12 can change the
  ripple severalfold, so on one design either library can be far better than the other, without an error. A constant
  gain over one band can come out as an exact impulse where SciPy returns taps of any size. `desired` of only zeros
  gives zero taps; SciPy can raise.
- **`minimum_phase` with `method='hilbert'`** takes logarithms of values that are zero up to rounding in the stop band,
  so the taps can differ from SciPy's in the fourth digit.
- **The band edges of `buttord` and the like for band-stop filters** come from a minimisation to `1e-5`, and agree to
  about `1e-7`.
- **The zeros of the Bessel polynomials** are found from the equations between them, not from the coefficients; the poles
  agree to about `1e-11`.
- **`place_poles` starts from other bases of the kernels**, so where more than one gain places the poles, it can return
  another than SciPy's, about as well conditioned.
- **`symiirorder2` and `spline_filter` take complex numbers**; `sepfir2d` also takes filters longer than the image.
- **`whittaker_henderson` with a very large penalty** gives the least-squares polynomial, equal to SciPy's to rounding.

#### Not yet implemented

`longdouble` and object arrays in `lfilter` and `lfiltic`; other array libraries than numers, except through `xp=` of the
functions that have it; the responses at frequencies that the functions choose themselves, and the classes of linear
systems, in Rust.

### Spectra, peaks and waveforms

| SciPy (`scipy.signal`) | Rust (`sciers::signal`) | Python (`sciers.signal`) |
| --- | --- | --- |
| `find_peaks`, `peak_prominences`, `peak_widths`, `find_peaks_cwt` | yes | yes |
| `argrelmin`, `argrelmax`, `argrelextrema` | yes | yes |
| `chirp`, `sawtooth`, `square`, `gausspulse`, `sweep_poly`, `unit_impulse` | yes | yes |
| `max_len_seq`, `vectorstrength` | yes | yes |
| `czt`, `zoom_fft`, `czt_points`, `CZT`, `ZoomFFT` | yes (`Czt`) | yes |
| `lombscargle` | yes | yes |
| `periodogram` | `csd` with `noverlap` 0 | yes |
| `welch`, `csd`, `coherence`, `spectrogram`, `stft`, `istft` | yes | yes |
| `check_COLA`, `check_NOLA` | yes (`check_cola`, `check_nola`) | yes |
| `ShortTimeFFT`, `closest_STFT_dual_window` | yes (`ShortTimeFft`) | yes |

#### Differences

- **Equally high peaks** closer than `distance`: the last one stays. SciPy leaves it to `numpy.argsort`, which does the
  same for few peaks and depends on the machine for many.
- **`chirp` at `float32` times** is computed in double precision; SciPy computes its phase in single precision.
- **`float16`** waveforms give `float32`.
- **`prominence_data`** of other dtypes than SciPy asks for is taken if its numbers fit.
- **Spectra of single precision signals** are computed in double precision and then rounded, so their last digits
  are not SciPy's. `ShortTimeFFT.istft` is computed in double precision as well.
- **Round trips** through `stft` and `istft`, or those of `ShortTimeFFT`, can give round-off of the size of `1e-16`
  where SciPy gives an exact 0: the FFT of `numers` is not exact where SciPy's is.
- **`csd` and `welch`** pad a shorter signal with zeros also if the two differ in their number of dimensions, where
  SciPy raises.
- **`ShortTimeFFT.istft` from some negative `k0`** before the first slice gives the samples; SciPy raises a
  broadcasting error.
- **`istft` with `nperseg=1`** and a `boundary` gives the signal, where SciPy gives an empty one.

#### Not yet implemented

`find_peaks_cwt` of complex data or with a complex wavelet, and `check_COLA` and `check_NOLA` of complex windows.

## `spatial`

| SciPy | Rust (`sciers::spatial`) | Python (`sciers.spatial`) |
| --- | --- | --- |
| `distance.pdist`, `distance.cdist` with every metric and functions of two vectors | yes (`distance`) | yes |
| `distance.squareform`, `distance.directed_hausdorff` | yes | yes |
| the distances of two vectors, `is_valid_dm`, `is_valid_y`, `num_obs_dm` | by `cdist` | yes |
| `KDTree`, `cKDTree` | yes (`KdTree`) | yes |
| `Rectangle` | no | yes |
| `procrustes`, `geometric_slerp` | yes | yes |
| `transform.Rotation`, `RigidTransform`: every method, one or an array of them of any shape | yes (`transform`) | yes |
| `transform.Slerp`, `transform.RotationSpline` | yes | yes |
| `ConvexHull`, `HalfspaceIntersection` | yes | yes |
| `Delaunay`, `Voronoi`, also of the furthest site | yes; `Delaunay::voronoi` | yes |
| `SphericalVoronoi` | yes | yes |
| `QhullError`, `convex_hull_plot_2d`, `delaunay_plot_2d`, `voronoi_plot_2d` | no | yes |

Named metrics, and the queries for many points, run on several threads. The kd-tree gives the distances, the tree and the
pairs that SciPy's does. A seed of `Rotation.random` gives the rotations that it gives in SciPy.

### Differences

- **Kd-trees copy the data**, so `tree.data` changed afterwards does not change the tree.
- **The order of the points in a leaf** is not SciPy's, which is that of its C++ library's `nth_element`: `indices`,
  results that are not sorted, and which of equally near points is returned may differ.
- **`query_ball_point`** of several points gives nested lists: numers has no arrays of objects.
- **`workers`** is checked and changes nothing; `SCIERS_NUM_THREADS` sets the number of threads.
- **Arrays of objects and `longdouble`** are not taken, also with a function as the metric: numers has no such dtypes.
- **`minkowski` with `p <= 0`** raises a `ValueError` also by its name, where SciPy 1.18 computes.
- **`Metric::Dice`** and the other boolean metrics of the Rust core take elements that are not 0 as true (`Dice` without
  weights takes them as they are, as SciPy does).
- **`directed_hausdorff` of no points** is a `ValueError`; SciPy gives indices that mean nothing.
- **`Rotation.random()` without a seed** draws from the global state of `numers.random`, which `np.random.seed` does
  not set.
- **The sign of the quaternion of a `mean`** may differ from SciPy's: `q` and `-q` are the same rotation. So may the
  indices of `reduce` where several elements give the same angle, and the rotation of `align_vectors` where the vectors
  do not fix one.
- **A group of order above 2\*\*24** is a `ValueError`.
- **There is one implementation of rotations**, so none of the private backends of SciPy's.

#### Hulls, triangulations and diagrams

They are not a port of Qhull. The signs of all determinants are exact, so most of what Qhull does about rounding is not
needed, and results differ from SciPy's where the input is degenerate:

- **The order** of facets, simplices, ridges, Voronoi vertices and regions, and of the vertices within them, is not
  Qhull's. For points in general position the sets are the same.
- **Points on one sphere**, such as grids, are split into simplices by another rule, which only depends on the order of
  the points and not on whether they were added in steps. All simplices are proper: `Delaunay` never
  gives one of volume 0, and every point but copies of others is a vertex, where Qhull may leave some out as `coplanar`.
- **`Qz` and `Qbb` are not needed** for points on one circle: `Delaunay` works without. Points whose coordinates along
  one axis are 1e-300 times those along another are not refused as flat.
- **`Voronoi` has all ridges.** Qhull leaves out those to infinity with fewer vertices than dimensions, so in three
  dimensions and more some neighbours at the border are missing in SciPy.
- **`vertex_to_simplex` of a copy of a point** is a simplex of that point; SciPy 1.18 gives the number of a vertex there.
- **`coplanar` of `ConvexHull`** names one facet that the point is on, which may be another one.
- **`furthest_site=True`** has the points that are no vertices in a region without vertices.
- **`QhullError`** has messages of its own, and the attributes of a closed object stay usable.
- **Of `qhull_options`**, `QJ`, `Qc`, `Qt`, `Qz`, `Qu`, `QGn` and `QG-n` are followed, and those about rounding and printing
  (`Qbb`, `Qx`, `Qs`, `Qv`, `Qw`, `Q0` ... `Q15`, `Pp`) change nothing. Others raise `NotImplementedError`. `QJ` moves the
  points by random numbers of its own. `Delaunay` and `ConvexHull` give simplices with and without `Qt`, which
  `Voronoi` does not take.
- **At most 16 dimensions** for hulls and 15 for triangulations; more raise `NotImplementedError`.
- **SciPy's tests that fail** (in `tests/scipy_suite_known.txt`) compare the order of facets, vertices and regions or, with
  `QJ`, the split of points on one circle; ask that fewer than 23 of 18,855 simplices are too flat for `transform`, of which
  the exact triangulation has 31; and pass an object to `find_simplex`, which is a `TypeError` here and an `IndexError`
  in SciPy.
- **Coordinates that range over hundreds of decades** (1e-300 next to 1e300) need long exact integers: a triangulation of 1000
  such points in three dimensions takes seconds. Regular grids in four and five dimensions, where nearly every sign is an
  exact 0, take 2 to 10 times as long as with Qhull.

## `constants`

All public names, with SciPy's values.

| SciPy | Rust (`sciers::constants`) | Python (`sciers.constants`) |
| --- | --- | --- |
| the mathematical and physical constants, prefixes and units | the same as `f64` in capitals and in full (`SPEED_OF_LIGHT` for `c`); `NAMED` has them by SciPy's names | yes |
| `physical_constants`, `value`, `unit`, `precision` | `physical_constant(name)`, `physical_constants()` | yes |
| `find`, `ConstantWarning` | | yes |
| `convert_temperature`, `lambda2nu`, `nu2lambda` | arithmetic with `ZERO_CELSIUS`, `DEGREE_FAHRENHEIT` and `SPEED_OF_LIGHT` | yes |

The table is that of CODATA 2022 as NIST publishes it (<https://physics.nist.gov/cuu/Constants/>), with the constants of the
editions since 2002 that it no longer has, for which `value`, `unit` and `precision` give a `ConstantWarning`.

### Differences

- **`"natural unit of momentum"` and `"natural unit of momentum in MeV/c"`** have their values of 2022. SciPy 1.18 gives
  those of 2014.
- **Conversions give `numers` arrays or scalars.** Subclasses of `numpy.ndarray` are not kept.

## `fftpack`

All 31 public names, with SciPy's signatures, over [`fft`](#fft), whose differences hold here too.

| SciPy | Rust (`sciers::fftpack`) | Python (`sciers.fftpack`) |
| --- | --- | --- |
| `rfft`, `irfft`, `rfftfreq`, in FFTPACK's order of real numbers | the same names | yes |
| `diff`, `tilbert`, `itilbert`, `hilbert`, `ihilbert`, `cs_diff`, `sc_diff`, `ss_diff`, `cc_diff`, `shift` | the same names | yes |
| the other transforms, frequencies and lengths | use `sciers::fft` | yes |

### Differences

- **`shift` of an even number of points** multiplies the term of the highest frequency by `cos(n / 2 * a)`, as
  `y(u) = x(u + a)` asks for at the samples. SciPy multiplies it by `cos(n / 2 * a) + sin(n / 2 * a)`.
- **`cs_diff`, `sc_diff`, `ss_diff` and `cc_diff` are right where `sinh` and `cosh` overflow** but their ratio does not.
  SciPy gives NaN.
- **`diff` of an order so high that a coefficient overflows** gives NaN; SciPy raises `OverflowError`. `ss_diff` with
  `b=0` gives NaN or infinities, where SciPy can raise `ZeroDivisionError`; `period=0` is a `ValueError`.
- **An unknown type of `idct`, `idst`, `idctn` and `idstn`** is a `ValueError`, not a `KeyError`.
- **The operators take lists of integers**, which SciPy 1.18 refuses with NumPy 2.

### Not yet implemented

`fftpack.convolve`, the kernels behind the operators.

## `datasets`

All of SciPy's: `ascent`, `face`, `electrocardiogram`, `download_all`, `clear_cache`. They are in Python only.

### Differences

- **`pooch` is not needed.** `urllib` downloads the files when a function is called, from the same places as SciPy, and
  only those with the right SHA-256 are used, also from the cache.
- **The cache is the folder `sciers-data`**, not `scipy-data`, of the user's cache folder.
- **`clear_cache` deletes the files that sciers wrote**, not the folder and what else is in it.
- **`face(gray=...)`** takes anything true for true; SciPy only `True`. The colour image can be written to.

## `io`

All of `scipy.io`, `io.matlab`, `io.wavfile` and `io.arff` (the names in SciPy's `__all__`, without the deprecated
modules `harwell_boeing`, `idl`, `mmio`, `netcdf` and `arff.arffread`).

| SciPy | Rust (`sciers::io`) | Python (`sciers.io`) |
| --- | --- | --- |
| `mminfo`, `mmread`, `mmwrite` | `matrix_market`: the same names for paths, `Header::read`, `read` and `write` for bytes | yes, also files, `.gz` and `.bz2` |
| `loadmat`, `savemat`, `whosmat`, and all of `io.matlab` | | yes, formats 4, 5 and 7 |
| `netcdf_file`, `netcdf_variable` | | yes, NetCDF 3 (classic and 64-bit offsets) |
| `wavfile.read`, `wavfile.write` | | yes |
| `readsav` | | yes |
| `arff.loadarff` | | yes |
| `hb_read`, `hb_write` | | yes, without `hb_info` |
| `FortranFile` and its errors | | yes |

Files are taken for hostile: sizes in them are checked against the bytes that are there before memory is taken, and
pointers, cells and structures cannot make a reader loop. Such a file is an ordinary exception.

### Differences

- **Arrays of objects are `sciers.io._objects.ObjectArray`.** numers has no dtype `object`, so MATLAB's cells and structs, and
  IDL's pointers and structures with strings, come in a small class of their own. It has the shape, indexing, assignment,
  iteration, fields, `ravel`, `reshape`, `item` and `tolist` of NumPy's arrays, and its `dtype == object`, but no arithmetic,
  and `numpy.asarray` makes no such array of it. `savemat` takes it, nested lists, dicts and NumPy's own arrays.
- **Names that the format gives to methods stay methods.** A NetCDF attribute called `close` or `data` is only in
  `_attributes`; it does not replace the method.
- **`spmatrix`** has `None` for its default and warns as SciPy does, but the message is sciers' own.

MAT-files:

- **Format 4 of `savemat`** writes arrays of `bytes` so that they can be read again, and `""`, which SciPy refuses.
- **`whosmat` lists opaque objects**, for which SciPy raises `TypeError`.
- **Arrays that take no bytes in the file**, such as structs without fields, may have about a million elements in all.
- **`verify_compressed_data_integrity=False`** and the other options have SciPy's meaning. `long double` is not there, as in
  all of sciers.

Matrix Market:

- **Dense matrices without rows** are written and read. SciPy hangs or ends the process.
- **Files of symmetric dense matrices** that are too short, too long or not square are a `ValueError`, as is a symmetry of
  a matrix that is not square. SciPy reads such files, and writes them.
- **Exponents with `d`** (`1d3`) are read; SciPy gives 1.0.
- **A sparse matrix without entries** keeps its field in the file. SciPy writes `real`.
- **`float16` and `bool`** are written as `real` and `integer`.
- **The last digit** of a number can differ where two shortest texts give the same number. Some messages name a line where
  SciPy's do not.

NetCDF:

- **A scalar next to variables with records** is written where it belongs. SciPy writes it over the records.
- **`assignValue`** works for scalars. Records that nobody wrote are zeros; SciPy repeats those of the last write.
- **A file that cannot be read is not written over**, and a memory map cannot be written through `assignValue`.

Others:

- **`hb_write` leaves a column between numbers.** SciPy joins negative numbers of `float32`, which nothing can read then.
  Unsigned integers are written too.
- **`loadarff`** reads quoted values with spaces. Rows with too few values are a `ValueError` and a header without data a
  `ParseArffError`, not an `IndexError` and a `StopIteration`.
- **`readsav`** gives `None` for a pointer that only points to itself, where SciPy never returns.
- **`wavfile.read`** raises `ValueError` for headers with no channels or no bytes for a sample.

### Not yet implemented

`hb_info` of `hb_write`. As in SciPy, these are a `NotImplementedError` or a `ValueError`: MAT-files of version 7.3 (HDF5),
MATLAB functions in `savemat`, NetCDF 4, string and relational attributes of ARFF, Harwell-Boeing matrices that are symmetric,
complex or not assembled, and IDL's system variables and compiled routines.

## `cluster`

`sciers.cluster` is SciPy's `scipy.cluster`: all of `hierarchy` and `vq`.

| function | notes |
|---|---|
| `linkage` and `single` ... `ward`, `optimal_leaf_ordering` | SciPy's algorithms, so ties are merged in the same order |
| `fcluster`, `fclusterdata`, `leaders`, `cut_tree`, `leaves_list`, `inconsistent`, `cophenet`, `maxdists`, `maxinconsts`, `maxRstat` | |
| `is_valid_linkage`, `is_valid_im`, `is_monotonic`, `is_isomorphic`, `correspond`, `num_obs_linkage`, `from_mlab_linkage`, `to_mlab_linkage` | |
| `ClusterNode`, `to_tree`, `DisjointSet`, `dendrogram`, `set_link_color_palette` | in Python; `dendrogram` plots with matplotlib, which `no_plot=True` does not need |
| `vq`, `py_vq`, `kmeans`, `kmeans2`, `whiten`, `ClusterError` | |

`kmeans` and `kmeans2` take generators of `numers.random` or of NumPy. The streams of the two are the same, so a seed
gives the clusters that it gives in SciPy. `seed=` is taken as `rng=` is, as an older name with SciPy's meaning.

Differences from SciPy:

- `kmeans2(minit="random")` with more features than observations takes the signs of the singular vectors from `numers`,
  not from LAPACK, so it draws other starting centroids than SciPy, with the same distribution.
- `is_isomorphic` is true only for a one-to-one renaming of the clusters. SciPy's also is for some assignments that
  are not, such as `[1, 2, 3, 4]` and `[5, 6, 5, 6]`.
- The functions that read a linkage matrix refuse one whose clusters are used twice or before they are formed, also
  those that SciPy lets read past the end of an array. `fcluster` with `maxclust` needs `t >= 1`.
- `is_valid_linkage(warning=True)` warns about the first thing that is wrong, not all.
- `optimal_leaf_ordering` (and `linkage(optimal_ordering=True)`) finds the best order. SciPy's does not trace back
  which inner leaves gave each minimum, so it often returns a longer path between the leaves, sometimes longer than that
  of the order it was given.
- `vq` computes each distance from the differences, not from a product of matrices, which is more accurate for large
  values and slower for very many features.
- `cut_tree` fills every column asked for. SciPy leaves the column of one cluster per observation zero unless it is the
  first.
- `py_vq` warns that it is deprecated, as SciPy's does; it computes in double precision, as `vq` does not for `float32`.

## `sparse`

| SciPy | Rust (`sciers::sparse`) | Python (`sciers.sparse`) |
| --- | --- | --- |
| `csr`, `csc` and `bsr` arrays and matrices | yes (`Compressed`) | yes |
| `coo` arrays (of any dimension) and matrices | to compressed, dense and products (`Coo`) | yes |
| `dia` arrays and matrices | yes (`Diagonals`) | yes |
| `dok` and `lil` arrays and matrices | no | yes |
| `eye*`, `diags*`, `spdiags`, `identity`, `kron`, `kronsum`, `*stack`, `block_*`, `bmat`, `random*`, `rand` | no | yes |
| `find`, `tril`, `triu`, `swapaxes`, `permute_dims`, `expand_dims`, `matrix_transpose` | no | yes |
| `save_npz`, `load_npz`, the warnings, `issparse` and `isspmatrix*`, the choice of index types | no | yes |

The Python classes are those of SciPy, with the routines of its `_sparsetools` written in Rust. Files of `save_npz` are
read by SciPy and the other way round.

### Differences

- **numers has no `np.matrix`.** The `*_matrix` classes multiply and take powers as matrices do, and their sums keep two
  dimensions, but `todense()` and the other dense results are 2-D arrays, whose `*` and indexing are those of arrays.
- **`longdouble`, `clongdouble`, byte-swapped data and arrays of objects** are not taken: numers has no such dtypes. So
  `lil.rows` and `lil.data` are lists of lists.
- **Powers and some elementwise functions** may differ from SciPy's in the last digit: they are numers'.
- **A real sparse matrix divided by a complex one** keeps the imaginary part, which SciPy drops with a warning.
- **`load_npz` of a file with arrays of objects** raises numers' `OSError`, not a `ValueError`.

### Not yet implemented

The deprecated namespaces `scipy.sparse.base`, `bsr`, `compressed`, `construct`, `coo`, `csc`, `csr`, `data`, `dia`,
`dok`, `extract`, `lil`, `sparsetools` and `sputils`.

## `sparse.csgraph`

All of `scipy.sparse.csgraph`. The graph algorithms are in Rust (`sciers::sparse::csgraph`): shortest paths (Dijkstra,
Bellman-Ford, Johnson, Floyd-Warshall, Yen), breadth-first and depth-first search, connected components, minimum
spanning trees, maximum flow, matchings and the reverse Cuthill-McKee ordering. `laplacian` and the conversions between
representations are in Python.

### Differences

- **`dijkstra` from many sources runs on several threads.** The results are the same.
- **`reverse_cuthill_mckee`** takes nodes of equal degree in the order of their numbers. SciPy takes them as NumPy's
  unstable sort leaves them, which differs between processors.
- **No `np.matrix`:** `csgraph_from_dense` of one gives a `csr_array`.
- **Where SciPy fails, sciers answers:** `yen` on a graph without edges, `reverse_cuthill_mckee` of an empty matrix, and
  a masked array without a masked element.
- **`dijkstra` on a negative cycle** raises `NegativeCycleError`, where SciPy never returns or runs out of memory.
- **`longdouble` graphs** are not taken.

## `sparse.linalg`

### Direct solvers

| SciPy | Rust (`sciers::sparse::linalg`) | Python (`sciers.sparse.linalg`) |
| --- | --- | --- |
| `splu`, `spilu`, `SuperLU` | `SparseLu`, `LuOptions` | yes |
| `spsolve`, `factorized`, `inv` | by `SparseLu` | yes |
| `spsolve_triangular` | `solve_triangular` | yes |
| `is_sptriangular`, `spbandwidth`, `use_solver`, `MatrixRankWarning` | no | yes |

Differences from SciPy:

- **The LU is sciers's own, not SuperLU**, with faer's COLAMD and AMD for the orderings. So `perm_r`, `perm_c`, `L`,
  `U` and `nnz` of a factorization, and the last digits of a solution, differ from SciPy's. `MMD_ATA` and
  `MMD_AT_PLUS_A` are approximate minimum degree, not SuperLU's multiple minimum degree, and the columns are not
  reordered by their elimination tree. With `permc_spec="NATURAL"` the factors are SciPy's, up to ties and rounding.
  `nnz` is the number of stored entries of `L` and `U`; SciPy's also counts the zeros that fill its supernodes.
- **`spilu` drops more simply**, after ILUT: by `drop_tol` and by `fill_factor`, with the drop rules `basic`, `column`
  and `area`. So it is another preconditioner than SciPy's from the same parameters, often with less fill. A column
  with no pivot left raises `RuntimeError`; SuperLU would fill in a small one (`ILU_FillTol` is ignored).
- The other options of SuperLU (`relax`, `panel_size`, `Equil`, `RowPerm`, `IterRefine`, `SymmetricMode` and so on)
  are checked and change nothing: there is no equilibration and no row permutation beyond partial pivoting.
- `use_solver` and `use_umfpack` change nothing: UMFPACK is not used.
- `spsolve_triangular` reads only the triangle that `lower` names. `overwrite_A` and `overwrite_b` change nothing.
- `perm_r` and `perm_c` are new arrays each time, which do not keep the `SuperLU` object alive.

Not yet implemented: the column orderings `METIS_AT_PLUS_A`, `METIS_ATA`, `PARMETIS`, `ZOLTAN` and `MY_PERMC`; the
drop rules `prows`, `secondary`, `dynamic` and `interp`; and the modified ILU (`ILU_MILU` other than `SILU`).

### Iterative solvers and linear operators

| SciPy | Rust (`sciers::sparse::linalg`) | Python (`sciers.sparse.linalg`) |
| --- | --- | --- |
| `LinearOperator`, `aslinearoperator` | the trait `LinearOperator` | yes |
| `cg`, `cgs`, `bicg`, `bicgstab`, `gmres`, `lgmres`, `gcrotmk`, `minres`, `qmr`, `tfqmr` | yes | yes |
| `lsqr`, `lsmr` | yes | yes |
| `onenormest`, `expm_multiply`, `funm_multiply_krylov` | yes | yes |
| `expm`, `norm`, `matrix_power`, `LaplacianNd` | no | yes |

The iterations are in Rust. Sparse and dense matrices are used as they are; operators written in Python are called back,
with `numers` arrays.

Differences:

- **Rounding:** iterates agree with SciPy's to rounding. Where a method amplifies it, as `lsqr` and `lsmr` do on
  ill-conditioned problems, the iteration counts can differ by a few.
- **`gmres` on a singular matrix**, whose Krylov space leaves the least squares problem rank deficient, solves it from
  its singular values, as `lgmres` and `gcrotmk` do. SciPy divides by the rounding left on the diagonal.
- **`funm_multiply_krylov` of an eigenvector**, or of any `b` whose Krylov space is invariant early, uses all the vectors
  found. SciPy drops the last and can give zeros. A complex `f(tH)` of real input is kept.
- **`expm_multiply` over an interval** picks its parameters for the first time point itself, and by the magnitude of
  negative steps.
- **Where SciPy fails, sciers answers:** `lsmr` with a real `x0` and a complex `b`, and `cg` and the like on an operator
  whose `dtype` is `None`.
- **No array API:** `LinearOperator` and `aslinearoperator` take no `xp`. `longdouble` is not taken.

Not yet implemented: the deprecated namespaces `scipy.sparse.linalg.interface`, `isolve` and `matfuncs`.

### Eigenvalues and singular values

| SciPy | Rust (`sciers::sparse::linalg`) | Python (`sciers.sparse.linalg`) |
| --- | --- | --- |
| `eigs`, `eigsh` | `eigs`, `eigsh`, `EigenOptions` | yes |
| `ArpackError`, `ArpackNoConvergence` | no: `Eigen::converged` | yes |
| `lobpcg` | `lobpcg`, `LobpcgOptions` | yes |
| `svds` | `svds`, `SvdsOptions` | yes |

All modes of SciPy's are there, on dense and sparse matrices and on operators.

Differences:

- **`eigs` and `eigsh` are not ARPACK.** Lanczos and Arnoldi processes with a thick (Krylov-Schur) restart, with ARPACK's
  convergence test and transformations. Iteration counts differ, and so do the signs and phases of the eigenvectors and
  which vectors span the eigenspace of a repeated eigenvalue. Without `v0` the start is drawn from `rng`, so it is
  another one than SciPy's. The only codes of `ArpackError` are -1 (no convergence) and -9 (a zero starting vector).
- **The `'propack'` solver of `svds` is not PROPACK**, but the Golub-Kahan bidiagonalization with full
  reorthogonalization and a thick restart. Its basis has at most `max(3 k, 40)` vectors, or `maxiter` if that is less,
  and is restarted until converged; SciPy's `maxiter` bounds the whole Krylov space. A `tol` above `1e-4` counts as
  `1e-4`. It is slower than PROPACK where many vectors are needed.
- **A `sigma` on an eigenvalue, or next to it**, which leaves `A - sigma M` singular but for rounding, moves by about
  `1.5e-7` times the size of the matrix before it is factorized, where SciPy takes it as it is. An exactly singular sparse
  matrix is an error, as in SciPy.
- **With `sigma`, `float32` and `complex64` matrices are computed in double precision**, and the results rounded.
- **`svds` keeps the precision of `A`** where SciPy's `'lobpcg'` gives `float64` for a `float32` matrix.
- **`lobpcg` prints less** with `verbosityLevel`, iterates in the widest of the dtypes of `X` and the operators, calls a
  callable once more to learn its dtype, and does not warn of the in-place products of SciPy.
- **A real `eigs` with a complex `sigma` and `return_eigenvectors=False`** gives the eigenvalues; SciPy gives zeros.
- `longdouble` and object arrays are not taken.

## `stats`

### Statistics

The functions of `scipy.stats` that describe samples, transform them and estimate from them, its tests of hypotheses and
measures of association with SciPy's `axis`, `nan_policy`, `keepdims` and masked arrays, the resampling methods, fits of
distributions, survival analysis, `scipy.stats.qmc`, `scipy.stats.contingency` and `scipy.stats.mstats`, the
statistics of masked arrays. The engines, resampling and tests give SciPy's numbers for a seed, but where noted.

Differences from SciPy:

- `trimboth` and `trim1` keep the same values as SciPy's, in the order of a partition of numers, which is not that of
  NumPy.
- `kstat` and `kstatvar` of `float32` data compute in `float64`; SciPy loses digits in `float32`.
- `gaussian_kde.resample` draws from `multivariate_normal` of numers: in two or more dimensions the points differ from
  SciPy's for the same seed, with the same distribution.
- `gstd` of data with zeros under `nan_policy='omit'` is NaN, as it is without NaN; SciPy gives infinity.
- `rankdata` does not rank strings or objects.
- Some arguments that SciPy refuses are taken: booleans in `yeojohnson` and `tmean`, an empty or scalar `rankvals`
  of `tiecorrect`, `high` equal to `low` in the circular statistics, which gives NaN.
- `quantile` and `estimated_cdf` copy the sample once for every set of probabilities that it is broadcast with, and
  raise `MemoryError` where SciPy's views of it would do.
- `boxcox_llf` and `yeojohnson_llf` of a huge or tiny parameter give the likelihood, computed in logarithms, where SciPy
  overflows to NaN or infinity.
- Results that are sums can differ from SciPy's in the last digits. Two tests of SciPy ask for more than that: of
  `gaussian_kde` to 6e-14 and of `yeojohnson_llf` to 1e-15.
- `binned_statistic*` knows the functions of numers, such as `nm.std`, as it knows their names. Those of NumPy are
  called like any function: `np.std` of complex values then gives a complex array.
- `dunnett` integrates the multivariate t distribution by quadrature, where SciPy uses random points good to about
  1e-3: the p-values and intervals differ from SciPy's by that, and `rng` changes nothing. `tukey_hsd` integrates the
  studentized range in the same way, and keeps its accuracy far in the tail.
- `barnard_exact` and `boschloo_exact` look for the largest p-value on a grid of the shared probability, refined by
  sections, where SciPy uses `shgo`. The p-values agree to about 1e-6.
- `ks_1samp`, `ks_2samp` and the Cramér-von Mises tests give the distributions that SciPy does;
  `cramervonmises_2samp(method="exact")` raises `MemoryError` above `m * n = 10000`.
- `shapiro` follows Royston's approximations from their publication, not the Fortran that SciPy translates: they agree
  to about 1e-6.
- `anderson` fits `logistic` and `gumbel` by its own root finding, and its `fit_result` has only `params`, `success`
  and `message`.
- `ansari` counts its exact distribution in double precision; SciPy's single precision is good to about 1e-7.
- `theilslopes`, `siegelslopes` and the exact distributions raise `MemoryError` for samples too large to hold their
  pairs or counts, so `wilcoxon(method="exact")` above about 3200 differences; `fisher_exact` does for counts above
  1e15.
- Exact p-values that SciPy cannot reach are given: one-sided and large `ks_2samp`, where SciPy warns and takes the
  asymptotic value, and `kendalltau` of long samples, where SciPy rounds a denormal to 0. Some tests of SciPy expect
  its values there.
- `optimization="lloyd"` takes the regions of the points from their Voronoi diagram. SciPy's options `Qz QJ` give it a
  diagram with one more point near the middle, which moves the points around it, so its samples are other ones.
- `binomtest` does not raise the `OverflowError` that SciPy raises for a probability near the smallest number.
- `anderson_ksamp` of data with NaN is NaN.
- `anderson` of data of extreme scale, and `shapiro` of a constant sample, do not lose what SciPy loses; `anderson`
  of `logistic` can differ where SciPy's fit ends at a negative scale.
- The Monte Carlo method of `chi2_contingency` and `fisher_exact` draws its tables from hypergeometric distributions,
  not with SciPy's `random_table`: the p-values differ by their sampling errors.
- `workers` of `multiscale_graphcorr` and of the `qmc` functions does not choose the threads, which are those of
  sciers; a function given as `workers` is called.
- `Sobol.fast_forward` works with more than 32 bits, where SciPy raises.
- A resampling `method` with `nan_policy='omit'` takes one-dimensional samples only.
- The functions of `ecdf` give NaN at NaN, where SciPy's give the value of the last step.
- The statistic of `fisher_exact` by a resampling `method`, the probability of the table, can differ from SciPy's in
  the last bits, those of `gammaln`.
- The interval of `odds_ratio` is solved with the distribution function of sciers, which is exact to 1e-15 where
  SciPy's is off by up to 3e-10 (by mpmath). Six cases of a test of SciPy check it with SciPy's own.
- In `mstats`, what is masked stays out where SciPy lets it in: `winsorize` gives masked values back masked (SciPy
  unmasks and replaces them), `trimmed_stde` takes the winsorized values of what is not masked, and `tvar` of a masked
  array that hides nothing is its variance (SciPy divides by zero). `hdquantiles_sd` of one value is
  NaN (SciPy gives 0). `mjci` of equal values is 0, where rounding can
  give SciPy NaN.
- Among equal values, `mstats.trimr`, `winsorize` and `plotting_positions` take them in the order of the data; SciPy
  in that of its sort, so another of them can be masked, or have another position.
- Where a statistic of `mstats` is not defined, or the data have NaN, the result can be NaN where `numpy.ma` masks it.
- The private state of SciPy's implementations is not there, such as the `_allowance` of a `DunnettResult` and the
  caches of the exact distributions of `ansari` and `mannwhitneyu` and the `_no_deco` of `wilcoxon`, so `dunnett` gives
  no warning of an integral that did not converge. A few tests of SciPy use it.

The distributions and multivariate functions differ from SciPy's in the last digits:

- `multivariate_t.cdf` and `dunnett` choose their lattice rule with an FFT, among generators whose errors are equal to
  1e-15: another rounding picks another one, with another estimate. Two tests compare with that of SciPy's.
- `skewnorm.moment(4, 0)` is 1 unit of the last place from 3, as `gamma(2.5)` is from its value.
- Tests of `recipinvgauss.cdf` and `beta.entropy` ask for more digits than are left after their terms cancel, though
  `ndtr` and `betaln` of sciers are nearer the true values than SciPy's.

Not yet implemented:

- Complex data, but in `binned_statistic*`.
- `gaussian_kde.integrate_box` in two or more dimensions.
- `longdouble`, which numers does not have.

### Distributions

| SciPy | Rust (`sciers::stats::distributions`) | Python (`sciers.stats`) |
| --- | --- | --- |
| all 21 discrete distributions | yes | yes |
| all 110 continuous distributions, `levy_stable`, `studentized_range` and `vonmises` among them | yes | yes |
| `rv_continuous`, `rv_discrete`, frozen distributions, `rv_histogram`, subclasses of users | no | yes |
| `fit`, `expect`, `moment`, `stats`, `entropy`, `interval`, `support`, `rvs` | `stats`, `entropy`, `support` | yes |
| fits of `CensoredData` | no | yes |
| the multivariate distributions, `Covariance`, `bayes_mvs` and `mvsdist` | box probabilities of normal and t vectors, random tables, `random_correlation`'s rotation (in `multivariate`) | yes |

The functions of the built-in distributions are in the Rust core, in the standard form (no `loc` and `scale`); the
classes with their argument checks, generic methods, samplers and fits are in Python, as are the densities and moments
of the multivariate distributions, which are expressions of arrays, linear algebra and special functions. A seed or a
generator of `numers.random` gives the samples that SciPy's gives with that of NumPy, except as noted below.

#### Differences

- **Noncentral hypergeometric samples** are drawn by inverting the distribution function, so a seed gives other samples
  than SciPy's. SciPy's samplers are not to be used outside of it.
- **`rvs` without `rng`** draws from the global state of `numers.random`, which `np.random.seed` does not set.
- **Values, where SciPy's are wrong or have few digits**, are those of the definitions: discrete distribution functions
  between whole numbers, far tails of `skellam`, `zipf`, the noncentral hypergeometric distributions, `binom` (`isf`),
  the quantiles of `gamma`, `chi2` and `chi` with a shape of `1e10`, `truncnorm` far out in a tail or on a narrow
  interval, the kurtosis of `chi` with many degrees of freedom, and the density of `f` with `dfn` of `1e10`. Among the
  continuous ones also: far tails of `fisk`, `mielke`, `moyal`, `burr`, `kappa4`, `tukeylambda`, `landau`,
  `geninvgauss`, `norminvgauss`, `gausshyper`, `studentized_range` and `levy_stable`; the whole distribution function
  of `genhyperbolic` with `abs(b) == a`; and `kstwobign` near its mode.
- **`levy_stable`** takes every value from Nolan's integrals. SciPy rounds an index within 0.005 of 1 to 1 and a point
  near `zeta` to `zeta`, which changes values by about that much; sciers does so only within `1e-7` and `1e-12`. The
  methods `'dni'`, `'quadrature'` and `'fft-simpson'` are accepted and give the same values, and their settings have no
  effect. With an index of 1 in `S1`, `sf`, the logarithms and the quantiles make the same shift of the location as
  `pdf` and `cdf`; SciPy's do not.
- **`vonmises.cdf`** integrates the density; SciPy approximates it, to about `1e-12`.
- **`irwinhall` of more than 5000 terms** is NaN: the work grows with their square.
- **Some continuous functions are integrals**: a quantile of `studentized_range`, `levy_stable`, `genhyperbolic`,
  `norminvgauss`, `geninvgauss` or `gausshyper` takes milliseconds to seconds, as many distribution functions.
- **`logcdf` of a discrete distribution with shapes outside their domain** is NaN; SciPy gives 0 above the support.
- **The entropy of a discrete distribution by summation** is NaN where the values are too large to be told apart,
  where SciPy does not return.
- **Sums have at most 10 million terms**: a distribution function or quantile that needs more, such as those of
  `betabinom` or `betanbinom` with huge shapes, is NaN. A quantile that needs long sums takes seconds.
- **Probabilities below 1e-100** of `nchypergeom_wallenius` are 0, so its quantiles of such probabilities are not right.
- **The upper tail of `betanbinom`** is one less the sum below it, so has few digits where it is small, as SciPy's.
- **Shapes near the limits of floating point** (`inf`, `1e-300`, `1e300`) may give NaN where SciPy has a limit value,
  such as an infinite `N` of `boltzmann`, and the other way around.
- **Docstrings** are short, and not made from a template for each distribution, so they do not name its shapes or
  those of a subclass.
- **Complex arguments**, which SciPy takes for some functions such as `norm.logcdf` and `wrapcauchy.cdf`, raise
  `NotImplementedError`.
- **`ncx2.logpdf`** is finite where the density underflows; SciPy gives `-inf` there.
- **`studentized_range`** integrates at every `df`; SciPy takes the limit of infinite `df` from `df = 100000`, which
  is off by about `1e-5`.
- **The far tail of `norminvgauss`**: one of SciPy's tests expects `cdf(1500, 0.1, 0.09)` to leave a tail of
  `5.81e-11`; the integral of the density, also to 30 digits with mpmath, gives `6.354e-11`, which sciers returns.
- **The last bits** differ in places, where some of SciPy's tests ask for closer agreement than sciers reaches:
  moments of `irwinhall` (2 units of the last place), `recipinvgauss.sf` far out (`1.2e-14`), and the median of
  `rdist`, which is exactly 0 and SciPy's `-9e-16`.
- **A discrete quantile** takes a probability within a few roundings of `q` as reaching it, and `isf` compares the
  upper tail with `q`; SciPy takes `ppf(1 - q)`, which can miss by one where `q` is exactly such a probability.
- **`binom` with more than about `1e10` tries** has a NaN distribution function: `special.betainc` is NaN there.
  `beta` and `betabinom` share the limits of `special.betainc` with extreme shapes.
- **`multivariate_normal.rvs` and `multivariate_t.rvs` of correlated variables** draw from `multivariate_normal` of
  numers, whose factorization of the covariance has other signs than NumPy's: a seed gives other points, of the same
  distribution. Independent variables give SciPy's points.
- **The `cdf` of a normal or t vector** of three or more variables integrates over lattices that SciPy builds with its
  FFT, among generators whose errors are equal to rounding: a seed gives a value within the error of SciPy's, not the
  same. More than 2^28 numbers of a lattice and dimension raise `MemoryError`.
- **The `cdf` of two variables** is taken from the side of the box where its terms are small, so it keeps more of its
  accuracy in the lower tail than SciPy's.
- **The density of `multivariate_t` of huge `df`** keeps its digits; SciPy's loses them, all from about `df = 1e15`.
- **Parameters at the edges** that SciPy answers with NaN or infinity raise `LinAlgError`: `Covariance.from_precision`
  of a matrix with NaN or infinity, and `matrix_t.rvs` of NaN or nearly 0 degrees of freedom. `matrix_t.logpdf` of a
  mean of `1e300` is NaN, SciPy's `-inf`.
- **`multivariate_t` with infinite `df`** is the normal distribution in `pdf` and `cdf` too; SciPy's `pdf` fails and its
  `cdf` gives 0.
- **Huge concentrations of `vonmises_fisher`** have their density and entropy, and give points close to `mu`; a
  concentration near 0 gives uniform points. SciPy gives NaN, other points, or does not return. A NaN concentration
  gives NaN.
- **`random_table` of one column** by Patefield's algorithm is the sums of the rows; SciPy writes outside its table.
  A table whose rows but the last are zero has its last row, where SciPy's is zero. Patefield's algorithm raises
  `ValueError` for more than 2^40 counts, where its arithmetic has no digits left; SciPy gives any numbers or crashes.
- **SciPy's tests that fail** (in `tests/scipy_suite_known.txt`) check the class of SciPy's own frozen distributions;
  docstrings made from templates; the last bits of `special.gamma` and `special.ndtr` through SciPy's distributions;
  `binom.cdf` of `1e11` tries; and one `betanbinom.pmf` whose reference is off by `3.6e-9`. Of the multivariate
  ones: the mean of a sample to the last bit, which numers sums in another order; the entropy of `vonmises_fisher` with
  a concentration of 5000 to `2e-14`, where one unit of the last place of a Bessel function is `1e-12` of it; a
  `multivariate_t.cdf` to `5e-5`, within the error of the integration; and the message of LAPACK for a singular spread
  of a matrix t.

### Random variables

`Normal`, `Uniform`, `Logistic`, `Binomial`, `Mixture`, `make_distribution`, `order_statistic`, `truncate`, `abs`, `exp`
and `log` are in Python only; they compute what no formula gives with `tanhsinh`, `nsum` and `optimize.elementwise`.

- **`repr`** shows numers' numbers, `numers.float64(1.0)` where SciPy shows `np.float64(1.0)`.
- **`Binomial.cdf` between the integers** is that of the integer below; SciPy interpolates.
- **`pmf` of a truncated or transformed continuous variable** is 0; SciPy raises `RecursionError`.
- **Docstrings** of the classes that `make_distribution` makes are short, without examples.
- **SciPy's tests that fail** check the `repr` above, or that a quadrature differs from a formula in the last bit.

### `stats.sampling`

The generators that SciPy takes from UNU.RAN are written in Rust after the same methods. `UNURANError` and the codes at
the start of its messages are kept; most messages are worded differently.

- **Samples of the rejection methods** (`TransformedDensityRejection`, `SimpleRatioUniforms`) differ from SciPy's for the
  same seed, and so do the areas of the hat and the squeeze. `TransformedDensityRejection` chooses all its points at
  the setup, at most 10000, and adds none while drawing.
- **Numerical inversion** makes other intervals, so `intervals` differs and values agree with SciPy's only to within
  `u_resolution`. Where the density has a pole the error can be above it: about `1e-8` for `beta(0.5, 0.5)` with
  `NumericalInversePolynomial`.
- **`FastGeneratorInversion` with `loc` or `scale`** gives the values of the distribution asked for. SciPy takes the
  domain with them and then adds them again, in `ppf` of a distribution on a bounded or half-bounded support and in
  `qrvs` of any.
- **SciPy's tests that fail**: `test_threading_behaviour` needs one of the draws to reach a narrow stretch where the
  density raises, which depends on UNU.RAN's stream; and the far tail of `crystalball` differs by `2.5e-7` of its value,
  which is what `u_resolution` allows there.

## Not planned

SciPy deprecates these and will remove them: `odr`; `lagrange`, `pade` and `approximate_taylor_polynomial` of
`interpolate`; and `distance_matrix`, `minkowski_distance`, `minkowski_distance_p` and `tsearch` of `spatial`.
