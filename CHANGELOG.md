# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

## [0.5.3] - 2026-12-28

sciers 0.5.3 is the second round of speed: decompositions, BLAS, `special`, image filters, splines and sparse arrays. It also
corrects `hyp1f1`, `hyp2f1` and the tails of `vonmises.cdf`.

### Changed

- `linalg`: `schur` of large real matrices works with many shifts at a time, `cholesky` in place, `ldl` in blocks; they, `expm`,
  `cosm`, `sinm`, `solve` with `assume_a="pos"`, `solveh_banded` and `matrix_balance` are 1.5 to 10 times as fast. The eigenvalues on
  the diagonal of a real Schur form of order over 75 can come in another order than before. `eigvalsh`, `eigvals_banded` and
  `eigvalsh_tridiagonal` have a third or less of the error.
- `linalg.blas`: `axpy`, `scal`, `swap`, `dot` and `asum` of long vectors are 3 to 7 times as fast. `lapack.lamch` and `lartg` and
  `blas.rotg` take less than half a microsecond.
- `special`: roots of orthogonal polynomials, the Mathieu functions, `comb`, `perm`, `legendre_p`, `sph_harm_y`, `hyp1f1`, `hyp2f1` and
  the integrals `itj0y0`, `it2j0y0`, `iti0k0`, `it2i0k0`, `itstruve0` and `it2struve0` are 2 to 30 times as fast. `ellipk`, `ellipe`
  and `ndtr` are more accurate.
- `stats`: `expectile`, `tmean`, `tstd`, `kstat`, `nct.cdf` and `vonmises.cdf` are 1.5 to 20 times as fast.
- `ndimage`: morphology, minimum, maximum, uniform and Gaussian filters, `convolve1d` and the interpolation of images with
  `order=1` go row by row, take blocks of lines where they are not contiguous, and use threads: 3 to 20 times as fast for large
  images.
- `interpolate`: the FITPACK functions `splrep`, `splev`, `sproot`, `spalde`, `splint` and `insert` take about half of the time for few
  points. `interp1d` of many points uses threads.
- `sparse`: faster sums and products by elements, order checks and products with several vectors. `spatial.distance`: `cdist` and
  `pdist` with `braycurtis`, `canberra`, `chebyshev` and `hamming`, and `minkowski` of `float32`. `fft.fht`, `signal.savgol_filter`,
  `peak_prominences` and `optimize.nnls` are faster too.

### Fixed

- `special.hyp1f1` of a large whole `a` and a negative argument, where all digits were lost: `hyp1f1(1000, 1, -2)` was 865 in place of
  0.0245.
- `special.hyp2f1` where the terms about 1 cancel, `ellipe` next to 1, `it2i0k0` of large numbers, and the integrals of Bessel and
  Struve functions at 1e300, which were NaN.
- The tails of `stats.vonmises.cdf`, which were wrong by up to a factor of 4 near 1e-21.
- All functions of `special` can be pickled; 130 of them could not.

## [0.5.2] - 2026-12-28

sciers 0.5.2 is about speed: `special`, distributions, filters, sparse arrays and small calls into BLAS and LAPACK. With
numers 2.3.0 the Fourier transforms and what uses them are faster too.

### Changed

- `special`: calls on small arrays and numbers take 1 to 2 microseconds instead of 4 to 6, and large arrays are computed on several
  threads. `j0`, `j1`, `y0`, `y1`, `i0`, `i1`, `k0`, `k1` and the scaled ones are 10 to 40 times as fast and have about half of the
  error, `jv`, `yv`, `iv` and `kv` of small whole orders follow them. `erf`, `erfc`, `ndtr`, `log_ndtr`, `ndtri_exp`, `dawsn`,
  `erfi`, `gamma`, `gammaln`, `digamma`, `zeta` and `sici` are 2 to 10 times as fast, `airy` and `airye` of real numbers 40 times
  and to the last digits also far from 0, `pbdv` of orders 0 to 30, `hyp2f1`, `hyp1f1` and the inverses `betaincinv`, `fdtri` and
  `stdtrit` 2 times and more. `softmax`, `log_softmax` and `logsumexp` use the vector instructions of numers.
- `linalg.blas` and `linalg.lapack`: calls with plain arrays of the right type and no keywords cost a third of what they did, for
  LAPACK those of the twelve most common families.
- `linalg.norm` of vectors and Frobenius norms, `cholesky`, the filters, interpolation and label statistics of `ndimage`, `medfilt`,
  `medfilt2d`, `order_filter`, direct `convolve` and `correlate`, elements and rows of sparse arrays, and `chebyshev` and `minkowski`
  are up to 30 times as fast.
- `stats`: the methods of distributions with numbers as parameters give their values in one pass, 3 to 6 times as fast for
  small arrays. Summary statistics no longer copy contiguous input. Discrete distributions compute each value once for arrays
  with many equal numbers.
- `interpolate.sproot` stops at the number of roots asked for, 4 times as fast. `integrate.simpson`, `trapezoid` and `romb`,
  `signal.lfilter` without feedback, `resample_poly` and `sepfir2d`, the constructor of `RBFInterpolator`, `optimize.root_scalar`,
  small sparse arrays and `fft.next_fast_len` are 1.3 to 5 times as fast.

### Fixed

- `special`: Bessel functions at the largest and smallest numbers. `i0`, `i1` and `iv` at 1e308 were 0 and are infinite, `y0`, `y1`,
  `k0` and `kv` at 5e-324 were NaN, `i0e`, `i1e`, `ive`, `k0e` and `k1e` at 1e308 were 0. `airy` far from 0 had lost up to three digits.
- `signal.lfilter` with a single coefficient in `a`: a NaN or an infinity in the signal no longer spoils all of the output after it,
  as in SciPy.
- `stats.argus.var` for `chi` over 20 had lost up to 12 digits.
- `linalg.blas`: `sbmv`, `hbmv`, `tbmv` and `tbsv` of a band matrix without rows raise an error, not a panic.
- Small factorizations inside `linalg.qz`, `ordqz`, `solve_continuous_are`, `sparse.linalg.eigsh`, `gmres` and `optimize.minimize`
  (`COBYLA`, `COBYQA`) ran on a second pool of threads, which `SCIERS_NUM_THREADS` did not limit and which a process has not after `fork`.

## [0.5.1] - 2026-12-27

### Changed

- Calls on small arrays are faster, `linalg.solve` and `linalg.lu_factor` of order 3 two to three times: arrays pass
  between sciers and numers without the buffer protocol. This needs numers 2.2 or newer; older ones work as before.
- `fft`: cosine and sine transforms are up to 4 times as fast, those of type 4 up to 5 times. Those of `float32` and
  `complex64` are computed in single precision, as in SciPy.
- `linalg.lapack`: `sytrs`, `hetrs`, `sytri`, `hetri`, `sysv` and `hesv` work by blocks and are 4 to 8 times as fast at order
  500. The QR, RQ and RZ factorizations and the products with their reflectors are about twice as fast, and the Schur form of
  complex matrices 5 times, also in `linalg.schur`.
- `ndimage.map_coordinates`, `affine_transform`, `zoom`, `shift` and `rotate` no longer copy a contiguous input that needs no
  spline filter.

### Fixed

- `ndimage`: interpolation of booleans with `mode="grid-constant"` takes any `cval` that is not 0 for `True`, as SciPy does.

## [0.5.0] - 2026-12-27

- `constants`, `fftpack` and `datasets`, `linalg.cdf2rdf` and `cluster.vq.py_vq`.
- `spatial`: `ConvexHull`, `Delaunay`, `Voronoi`, `HalfspaceIntersection`, `SphericalVoronoi` and their plots, with exact
  signs instead of Qhull; `sampling_method` of `optimize.shgo` and `optimization="lloyd"` of `stats.qmc`.
- `io` with `io.matlab`, `io.wavfile` and `io.arff`: MAT-files, Matrix Market, WAV, NetCDF 3, IDL, ARFF, Harwell-Boeing and
  Fortran files. Cells and structs of MATLAB and IDL come in an array class of its own, as numers has no objects.
- `interpolate`: `LinearNDInterpolator`, `CloughTocher2DInterpolator`, `NearestNDInterpolator` and `griddata` in several
  dimensions; the splines of two variables, on rectangles and spheres; `make_splrep`, `make_splprep`, `generate_knots` and
  periodic smoothing splines; `AAA`, `FloaterHormannInterpolator`, `NdPPoly` and `Rbf`.
- `linalg.blas` with all functions of BLAS that SciPy has, `linalg.get_blas_funcs` and `find_best_blas_type`; and
  `linalg.interpolative`.
- `integrate`: `odeint`, `ode` and `complex_ode` with all their integrators, `LSODA`, `solve_bvp`, `quad_vec`, `cubature`,
  `lebedev_rule`, `weight=` of `quad`, and solver classes of your own in `solve_ivp`.
- `linalg.lapack` with all 623 functions of LAPACK that SciPy has, and `linalg.get_lapack_funcs`. With it sciers has every
  public function of SciPy 1.18 that is not deprecated.

### Changed

- `integrate.solve_ivp` raises a `TypeError` for complex values of `fun` with a real `y0`; before, it dropped the imaginary
  part.

### Fixed

- On Python 3.14, functions given to `optimize`, `stats` and others may have annotations whose names are not defined when
  the program runs, such as those imported under `TYPE_CHECKING`.

## [0.4.0] - 2026-12-26

- `stats`: `rv_continuous`, `rv_discrete`, frozen distributions, `rv_histogram` and subclasses of users, all 21
  discrete distributions and all 110 continuous ones, with their functions in the Rust core, and fits of censored
  data.
- `stats`: the functions that describe samples, transform them and estimate from them, with `gaussian_kde`.
- `stats`: the hypothesis tests, correlation and regression, 56 functions.
- `stats`: `bootstrap`, `permutation_test`, `monte_carlo_test`, `stats.qmc`, `sobol_indices`, `fit`, `ecdf`,
  `logrank`, `CensoredData`, probability plots and graph correlation; `integrate.qmc_quad`, and `sobol` and `halton`
  starts of `differential_evolution`.
- `stats`: `contingency` and `mstats`.
- `stats`: the multivariate, matrix and random orthogonal and correlation distributions, `Covariance`,
  `random_table`, `vonmises_fisher`, `bayes_mvs` and `mvsdist`.
- `stats`: the random variables (`Normal`, `Uniform`, `Logistic`, `Binomial`, `Mixture`, `make_distribution`,
  `order_statistic`, `truncate`, `abs`, `exp`, `log`), `stats.sampling` and `stats.distributions`.
- `integrate.tanhsinh` and `nsum`, `optimize.elementwise` and `differentiate`.
- The functions of every element in `special` keep the mask of a masked array.
- `special.logsumexp` of complex numbers.
- `linalg.det` of a singular matrix is 0 also where the other pivots overflow, not NaN.
- `interpolate.interp1d` of points that are in order and `special.softmax` are faster.

### Fixed

- `interpolate.interp1d` of kind `"nearest-up"` at a knot that is repeated.
- `stats`: the values that a masked array of NumPy hides were counted; so were those hidden in a numers one by
  `anderson`, `cumfreq`, `relfreq` and `obrientransform`.
- `rng` and `random_state` take a generator of NumPy. It seeds a sciers one, so the samples are not SciPy's.
- `signal.sosfilt_zi` of sections whose first coefficient of `a` is not 1.
- `special`: `hyp1f1` next to `a = 0`, and `eval_legendre`, `eval_chebyt` and `eval_chebyu` of a high degree with a
  fraction.
- `special.lambertw` of real numbers between -1 and about -0.67 gave a wrong real value for the complex one.
- `special.hyp2f1` beyond 1 with `c` equal to `a` or `b` was infinite where it is a finite number.
- `special.beta` of two numbers far below zero was infinite or NaN where it is finite or zero.
- `integrate.trapezoid` of a masked array summed over the hidden values.
- `linalg.lu` of a matrix with no columns gave a `p` of the size of its rows.

## [0.3.0] - 2026-12-25

All of `scipy.optimize` and `scipy.special`.

- **Rust API change:** `special::sici_array` is gone, as `Function::named("sici")` has two results, and `Function`
  has the new variants `Real` and `Complex`.
- `optimize`: `linprog` and `milp` with a sparse bounded-variable simplex and branch and bound in Rust (not HiGHS),
  `linear_sum_assignment`, `quadratic_assignment` and `isotonic_regression`.
- `optimize`: all the methods of `minimize` (`dogleg`, the `trust-` ones, `trust-constr`, `TNC`, `COBYLA`, `COBYQA`),
  `HessianUpdateStrategy`, `BFGS`, `SR1`, `fmin_cobyla`, `fmin_tnc`, `method="dogbox"` in least squares and the
  complex step `"cs"`.
- `optimize`: the Broyden family, `newton_krylov`, `df-sane` and the Jacobian classes, `toms748`, `fixed_point`,
  `newton` of arrays and complex numbers, the global optimizers (`differential_evolution`, `dual_annealing`,
  `basinhopping`, `brute`, `direct`, `shgo`) and the `fmin` functions.
- `special`: inverses of the distributions, the noncentral chi-square, F and t distributions, `kolmogorov`,
  `smirnov`, `owens_t`, elliptic integrals and functions, further elementary and combinatorial functions, `errstate`,
  `seterr` and `geterr`.
- `special`: complex Bessel, Hankel, Airy and spherical Bessel functions, Kelvin and Struve functions, their
  derivatives, zeros and integrals, the gamma and error functions of complex numbers, `wofz`, `voigt_profile`, the
  Fresnel, sine, cosine and exponential integrals and `spence`; faster `ndtri` and `erfinv`.
- `special`: the hypergeometric functions, `wright_bessel`, `wrightomega`, the orthogonal polynomials and fractional
  degrees, Legendre functions and spherical harmonics, parabolic cylinder, Mathieu, spheroidal and ellipsoidal
  functions. They are not NumPy ufuncs.
- Known limits, listed with the other differences in `COMPATIBILITY.md`: `milp` can search for ever where whole
  variables are unbounded and no solution exists, large linear programs are slower than with HiGHS, and `shgo` samples
  by `"simplicial"` only.

## [0.2.0] - 2026-12-24

- **sciers is built on numers 2.0.** Rust programs that pass arrays to sciers or take them from it need numers 2,
  and the Python package needs `numers>=2`.
  The Python modules pass arrays through `numers-pyo3`, and sciers has no `unsafe` code.
- `sparse.linalg`: `eigs`, `eigsh`, `lobpcg` and `svds`, with restarted Lanczos, Arnoldi and bidiagonalization in Rust.
  With them, all of `scipy.sparse`.
- `optimize`: `least_squares` with `tr_solver="lsmr"`, sparse Jacobians, `LinearOperator`s and `jac_sparsity`;
  `lsq_linear` with sparse matrices, operators and `lsq_solver="lsmr"`. **Rust API change:** `LeastSquares.jac` is a
  `FinalJacobian`, `TrustOptions` has new fields `solver` and `lsmr`, and `LinearLeastSquares` is generic.
- `sparse.linalg`: `LinearOperator`, the iterative solvers (`cg`, `gmres`, `minres`, `lsqr`, `lsmr` and the others),
  `expm`, `expm_multiply`, `funm_multiply_krylov`, `onenormest`, `norm`, `matrix_power` and `LaplacianNd`.
- Sparse input and output in the older modules: sparse Jacobians and `jac_sparsity` in `BDF` and `Radau`,
  `KDTree.sparse_distance_matrix` as a sparse matrix, sparse constraints in `optimize`. **Rust API change:**
  `interpolate::design_matrix` returns a sparse matrix, and `Jacobian` has three new variants.
- `sparse.linalg`: the direct solvers `splu`, `spilu`, `spsolve`, `spsolve_triangular`, `factorized` and `inv`, with a
  supernodal LU in Rust.
- `linalg`: Schur and QZ forms (`schur`, `qz`, `ordqz`, `rsf2csf`, `hessenberg`), `eig` of a pair, Sylvester, Lyapunov
  and Riccati equations and the functions of matrices.
- `sparse.csgraph`: all of `scipy.sparse.csgraph`, with the graph algorithms in Rust. Unlike SciPy, `dijkstra` raises on a
  negative cycle instead of running for ever.
- `sparse`: the CSR, CSC, COO, BSR, DIA, DOK and LIL formats as arrays and matrices, construction, `find`, `tril`,
  `triu`, `save_npz` and `load_npz`, with the kernels in Rust.
- `linalg`: special matrices, banded, tridiagonal and Toeplitz solvers and eigenproblems, `ldl`, `polar`, `rq`,
  `cossin`, `matrix_balance` and the updates of QR factorizations.
- `signal`: filtering, FIR and IIR filter design, linear systems, spline and Savitzky-Golay filters; with the other
  lines on `signal`, all of `scipy.signal`.
- `signal`: `periodogram`, `welch`, `csd`, `coherence`, `spectrogram`, `stft`, `istft` and `ShortTimeFFT`.
- `spatial`: `transform.Rotation`, `RigidTransform`, `Slerp` and `RotationSpline`.
- `cluster`: all of `scipy.cluster.hierarchy` and `scipy.cluster.vq`. `optimal_leaf_ordering` gives optimal orders,
  where SciPy 1.18.1 often does not.
- `signal`: peak finding, waveforms, `max_len_seq`, the chirp z-transform and `lombscargle`.
- `signal`: windows and `get_window`, convolution and correlation, resampling, `detrend`, `hilbert`, median and Wiener
  filters.
- `ndimage`: all of `scipy.ndimage`.
- `spatial`: all of `scipy.spatial.distance`, `KDTree`, `cKDTree`, `Rectangle`, `procrustes` and `geometric_slerp`.
- `fft`: all of `scipy.fft`, with `dct`, `dst`, `fht` and the fast lengths, in Rust and Python.

## [0.1.0] - 2026-12-23

The first release, a beta.

- `linalg`: `solve` (finds the structure of the matrix, or takes `assume_a`), `inv`, `det`, `lu`, `lu_factor`,
  `lu_solve`, `cholesky`, `cho_factor`, `cho_solve`, `solve_triangular`, `solve_banded` and `expm`, for single matrices
  and stacks, in Rust on `numers::Array` and in Python on `numers.Array`.
- `linalg`: `qr`, `svd`, `svdvals`, `eigh`, `eigvalsh`, `eig`, `eigvals`, `lstsq`, `pinv`, `pinvh`, `orth`, `null_space` and
  `norm`.
- `optimize`: `minimize` (`BFGS`, `CG`, `Nelder-Mead`, `L-BFGS-B`), `minimize_scalar`, `root_scalar`, `brentq`, `brenth`,
  `ridder`, `bisect`, `newton`, `root`, `fsolve`, `least_squares`, `leastsq`, `curve_fit` and helpers.
- `optimize`: `minimize` with `SLSQP` and constraints (`LinearConstraint`, `NonlinearConstraint` or dicts), `Powell` and
  `Newton-CG`; `nnls` and `lsq_linear`.
- `integrate`: rules for samples, `fixed_quad`, `newton_cotes`, `quad` with `dblquad`, `tplquad` and `nquad`, and
  `solve_ivp` with `RK23`, `RK45`, `DOP853`, `Radau` and `BDF`.
- `interpolate`: `CubicSpline`, `PchipInterpolator`, `Akima1DInterpolator`, `PPoly`, `BPoly`, `BSpline`, `NdBSpline` and the
  functions that make them, `splrep` and its family, `UnivariateSpline`, `interp1d`, `RegularGridInterpolator`, `interpn`,
  `RBFInterpolator`, and the interpolators of Krogh and the barycentric formula.
- `special`: 126 functions of `scipy.special` for real arguments.
- `tests/scipy_suite.py` runs SciPy's own tests on sciers, and `PROGRESS.md` shows how much of SciPy is there.
- Arrays pass between `numers` and `sciers` in Python without a copy.
