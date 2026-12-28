# ruff: noqa: BLE001, C408, SIM905
"""Times the functions of sciers against SciPy's: ``python bench/scipy_speed.py [-n 9,10000] [-f name] [module ...]``.

A call is an expression on the variables that ``inputs`` makes, with the functions of the module as names. It runs with
9, 1000, 10,000 and 1,000,000 elements, in ``float64`` and ``float32``, and with complex numbers if it uses ``z``, ``Z`` or
``c``. After ``|`` stand the most elements that it gets, and ``~`` for results that are not unique, or random. The ratio
is time of sciers / time of SciPy, the slowest first; what differs from SciPy's result is listed apart and does not count.
A matrix has about ``n`` elements, not rows.
"""

import argparse
import math
import os
import time
import warnings

# The threads of OpenBLAS spin for a while after a call, and would take the processors from the next one, which is ours.
os.environ.setdefault("OPENBLAS_THREAD_TIMEOUT", "4")

import numers as nm
import numpy as np

SIZES = (9, 1000, 10_000, 1_000_000)

ONE = """erf erfc erfcx erfi dawsn ndtr log_ndtr expit log_expit gamma gammaln loggamma rgamma digamma psi zetac j0 j1 y0:y
y1:y i0 i1 i0e i1e k0:y k1:y k0e:y k1e:y erfinv:v erfcinv:u ndtri:u logit:u entr exprel ellipk:u ellipe:u ellipkm1:u exp1:y expi
cbrt exp2 exp10 expm1 log1p:y cosm1 sindg cosdg tandg cotdg round softplus kolmogorov:u kolmogi:u spence:y sici shichi
fresnel ber:y bei:y ker:y kei:y berp:y beip:y kerp:y keip:y airy airye itairy wofz itj0y0:y it2j0y0:y iti0k0:y it2i0k0:y
itstruve0:y it2struve0:y itmodstruve0:y wrightomega gammasgn zeta:w factorial:k ndtri_exp:-y modfresnelp:y modfresnelm:y
sinc diric:x,7 lambertw:y""".split()
SPECIAL = [
    *(f"{name}({arg or 'x'})" for name, _, arg in (f.partition(":") for f in ONE)),
    *(f"{f}(y, w)" for f in "beta betaln poch gammainc gammaincc zeta binom chdtr chdtrc stdtr xlogy xlog1py rel_entr kl_div "
      "boxcox huber agm pseudo_huber hyp0f1 pdtrc elliprc chndtrix_".split() if not f.endswith("_")),
    *(f"{f}(y, u)" for f in "gammaincinv gammainccinv chdtri stdtrit pdtri inv_boxcox boxcox1p inv_boxcox1p powm1 owens_t "
      "ellipkinc ellipeinc struve modstruve".split()),
    *(f"{f}(k, u)" for f in "expn eval_legendre eval_chebyt eval_chebyu eval_chebyc eval_chebys eval_sh_legendre "
      "eval_sh_chebyt eval_hermite eval_hermitenorm eval_laguerre polygamma smirnov pbdv".split()),
    *(f"{f}(k, y)" for f in "spherical_jn spherical_yn spherical_in spherical_kn pdtr".split()),
    *(f"{f}(w, y)" for f in "jv yv iv ive kv kve jve yve hankel1 hankel2 pbvv jvp".split()),
    *(f"{f}(y, w, u)" for f in "betainc betaincc betaincinv betainccinv fdtr fdtrc fdtri hyp1f1 hyperu voigt_profile gdtr gdtrc "
      "btdtria btdtrib chndtr nctdtr elliprd elliprf elliprg eval_gegenbauer eval_genlaguerre wright_bessel "
      "gdtria gdtrib gdtrix".split()),
    "jv(0, y)", "jv(2.5, y)", "jn(3, y)", "yn(3, y)", "kn(3, y)", "bdtr(k, 40, u)", "bdtrc(k, 40, u)", "bdtri(k, 40, u)",
    "nbdtr(k, 5, u)", "nbdtrc(k, 5, u)", "hyp2f1(y, w, y + 1.5, u)", "hyp2f1(0.5, 1.5, 2.5, v)", "elliprj(y, w, u, y)",
    "ellipj(x, u)", "eval_jacobi(k, w, y, u)", "ncfdtr(w, y, 2.0, y)", "lpmv(2, 5, u)", "legendre_p(5, v)", "sph_harm_y(5, 2, y, x)",
    "mathieu_a(2, y) | 1000", "mathieu_cem(2, y, x) | 1000", "comb(k, 3)", "perm(k, 3)", "tklmbda(u, w)", "pdtrik(u, y)",
    "ncfdtri(w, y, 2.0, u) | 1000", "nctdtrit(y, w, u) | 1000", "chndtrix(y, w, u) | 10000", "logsumexp(x)", "softmax(x)",
    "log_softmax(x)", "softmax(I, axis=0)", "softmax(I, axis=1)", "logsumexp(I, axis=0)", "logsumexp(I, axis=1)",
    "multigammaln(y + 5, 3)", "radian(x, 2.0, 3.0)", "besselpoly(u, 1.0, 1.0)", "stirling2(k, 3)", "erf(z)", "erfc(z)",
    "wofz(z)", "gamma(z)", "loggamma(z)", "digamma(z)", "jv(1.5, z)", "kv(1.5, z)", "iv(1.5, z)", "yv(1.5, z)", "exp1(z)", "expi(z)",
    "airy(z)", "hyp2f1(0.5, 1.5, 2.5, 0.3 * z)", "hyp1f1(0.5, 1.5, z)", "lambertw(z)", "xlogy(z, z)", "expm1(z)", "log1p(z)",
    "spence(z)", "roots_legendre(r)", "roots_hermite(r)", "roots_jacobi(r, 0.5, 1.5)", "roots_laguerre(r) | 1000",
]


TABLE = {
    "special": SPECIAL,
    "linalg": """inv(A); solve(A, b); solve(S, b, assume_a="pos"); solve(S, b, assume_a="sym"); solve_triangular(L, b, lower=True)
        det(A); lu(A); lu_factor(A); lu_solve(lu_factor(A), b); cholesky(S); cholesky(S, lower=True); cho_factor(S); cho_solve(cho_factor(S), b)
        qr(A) ~; qr(A, mode="economic") ~; qr(A, mode="r") ~; qr(A, pivoting=True) ~; rq(A) ~; svd(A) ~; svdvals(A); eig(A) ~; eigvals(A) ~
        eigh(S) ~; eigvalsh(S); lstsq(T, t); pinv(A); pinvh(S); norm(x); norm(A); norm(A, 1); norm(A, 2); norm(x, 1); norm(x, 3); expm(A)
        logm(S) | 10000; sqrtm(S) | 10000; funm(A, xp.exp) | 1000 ~; signm(S) | 10000; sinm(A) | 10000; cosm(A) | 10000; tanm(S / 100) | 10000
        schur(A) ~; hessenberg(A) ~; polar(A); ldl(S) ~; orth(A) ~; null_space(A[:-1]) ~; solve_banded((1, 1), B3, x); solveh_banded(U2, x)
        cholesky_banded(U2); eigh_tridiagonal(x, x[1:]) | 1000 ~; eigvalsh_tridiagonal(x, x[1:]) | 1000; eigvals_banded(U2) | 1000
        solve_toeplitz(d, x) | 10000; solve_circulant(d, x); toeplitz(b); circulant(b); hankel(b); hilbert(r); hadamard(2**int(math.log2(r)))
        block_diag(A, A); kron_ | 0; khatri_rao(A, A) | 10000; solve_sylvester(S, S, A) | 10000; solve_continuous_lyapunov(S, A) | 10000
        solve_discrete_lyapunov(S / 1000, A) | 1000; solve_continuous_are(A, A, S, S) | 1000 ~; bandwidth(A); issymmetric(S); ishermitian(S)
        matrix_balance(A) ~; companion(x[:r] + 9); dft(r); fractional_matrix_power(S, 0.5) | 1000; matmul_toeplitz(d, x); expm_frechet(S / 100, A) | 1000
        qz(A, A) | 10000 ~; ordqz(A, S) | 1000 ~; cosm(S / 100) | 1000; orthogonal_procrustes(A, S) ~; subspace_angles(T, T + 0.1); inv(Z); solve(Z, c)
        det(Z); lu_factor(Z); svdvals(Z); expm(Z) | 10000; norm(Z); norm(z); qr(Z) ~; pinv(Z); null_space(T.T) ~""",
    "linalg.blas": """ddot(x, x); sdot(x, x); dnrm2(x); snrm2(x); dasum(x); idamax(x); daxpy(O, O); dscal(-1.0, O); dcopy(x, y); dswap(O, O); drot(O, O, 0.6, 0.8)
        drotg(3.0, 4.0); dgemv(1.0, A, b); dger(1.0, b, b); dsymv(1.0, S, b); dtrsv(L, b, lower=1); dtrmv(L, b, lower=1); dgemm(1.0, A, A); dsymm(1.0, S, A)
        dsyrk(1.0, A); dsyr(1.0, b); dtrsm(1.0, L, A, lower=1); dtrmm(1.0, L, A, lower=1); dgbmv(r, r, 1, 1, 1.0, A[:3], b); dsbmv(1, 1.0, A[:2], b)
        zdotu(z, z); zdotc(z, z); zaxpy(1j * O, 1j * O); dznrm2(z); zscal(-1.0, 1j * O); zgemv(1.0, Z, c); zgemm(1.0, Z, Z); zherk(1.0, Z); get_blas_funcs("dot", (x,))""",
    "linalg.lapack": """dgetrf(A); dgetrs(*dgetrf(A)[:2], b); dgesv(A, b); dgetri(*dgetrf(A)[:2]); dpotrf(S); dpotrs(dpotrf(S)[0], b); dposv(S, b); dpotri(dpotrf(S)[0])
        dgeqrf(A) ~; dgesdd(A) ~; dgesvd(A) ~; dsyev(S) ~; dsyevd(S) ~; dsyevr(S) ~; dgeev(A) ~; dgees(lambda a, b: 0, A) ~; dgels(A, b); dgehrd(A) ~; dtrtrs(L, b, lower=1)
        dtrtri(L, lower=1); dgtsv(x[1:], x + 9, x[1:], x); dptsv(x + 9, u[1:], x); dgbtrf(xp.concatenate([A, A, A])[:4], 1, 1); dlange("1", A); dlamch("e"); dsytrf(S) ~; dgecon(A, 1.0)
        dlartg(3.0, 4.0); dgtsv(x[1:], x + 9, x[1:], x); zgetrf(Z); zgesv(Z, c); zgeev(Z) ~; get_lapack_funcs("getrf", (A,)); dgeqrf_lwork(5, 5); dstev(x, x[1:]) | 1000 ~""",
    "stats": """norm.pdf(x); norm.cdf(x); norm.sf(x); norm.ppf(u); norm.isf(u); norm.logpdf(x); norm.logcdf(x); norm.logsf(x); norm.cdf(x, 1.0, 2.0); norm.stats(x, 2.0); norm.mean(x, 2.0)
        norm.entropy(); norm(1.0, 2.0).cdf(x); norm.rvs(size=n, random_state=1) ~; norm.fit(x); expon.pdf(y); expon.cdf(y); expon.ppf(u); expon.fit(y); uniform.cdf(u); uniform.pdf(u); t.pdf(x, 5.0); t.cdf(x, 5.0); t.ppf(u, 5.0)
        t.sf(x, 5.0); gamma.pdf(y, 2.5); gamma.cdf(y, 2.5); gamma.ppf(u, 2.5); gamma.fit(y) ~; beta.pdf(u, 2.0, 3.0); beta.cdf(u, 2.0, 3.0); beta.ppf(u, 2.0, 3.0); chi2.pdf(y, 4.0); chi2.cdf(y, 4.0); chi2.sf(y, 4.0)
        chi2.ppf(u, 4.0); f.pdf(y, 4.0, 6.0); f.cdf(y, 4.0, 6.0); lognorm.pdf(y, 0.5); lognorm.cdf(y, 0.5); weibull_min.cdf(y, 1.5); weibull_min.pdf(y, 1.5); cauchy.cdf(x); logistic.cdf(x); laplace.cdf(x); pareto.cdf(w, 2.5); gumbel_r.pdf(x)
        invgamma.cdf(y, 2.5); genextreme.cdf(x, 0.2); vonmises.cdf(x, 2.0) | 10000; skewnorm.cdf(x, 2.0) | 10000; skewnorm.pdf(x, 2.0); triang.cdf(u, 0.3); rice.cdf(y, 1.5) | 10000; nct.cdf(x, 5.0, 1.0) | 10000; ncx2.cdf(y, 4.0, 1.0) | 10000; truncnorm.cdf(x, -1.0, 2.0); truncnorm.ppf(u, -1.0, 2.0)
        johnsonsu.cdf(x, 1.0, 2.0); genpareto.cdf(y, 0.2); maxwell.cdf(y); rayleigh.cdf(y); hypsecant.cdf(x); levy_stable.pdf(x, 1.5, 0.5) | 9; studentized_range.cdf(w, 3.0, 10.0) | 9; powerlaw.cdf(u, 2.0); invgauss.cdf(y, 1.0); erlang.cdf(y, 3)
        binom.pmf(k, 40, 0.3); binom.cdf(k, 40, 0.3); binom.ppf(u, 40, 0.3); poisson.pmf(k, 4.0); poisson.cdf(k, 4.0); poisson.ppf(u, 4.0); geom.pmf(k, 0.3); geom.cdf(k, 0.3); nbinom.pmf(k, 5, 0.3); nbinom.cdf(k, 5, 0.3); hypergeom.pmf(k, 60, 20, 30); hypergeom.cdf(k, 60, 20, 30); randint.cdf(k, 2, 20); bernoulli.pmf(k, 0.3); zipf.pmf(k, 2.5)
        multivariate_normal.pdf(P, xp.zeros(3), 2.0); multivariate_normal.logpdf(P, xp.zeros(3), xp.eye(3)); multivariate_normal.cdf(P[:1]) ~; dirichlet.pdf(xp.asarray([0.2, 0.3, 0.5]), [1.0, 2.0, 3.0]); multivariate_t.pdf(P, xp.zeros(3), xp.eye(3), 5.0)
        describe(x); skew(x); kurtosis(x); moment(x, 3); zscore(x); gmean(y); hmean(y); pmean(y, 3); sem(x); variation(y); iqr(x); mode(k); median_abs_deviation(x); entropy(u); trim_mean(x, 0.1); tmean(x); tstd(x); gstd(y); kstat(x); circmean(y); circstd(y); skew(I, axis=1); zscore(I, axis=1); gzscore(y)
        rankdata(x); rankdata(k); rankdata(x, "min"); percentileofscore(x, 0.5); scoreatpercentile(x, 30.0); quantile(x, 0.3); sigmaclip(x); boxcox(y); boxcox_llf(0.5, y); boxcox_normmax(y); yeojohnson(x); differential_entropy(x); cumfreq(x); relfreq(x); obrientransform(x, y); trimboth(x, 0.1) ~
        pearsonr(x, y); spearmanr(x, y); kendalltau(x, y); kendalltau(k, x); weightedtau(x, y); linregress(x, y); theilslopes(x, y) | 1000; siegelslopes(x, y) | 1000; pointbiserialr(x > 0, y); somersd(k, x) | 1000; chatterjeexi(x, y)
        ttest_1samp(x, 0.1); ttest_ind(x, y); ttest_ind(x, y, equal_var=False); ttest_rel(x, y); f_oneway(x, y, u); alexandergovern(x, y); kruskal(x, y, u); mannwhitneyu(x, y); wilcoxon(x, y); ranksums(x, y); friedmanchisquare(x, y, u); bartlett(x, y); levene(x, y); fligner(x, y); ansari(x, y); mood(x, y); brunnermunzel(x, y)
        normaltest(x); skewtest(x); kurtosistest(x); jarque_bera(x); shapiro(x) | 1000; anderson(x); ks_1samp(x, norm.cdf); ks_2samp(x, y); kstest(x, "norm"); cramervonmises(x, "norm"); cramervonmises_2samp(x, y) | 10000; epps_singleton_2samp(x, y); chisquare(y); power_divergence(y); chi2_contingency(xp.abs(I) + 1); fisher_exact(TWO); barnard_exact(TWO) | 9; boschloo_exact(TWO) | 9; binomtest(7, 20, 0.4)
        tukey_hsd(x, y, u); median_test(x, y); mood(x, y); combine_pvalues(u); false_discovery_control(u); page_trend_test(xp.abs(I)) | 1000; wasserstein_distance(x, y); energy_distance(x, y); ecdf(x).cdf.quantiles; binned_statistic(x, y); binned_statistic(x, y, "median"); binned_statistic_2d(x, y, u); gaussian_kde(x)(x[:100]); gaussian_kde(x)(x) | 1000
        poisson_means_test(12, 100, 20, 90); directional_stats(P); bootstrap((x,), xp.mean, n_resamples=100, vectorized=True) | 1000 ~; permutation_test((x, y), lambda a, b, axis: a.mean(axis) - b.mean(axis), n_resamples=100, vectorized=True) | 1000 ~; monte_carlo_test(x, lambda s: s, lambda a, axis: a.mean(axis), n_resamples=100) | 0
        qmc.discrepancy(U3) | 1000; qmc.Sobol(3, scramble=False).random(1 << int(math.log2(n))); qmc.Halton(3, scramble=False).random(n) | 10000; qmc.LatinHypercube(3, rng=1).random(n) ~; expectile(x, 0.3); lmoment(x); bayes_mvs(x); mstats.winsorize(x, 0.1) ~; quantile_test(x); sobol_indices | 0 ~; ppcc_max(x) | 1000; probplot(x); ortho_group.rvs(4, size=n // 9, random_state=1) | 1000 ~; wishart.rvs(5, xp.eye(3), size=n // 9, random_state=1) | 1000 ~; random_correlation.rvs([0.5, 0.8, 1.2, 1.5], random_state=1) ~""",
    "signal": """convolve(x, h); convolve(x, h, method="direct"); correlate(x, h); convolve2d(I, H); correlate2d(I, H); lfilter(ba[0], ba[1], x); lfilter(h, 1.0, x); lfilter(ba[0], ba[1], I, axis=0); sosfilt(sos, x); filtfilt(ba[0], ba[1], xx); sosfiltfilt(sos, xx); lfilter_zi(*ba)
        savgol_filter(xx, 7, 2); savgol_coeffs(7, 2); medfilt(x, 5); medfilt2d(I, 3); wiener(x, 5); order_filter(x, xp.ones(5), 2); detrend(x); detrend(x, type="constant"); decimate(xx, 2); resample_poly(x, 3, 2); upfirdn(h, x, 3, 2); find_peaks(x); find_peaks(x, prominence=0.5, width=1); argrelextrema(x, xp.greater); argrelmax(x); peak_prominences(x, argrelmax(x)[0]); find_peaks_cwt(x, [1, 2, 3]) | 1000
        butter(4, 0.3); butter(4, 0.3, output="sos"); cheby1(4, 1, 0.3); cheby2(4, 40, 0.3); ellip(4, 1, 40, 0.3); bessel(4, 0.3); iirnotch(0.3, 30); buttord(0.2, 0.3, 3, 40); firwin(65, 0.3); firwin2(65, [0, 0.5, 1], [1, 1, 0]); firls(65, [0, 0.3, 0.4, 1], [1, 1, 0, 0]); remez(65, [0, 0.1, 0.2, 0.5], [1, 0]); freqz(*ba); freqz_sos(sos) ; group_delay(ba); minimum_phase(h) ~
        tf2zpk(*ba) ~; zpk2tf(*butter(4, 0.3, output="zpk")); tf2sos(*ba) ~; sos2tf(sos); tf2ss(*ba); cont2discrete(tf2ss([1.0], [1.0, 2.0, 3.0]), 0.1); step(([1.0], [1.0, 2.0, 3.0])); impulse(([1.0], [1.0, 2.0, 3.0])); lsim(([1.0], [1.0, 2.0, 3.0]), x, ti) ; bode(([1.0], [1.0, 2.0, 3.0])); residue(*ba) ~
        periodogram(x); welch(xx); csd(xx, xx); coherence(xx, xx); spectrogram(xx); lombscargle(s, x, w[:100]); get_window("hann", n); windows.kaiser(n, 5.0); windows.hamming(n); windows.dpss(n, 3) | 1000 ~; windows.gaussian(n, 3.0); windows.tukey(n); chirp(s, 1.0, 5.0, 10.0); square(x); sawtooth(x); gausspulse(x); unit_impulse(n); max_len_seq(5); deconvolve(x + 9, h + 9) | 9 ~; cspline1d(x); qspline1d(x); cspline1d_eval(x, u * 5); gauss_spline(x, 3); sepfir2d(I, h, h) ; czt(x); symiirorder1(x, 0.5, 0.1); vectorstrength(s, 1.0); whittaker_henderson(x); wiener(I, 3); hilbert(x); fftconvolve(x, x); oaconvolve(x, h); resample(x, n // 2 + 1); choose_conv_method(x, h) ~; windows.blackman(n); windows.chebwin(n, 100) | 1000; correlation_lags(n, 5); invres([1.0, 2.0], [-1.0, -2.0], []); unique_roots([1.0, 1.0, 2.0]); place_poles(PA, PB, [-1.0, -2.0]) ~""",
    "ndimage": """gaussian_filter(I, 1.5); gaussian_filter1d(x, 1.5); uniform_filter(I, 5); uniform_filter1d(x, 5); convolve(I, H); correlate(I, H); convolve1d(x, h); correlate1d(I, h, axis=0); correlate1d(I, h, axis=1); sobel(I); prewitt(I); laplace(I); gaussian_laplace(I, 1.5); gaussian_gradient_magnitude(I, 1.5)
        median_filter(I, 3); median_filter(I, 5); median_filter(x, 5); percentile_filter(I, 30, 3); rank_filter(I, 2, 3); minimum_filter(I, 5); maximum_filter(I, 5); maximum_filter1d(x, 5); minimum_filter1d(I, 5, axis=0); maximum_filter(I, footprint=CROSS); generic_filter(I, lambda a: a.max(), 3) | 1000; generic_filter1d(I, lambda i, o: None, 3) | 0
        grey_dilation(I, 3); grey_erosion(I, 3); grey_opening(I, 3); grey_closing(I, 3); grey_dilation(I, footprint=CROSS); grey_dilation(I, structure=H); morphological_gradient(I, 3); morphological_laplace(I, 3); white_tophat(I, 3); black_tophat(I, 3); binary_erosion(M); binary_dilation(M); binary_opening(M); binary_closing(M); binary_fill_holes(M); binary_propagation(M & M.T, mask=M); binary_hit_or_miss(M); binary_dilation(M, iterations=5)
        zoom(I, 1.5); zoom(I, 1.5, order=1); zoom(I, 1.5, order=0); zoom(x, 2.0); rotate(I, 30.0); rotate(I, 30.0, reshape=False, order=1); shift(I, 1.5); shift(I, 1.5, order=1); shift(x, 1.5); affine_transform(I, R2); affine_transform(I, R2, order=1); map_coordinates(I, CO); map_coordinates(I, CO, order=1); geometric_transform(I, lambda c: c) | 1000; spline_filter(I); spline_filter1d(x)
        label(M); find_objects(LB); sum_labels(I, LB, LI); mean(I, LB, LI); variance(I, LB, LI); standard_deviation(I); maximum(I, LB, LI); minimum(I, LB, LI); median(I, LB, LI); extrema(I, LB, LI); center_of_mass(I, LB, LI); maximum_position(I, LB, LI); histogram(I, -3.0, 3.0, 10); sum(I); mean(I); value_indices(LB) ; labeled_comprehension(I, LB, LI, xp.mean, xp.float64, 0.0) | 1000; watershed_ift(I8, MK)
        distance_transform_edt(M); distance_transform_cdt(M); distance_transform_bf(M) | 1000; fourier_gaussian(Z, 1.5); fourier_uniform(Z, 1.5); fourier_shift(Z, 1.5); fourier_ellipsoid(Z, 1.5); generate_binary_structure(2, 1); iterate_structure(CROSS, 3); gaussian_filter(Z, 1.5); shift(Z, 1.5); convolve(Z, H)""",
    "interpolate": """CubicSpline(s, x); CubicSpline(s, x)(q); PchipInterpolator(s, x); PchipInterpolator(s, x)(q); Akima1DInterpolator(s, x); Akima1DInterpolator(s, x)(q); make_interp_spline(s, x); make_interp_spline(s, x)(q); make_interp_spline(s, x, k=5)(q); make_lsq_spline(s, x, xp.concatenate([s[:1]] * 4 + [s[n // 2:n // 2 + 1]] + [s[-1:]] * 4)); make_smoothing_spline(s, x, lam=1.0); make_splrep(s, x, s=n)(q) | 10000
        interp1d(s, x)(q); interp1d(s, x, kind="cubic")(q); interp1d(s, x, kind="nearest")(q); splrep(s, x); splev(q, splrep(s, x)); splrep(s, x, s=n) | 10000; splint(0.2, 0.8, splrep(s, x)); splder(splrep(s, x)) ; sproot(splrep(s, x)); spalde(0.5, splrep(s, x)); insert(0.5, splrep(s, x)); splprep([s, x], s=0) | 10000; UnivariateSpline(s, x, s=n)(q) | 10000; InterpolatedUnivariateSpline(s, x)(q); LSQUnivariateSpline(s, x, [0.5])(q)
        BarycentricInterpolator(s, x)(q) | 9; KroghInterpolator(s[:9], x[:9])(q); pchip_interpolate(s, x, q); RegularGridInterpolator((g, g), I)(Q); RegularGridInterpolator((g, g), I, method="nearest")(Q); RegularGridInterpolator((g, g), I, method="cubic")(Q) | 10000; RectBivariateSpline(g, g, I); RectBivariateSpline(g, g, I).ev(Q[:, 0], Q[:, 1]) ; RectBivariateSpline(g, g, I)(g, g); SmoothBivariateSpline(u, v, x, s=9.0 * n) | 10000 ~; bisplrep(u, v, x, s=9.0 * n) | 9 ~; interpn((g, g), I, Q)
        griddata(Q, x[:len(Q)], Q[:9] * 0.5 + 0.2) | 10000 ~; LinearNDInterpolator(Q, x[:len(Q)]) | 10000 ~; NearestNDInterpolator(Q, x[:len(Q)])(Q); CloughTocher2DInterpolator(Q, x[:len(Q)]) | 1000 ~; RBFInterpolator(Q, x[:len(Q)])(Q) | 1000 ; Rbf(s, x)(q) | 1000 ~; PPoly(CubicSpline(s, x).c, s)(q); PPoly(CubicSpline(s, x).c, s).antiderivative()(q); BSpline(splrep(s, x)[0], splrep(s, x)[1], 3)(q); AAA(s, xp.exp(s)) | 1000 ~; CubicHermiteSpline(s, x, x)(q); CubicSpline(s, x).roots(); FloaterHormannInterpolator(s, x)(q) | 1000""",
    "integrate": """trapezoid(x); trapezoid(x, s); trapezoid(I, axis=0); simpson(x, x=s); simpson(x); cumulative_trapezoid(x, s); cumulative_simpson(x, x=s); romb(x[:2**int(math.log2(n - 1)) + 1]); quad(math.exp, 0.0, 1.0); quad(math.exp, 0.0, math.inf) | 0; quad(lambda a: math.exp(-a * a), -math.inf, math.inf); dblquad(lambda a, b: a * b, 0.0, 1.0, 0.0, 1.0); fixed_quad(xp.exp, 0.0, 1.0)
        solve_ivp(lambda t, a: -a, (0.0, 5.0), x[:100]).y; solve_ivp(lambda t, a: -a, (0.0, 5.0), x[:100], method="DOP853").y; solve_ivp(lambda t, a: -a, (0.0, 5.0), x[:9], method="Radau").y; solve_ivp(lambda t, a: -a, (0.0, 5.0), x[:9], method="BDF").y; solve_ivp(lambda t, a: -a, (0.0, 5.0), x[:9], method="LSODA").y ~; odeint(lambda a, t: -a, x[:9], xp.linspace(0.0, 5.0, 50)); quad_vec(lambda a: a * x, 0.0, 1.0)[0]
        solve_bvp(lambda a, b: xp.vstack([b[1], -b[0]]), lambda a, b: xp.asarray([a[0], b[0] - 1.0]), xp.linspace(0.0, 1.0, 9), xp.zeros((2, 9))).y; tanhsinh(xp.exp, 0.0, u).integral; nsum(lambda k: 1 / k**2, 1.0, xp.inf).sum; cubature(lambda a: xp.exp(a[:, 0]), [0.0, 0.0], [1.0, 1.0]).estimate; newton_cotes(5); lebedev_rule(5)""",
    "optimize": """minimize(rosen, x0).x ~; minimize(rosen, x0, method="Nelder-Mead", options=dict(maxiter=500)).x ~; minimize(rosen, x0, method="L-BFGS-B").x ~; minimize(rosen, x0, method="Powell").x ~; minimize(rosen, x0, method="CG").x ~; minimize(rosen, x0, method="SLSQP").x ~; minimize(rosen, x0, method="BFGS", jac=rosen_der).x ~; minimize(rosen, x0, method="Newton-CG", jac=rosen_der, hess=rosen_hess).x ~; minimize(rosen, x0, method="trust-exact", jac=rosen_der, hess=rosen_hess).x ~; minimize(rosen, x0, method="COBYLA").x ~; minimize(rosen, x0, method="TNC").x ~; minimize(rosen, x0, method="trust-constr").x ~
        minimize_scalar(lambda a: (a - 2)**2).x; brentq(lambda a: a**3 - 1, 0.0, 3.0); bisect(lambda a: a**3 - 1, 0.0, 3.0); newton(lambda a: a**3 - 2, 1.0); newton(lambda a: a**3 - y, w); ridder(lambda a: a**3 - 1.5, 0.0, 3.0); root(lambda a: a**3 - 2, x0).x; fsolve(lambda a: a**3 - 2, x0); root_scalar(lambda a: a**3 - 1.5, bracket=(0.0, 3.0)).root; toms748(lambda a: a**3 - 1.5, 0.0, 3.0); fixed_point(xp.cos, 0.5)
        curve_fit(lambda a, b, c: b * xp.exp(-c * a), u, 2 * xp.exp(-u) + 0.01 * x)[0]; least_squares(lambda a: a[0] * xp.exp(-a[1] * u) - xp.exp(-u), [2.0, 2.0]).x; leastsq(lambda a: a[0] * xp.exp(-a[1] * u) - xp.exp(-u), [2.0, 2.0])[0]; nnls(T, t)[0]; lsq_linear(T, t).x; lsq_linear(T, t, (0.0, 1.0)).x ~; linear_sum_assignment(I); linprog(-xp.ones(3), xp.asarray([[1.0, 2.0, 1.0], [3.0, 1.0, 2.0]]), [4.0, 5.0]).fun; milp(-xp.ones(3), integrality=1, bounds=Bounds(0, 4)).fun
        rosen(x); rosen_der(x); rosen_hess(b); rosen_hess_prod(x, x); approx_fprime(x[:50], rosen) ~; isotonic_regression(x).x; differential_evolution(rosen, [(-2, 2)] * 2, seed=1, maxiter=20).x | 9 ~; dual_annealing(rosen, [(-2, 2)] * 2, seed=1, maxiter=50).x | 9 ~; shgo(rosen, [(-2, 2)] * 2).x | 9 ~; direct(rosen, [(-2.0, 2.1)] * 2).x | 9 ~; brute(rosen, [(-2, 2)] * 2) | 9 ~; golden(lambda a: (a - 2)**2); elementwise.find_root(lambda a, c: a**3 - c, (0 * y, 0 * y + 3), args=(y,)).x; quadratic_assignment(S, S).fun | 1000 ~; linear_sum_assignment(T)""",
    "spatial": """cKDTree(P); cKDTree(P).query(P); cKDTree(P).query(P, k=5); cKDTree(P).query_ball_point(P, 0.2) | 10000 ~; cKDTree(P).query_pairs(0.1) | 10000 ~; cKDTree(P).count_neighbors(cKDTree(P), 0.2); KDTree(P).query(P); cKDTree(P).sparse_distance_matrix(cKDTree(P), 0.1) | 10000 ~; ConvexHull(P[:, :2] + 0).volume; ConvexHull(P + 0).volume; Delaunay(Q) | 10000 ~; Voronoi(Q) | 10000 ~; Delaunay(P) | 1000 ~; geometric_slerp([1.0, 0.0], [0.0, 1.0], u); procrustes(T, T * 2 + 0.1 * T**2)
        transform.Rotation.from_quat(P4).as_matrix(); transform.Rotation.from_quat(P4).apply(P4[:, :3]); transform.Rotation.from_euler("xyz", P).as_quat(); transform.Rotation.from_rotvec(P).as_euler("xyz"); (transform.Rotation.from_quat(P4) * transform.Rotation.from_quat(P4)).as_quat(); transform.Rotation.from_matrix(transform.Rotation.from_quat(P4).as_matrix()).as_quat() ~""",
    "spatial.distance": """pdist(P) | 10000; pdist(I) | 10000; cdist(P, P) | 10000; cdist(I, I) | 10000; cdist(I, I, "cosine") | 10000; cdist(I, I, "cityblock") | 10000; cdist(I, I, "correlation") | 10000; cdist(I, I, "sqeuclidean") | 10000; cdist(I, I, "chebyshev") | 10000; cdist(I, I, "minkowski", p=3) | 10000; cdist(I, I, "jensenshannon") | 0; cdist(M, M, "jaccard") | 10000; cdist(M, M, "hamming") | 10000; cdist(I, I, "canberra") | 10000; cdist(I, I, "braycurtis") | 10000; cdist(I, I, "seuclidean") | 10000; cdist(I, I, "mahalanobis", VI=S) | 10000
        squareform(pdist(P)) | 10000; euclidean(x, y); sqeuclidean(x, y); cosine(x, y); cityblock(x, y); correlation(x, y); chebyshev(x, y); minkowski(x, y, 3); canberra(x, y); braycurtis(x, y); hamming(x, y); jaccard(x > 0, y > 5); jensenshannon(u, y); seuclidean(x, y, w); mahalanobis(b, b * 2, S); dice(x > 0, y > 5); rogerstanimoto(x > 0, y > 5); directed_hausdorff(P, P + 0.1); is_valid_dm(S)""",
    "cluster": """vq.kmeans(P, P[:3]); vq.kmeans2(P, P[:3] + 0, minit="matrix"); vq.vq(P, P[:5]); vq.vq(I, I[:3]); vq.whiten(P); hierarchy.linkage(P, "single") | 1000; hierarchy.linkage(P, "average") | 10000; hierarchy.linkage(P, "ward") | 10000; hierarchy.linkage(P, "centroid") | 1000; hierarchy.linkage(P, "complete") | 1000; hierarchy.fcluster(hierarchy.linkage(P, "ward"), 1.0) | 1000; hierarchy.cophenet(hierarchy.linkage(P, "ward")) | 1000; hierarchy.leaves_list(hierarchy.linkage(P, "ward")) | 1000; hierarchy.inconsistent(hierarchy.linkage(P, "ward")) | 1000; hierarchy.cut_tree(hierarchy.linkage(P, "ward"), 3) | 1000; hierarchy.dendrogram(hierarchy.linkage(P, "ward"), no_plot=True) | 1000 ~; hierarchy.optimal_leaf_ordering(hierarchy.linkage(P, "ward"), P) | 1000""",
    "sparse": """csr_array(D) ; csc_array(D); coo_array(D); bsr_array(D); dia_array(D) | 10000; C @ d1; C.T @ d1; C @ C; C + C; C * C; C * 2.0; C.T; C.tocsc(); C.tocoo(); C.toarray() | 1000; C.sum(); C.sum(axis=0); C.sum(axis=1); C.max(axis=1); C.diagonal(); C[:5]; C[:, :5]; C[xp.arange(3)]; C[1, 2]; C.multiply(C.T); C @ xp.stack([d1, d1], axis=1); abs(C); C.power(2); C.tolil() | 10000; C.todok() | 10000; C.tobsr(); C.todia() | 1000; csr_array((cd, (ci, cj)), shape=C.shape) ; eye_array(n); diags_array([x, x[1:]], offsets=[0, 1]); kron(C, eye_array(3)); hstack([C, C]); vstack([C, C]); block_diag([C, C]); tril(C); triu(C); find(C); random_array((n, n), density=1 / n, rng=1) ~; block_array([[C, None], [None, C]]); C > 0.5; C.max(); C.mean(axis=0); C.astype(xp.float32); C.copy(); C.count_nonzero(); C.nonzero(); C.eliminate_zeros(); C.sort_indices()""",
    "sparse.linalg": """spsolve(K, x); splu(K).solve(x); splu(K); factorized(K)(x); spilu(K); spsolve_triangular(KL, x); cg(K, x)[0]; gmres(K, x)[0]; bicgstab(K, x)[0]; minres(K, x)[0]; lsqr(K, x)[0]; lsmr(K, x)[0]; eigsh(K, 3)[0] | 10000; eigs(K, 3)[0] | 10000 ~; svds(K, 3)[1] | 10000; norm(K); expm(K) | 1000; expm_multiply(K, x) | 10000; inv(K) | 1000; onenormest(K) | 10000; aslinearoperator(K) @ x; lobpcg(K, x[:, None])[0] | 0 ~; LaplacianNd((r, r)).tosparse()""",
    "sparse.csgraph": """shortest_path(G) | 1000; dijkstra(G, indices=0); dijkstra(G) | 1000; bellman_ford(G, indices=0) | 10000; johnson(G) | 1000; floyd_warshall(G) | 1000; connected_components(G); minimum_spanning_tree(G) ~; breadth_first_order(G, 0) ~; depth_first_order(G, 0) ~; laplacian(G); reverse_cuthill_mckee(G) ~; maximum_bipartite_matching(G) ~; min_weight_full_bipartite_matching(G + eye) | 0; structural_rank(G); maximum_flow(GI, 0, 1).flow_value; csgraph_from_dense(D) | 10000; breadth_first_tree(G, 0) ~""",
    "fft": """fft(x); fft(z); ifft(z); rfft(x); irfft(z); fft2(I); rfft2(I); fftn(I); dct(x); dst(x); idct(x); dctn(I); dct(x, type=1); dct(x, type=4); hfft(z); fht(y, 0.1, 0.5); ifht(y, 0.1, 0.5); fftfreq(n); rfftfreq(n); fftshift(x); ifftshift(x); next_fast_len(n + 2); prev_fast_len(n + 2); fft(I, axis=0); fhtoffset(0.1, 0.5)""",
    "fftpack": """fft(x); rfft(x); irfft(x); dct(x); diff(x); hilbert(x); tilbert(x, 1.0); shift(x, 0.5); convolve_ | 0; next_fast_len(n + 2)""",
    "constants": """convert_temperature(x, "C", "K"); lambda2nu(y); nu2lambda(y); value("electron mass"); find("mass")""",
    "differentiate": """derivative(xp.exp, u).df; derivative(xp.sin, u).df; jacobian(lambda a: xp.sin(a), u).df | 9; hessian(rosen_, u[:3]).ddf | 0""",
}


def inputs(xp, n, dtype):
    """The variables of the calls. Random ones are the same for both libraries."""
    rng = np.random.default_rng(n)
    r = max(3, round(math.sqrt(n)))
    k = rng.integers(0, 21, n)
    A = rng.standard_normal((r, r)) + 4 * math.sqrt(r) * np.eye(r)
    S = A @ A.T / r
    I = rng.standard_normal((r, r))
    M = rng.uniform(size=(r, r)) < 0.6
    T = rng.standard_normal((3 * r, max(2, r // 3))) + 0.1
    P = rng.uniform(size=(max(6, n // 3), 3))
    values = dict(
        x=rng.standard_normal(n) * 2, y=rng.uniform(0.1, 10, n), u=rng.uniform(0.001, 0.999, n), v=rng.uniform(-0.99, 0.99, n),
        w=rng.uniform(1.1, 5, n), s=np.sort(rng.uniform(size=n)) + np.arange(n) * 1e-3, A=A, S=S, L=np.tril(A), I=I, T=T,
        b=rng.standard_normal(r), t=rng.standard_normal(len(T)), P=P, U3=P, P4=rng.standard_normal((max(6, n // 4), 4)),
        Q=rng.uniform(0.0, 1.0, (max(6, n // 2), 2)), g=np.linspace(0, 1, r), H=rng.uniform(0.1, 1, (3, 3)),
        h=rng.uniform(0.1, 1, 5), d=np.concatenate([[9.0], 0.5 ** np.arange(1, n)]), R2=np.array([[0.9, 0.2], [-0.2, 0.9]]),
        CO=rng.uniform(0, r - 1, (2, n)), B3=np.stack([np.ones(n), np.full(n, 5.0), np.ones(n)]), PA=np.array([[0.0, 1], [2, 3]]),
        U2=np.stack([np.ones(n), np.full(n, 5.0)]), D=np.where(rng.uniform(size=(r, r)) < 0.05, I, 0.0), x0=np.full(4, 1.3),
        PB=np.array([[0.0], [1]]), xx=rng.standard_normal(max(n, 300)), ti=np.arange(n) * 0.1, d1=rng.standard_normal(n), O=np.zeros(n),
        cd=rng.uniform(size=3 * n))
    single = dtype == "float32"
    values = {name: a.astype(np.float32) if single else a for name, a in values.items()}
    wide = np.complex64 if single else np.complex128
    values |= dict(z=(rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(wide), k=k, M=M,
                   Z=(A + 1j * I).astype(wide), c=(rng.standard_normal(r) + 1j).astype(wide), I8=(M * 100).astype(np.uint8),
                   MK=np.where(I > 1.5, 1, 0) - (I < -1.5), LI=np.arange(1, 5), TWO=np.array([[7, 2], [3, 9]]),
                   LB=rng.integers(0, 5, (r, r)), CROSS=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool),
                   ci=rng.integers(0, n, 3 * n), cj=rng.integers(0, n, 3 * n))
    values = {name: xp.asarray(a) for name, a in values.items()}
    values["q"] = values["u"] * (values["s"][-1] - values["s"][0]) + values["s"][0]
    return values | dict(n=n, r=r, xp=xp, math=math)


def lazily(package, xp, v):
    """Variables that functions of the package itself make: filters, sparse matrices and graphs."""
    def sparse():
        m = package("sparse").csr_array
        n, eye = v["n"], package("sparse").eye_array
        C = m((v["cd"], (v["ci"], v["cj"])), shape=(n, n))
        K = package("sparse").diags_array([v["x"] * 0 + 4, v["x"][1:] * 0 - 1, v["x"][1:] * 0 - 1], offsets=[0, 1, -1])
        return dict(C=C, K=K.tocsc(), KL=package("sparse").tril(K).tocsr(), G=C, eye=eye(n),
                    GI=m((v["ci"] % 7 + 1, (v["ci"], v["cj"])), shape=(n, n)))
    signal = package("signal")
    return dict(ba=signal.butter(4, 0.3), sos=signal.butter(4, 0.3, output="sos")), sparse


def leaves(value):
    """The numbers in a result, as arrays of NumPy."""
    if value is None or isinstance(value, str) or callable(value) and not hasattr(value, "shape"):
        return []
    if hasattr(value, "tocoo"):
        return [np.asarray(value.toarray())] if math.prod(value.shape) < 1e8 else [np.asarray(value.sum())]
    if hasattr(value, "_asdict"):
        value = tuple(value)
    if isinstance(value, dict):
        value = [value[key] for key in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return [leaf for item in value for leaf in leaves(item)]
    try:
        a = np.asarray(value)
    except Exception:
        return []
    return [a] if a.dtype.kind in "biufc" else []


def same(a, b, dtype):
    a, b = leaves(a), leaves(b)
    if len(a) != len(b):
        return False
    tolerance = 2e-2 if dtype == "float32" else 1e-5
    for p, q in zip(a, b):
        if p.shape != q.shape:
            return False
        finite = np.abs(q[np.isfinite(q)]) if q.dtype.kind in "fc" else np.abs(q.astype(float))
        scale = float(finite.max()) if finite.size else 0.0
        if not np.allclose(p, q, tolerance, tolerance * min(scale, 1e300), equal_nan=True):
            return False
    return True


def clock(f, seconds):
    """The least time of a call, over about that many seconds, and the first result."""
    start = time.perf_counter()
    result = f()
    first = time.perf_counter() - start
    number = max(1, int(seconds / 5 / max(first, 1e-7)))
    best, spent, rounds = first, 0.0, 0
    while rounds < 2 or spent < seconds and rounds < 50:
        if first > seconds and rounds:
            break
        start = time.perf_counter()
        for _ in range(number):
            f()
        total = time.perf_counter() - start
        best, spent, rounds = min(best, total / number), spent + total, rounds + 1
    return best, result


def measure(module, calls, sizes, seconds, wanted):
    import importlib

    def package(root):
        return lambda name: importlib.import_module(f"{root}.{name}")

    rows, wrong = [], []
    slow = {}
    for n in sizes:
        for dtype in ("float64", "float32"):
            sides = []
            for root, xp in (("sciers", nm), ("scipy", np)):
                scope = inputs(xp, n, dtype)
                more, sparse = lazily(package(root), xp, scope)
                scope |= more
                if module.startswith("sparse"):
                    scope |= sparse()
                m = package(root)(module)
                sides.append(({name: getattr(m, name) for name in dir(m) if not name.startswith("_")}, scope))
            for call in calls:
                code, _, limit = call.partition("|")
                loose = "~" in call
                code, limit = code.replace("~", "").strip(), int(limit.replace("~", "").strip() or 10**9)
                if n > limit or wanted and wanted not in code or slow.get((code, dtype), 0) > 0.3:
                    continue
                if dtype == "float32" and module.startswith("linalg.") and code[:1] in "dz":
                    code = ({"d": "s", "z": "c"}[code[:1]] + code[1:]).replace("sznrm2", "scnrm2")
                times = []
                functions = []
                try:
                    # Names of the module go before the variables, but for those that are both.
                    for names, scope in sides:
                        clash = {"t": "stats", "f": "stats"}
                        space = names | {k: v for k, v in scope.items() if clash.get(k) != module} | {"math": math}
                        f = eval(f"lambda: ({code})", space)
                        functions.append(f)
                        times.append(clock(f, seconds))
                    (ours, a), (theirs, b) = times
                    if ours > 1.5 * theirs:  # Once more, as something else may have run.
                        again = [clock(f, seconds)[0] for f in functions]
                        ours, theirs = min((ours, theirs), again, key=lambda t: t[0] / t[1])
                    slow[code, dtype] = max(ours, theirs) * (100 if n == 10_000 else 10)
                    if loose or same(a, b, dtype):
                        rows.append((ours / theirs, ours, theirs, n, dtype, code))
                    else:
                        wrong.append((n, dtype, code, "another result"))
                except Exception as e:
                    wrong.append((n, dtype, code, f"{('sciers', 'SciPy')[len(times)]}: {type(e).__name__}: {str(e)[:90]}"))
    return sorted(rows, reverse=True), wrong


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("modules", nargs="*", metavar="module", help=", ".join(TABLE))
    parser.add_argument("-n", default=",".join(map(str, SIZES)), help="numbers of elements")
    parser.add_argument("-f", default="", help="only calls with this text")
    parser.add_argument("-s", type=float, default=0.005, help="seconds for each time")
    options = parser.parse_args()
    warnings.simplefilter("ignore")
    np.seterr(all="ignore")
    for module in options.modules or TABLE:
        calls = TABLE[module]
        if isinstance(calls, str):
            calls = [call.strip() for line in calls.splitlines() for call in line.split(";") if call.strip()]
        start = time.perf_counter()
        rows, wrong = measure(module, calls, [int(n) for n in options.n.split(",")], options.s, options.f)
        print(f"\n== {module}: {len(rows)} times, {sum(r[0] > 1.5 for r in rows)} over 1.5, "
              f"{time.perf_counter() - start:.0f} s")
        print(f"{'ratio':>7} {'sciers us':>11} {'SciPy us':>11} {'n':>8} dtype    call")
        for ratio, ours, theirs, n, dtype, code in rows:
            print(f"{ratio:7.2f} {ours * 1e6:11.1f} {theirs * 1e6:11.1f} {n:8} {dtype}  {code}")
        for n, dtype, code, why in wrong:
            print(f"DIFFERS {n:8} {dtype}  {code}: {why}")


if __name__ == "__main__":
    main()
