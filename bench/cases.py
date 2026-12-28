"""What bench/readme.py times: the public functions sciers shares with SciPy, as calls on the same data.

A case is a call written as text, such as ``linalg.solve(A, b)``: ``linalg`` is ``scipy.linalg`` or ``sciers.linalg``, and
``A`` and ``b`` are variables that ``variables()`` makes with about ``n`` elements. The calls come from ``TABLE`` of
bench/scipy_speed.py and from ``MORE`` below. sciers gets ``numers.asarray`` of each NumPy array, a view of the same
memory, so both libraries read the same bytes; ``xp`` in a call is ``numpy`` or ``numers``. After ``|`` stand the most
elements that a call gets. ``CHECKS`` says how a result is compared where a plain comparison would be wrong, and
``coverage()`` lists every shared name that is neither timed nor skipped for a reason.
"""

import importlib
import inspect
import io
import math
import re
import tokenize
from collections.abc import Callable
from dataclasses import dataclass

import numpy
import scipy_speed

N = [100, 1_000, 10_000, 100_000, 1_000_000]  # elements; for matrices sides of 10, 32, 100, 316 and 1000
ONCE = [1]  # calls whose work does not depend on n


@dataclass
class Case:
    name: str
    group: str  # the module
    sizes: list
    matrix: bool  # its main input is a matrix of about n elements
    names: tuple  # the variables that it uses
    check: Callable | str = "close"  # how bench/readme.py compares the result with SciPy's, see check() there
    note: str = ""


# ---------------------------------------------------------------- calls that bench/scipy_speed.py does not have
MORE = {
    "special": """bdtrik(u, 40, 0.3); bdtrin(5, u, 0.3); chdtriv(u, y); chndtridf(y, u, w) | 10000; chndtrinc(y, w, u) | 10000
        eval_sh_chebyu(k, u); eval_sh_jacobi(k, 3.0, 2.0, u); fdtridfd(w, u, y) | 10000; nbdtri(k, 5, u); nbdtrik(u, 5, 0.3); nbdtrin(5, u, 0.3)
        ncfdtridfd(w, u, 2.0, y) | 1000; ncfdtridfn(w, u, 2.0, y) | 1000; ncfdtrinc(w, y, u, y) | 1000; nctdtridf(w, u, y) | 1000; nctdtrinc(w, u, y) | 1000
        nrdtrimn(u, 1.0, x); nrdtrisd(0.0, u, y); smirnovi(5, u); stdtridf(u, y) | 10000; hankel1e(w, y); hankel2e(w, y); kelvin(y); log_wright_bessel(y, w, u)
        mathieu_b(2, y) | 1000; mathieu_sem(2, y, x) | 1000; mathieu_modcem1(2, u, u) | 1000; mathieu_modcem2(2, u, u) | 1000; mathieu_modsem1(2, u, u) | 1000
        mathieu_modsem2(2, u, u) | 1000; obl_ang1(1, 2, 1.0, u) | 1000; obl_rad1(1, 2, 1.0, u) | 1000; obl_rad2(1, 2, 1.0, u) | 1000; obl_cv(1, 2, u) | 1000
        pro_ang1(1, 2, 1.0, u) | 1000; pro_rad1(1, 2, 1.0, w) | 1000; pro_rad2(1, 2, 1.0, w) | 1000; pro_cv(1, 2, u) | 1000; pbwa(u, u)
        h1vp(1, y); h2vp(1, y); ivp(1, y); kvp(1, y); yvp(1, y); jn_zeros(0, 20); jnp_zeros(0, 20); yn_zeros(0, 20); ynp_zeros(0, 20); jnjnp_zeros(20); ai_zeros(20); bi_zeros(20)
        y0_zeros(20); y1_zeros(20); y1p_zeros(20); erf_zeros(20); fresnel_zeros(20); fresnelc_zeros(20); fresnels_zeros(20); ber_zeros(20); kelvin_zeros(5); euler(20)
        factorial2(k); factorialk(k, 3); assoc_laguerre(u, 5, 1.5); legendre(5)(x); chebyt(5)(x); chebyu(5)(x); hermite(5)(x); laguerre(5)(x); jacobi(5, 0.5, 1.5)(x); gegenbauer(5, 1.5)(x)
        roots_chebyt(r); roots_chebyu(r); roots_hermitenorm(r); roots_gegenbauer(r, 1.5); roots_genlaguerre(r, 1.5) | 1000; roots_sh_legendre(r); roots_sh_jacobi(r, 2.5, 1.5)
        assoc_legendre_p(3, 2, v); assoc_legendre_p_all(5, 3, v); legendre_p_all(5, v); sph_harm_y_all(3, 2, y, x); sph_legendre_p(3, 2, y); sph_legendre_p_all(5, 3, y)
        ellip_harm(5.0, 8.0, 2, 1, w); ellip_harm_2(5.0, 8.0, 2, 1, 10.0); ellip_normal(5.0, 8.0, 2, 1); lqmn(2, 3, 0.5); lqn(5, 0.5); lmbda(5, 0.5); pbdv_seq(5.0, 0.5); pbvv_seq(5.0, 0.5)
        riccati_jn(10, 2.0); riccati_yn(10, 2.0); mathieu_even_coef(2, 5.0); mathieu_odd_coef(2, 5.0); obl_cv_seq(1, 5, 1.0); pro_cv_seq(1, 5, 1.0)""",
    "linalg": """cho_solve_banded((cholesky_banded(U2), False), x); convolution_matrix(h, r); coshm(S / 100) | 10000; sinhm(S / 100) | 10000; tanhm(S / 100) | 10000
        diagsvd(b, r, r); eig_banded(U2) | 1000; expm_cond(A) | 100; fiedler(b); fiedler_companion(x[:r] + 9); helmert(r); invhilbert(5); invpascal(5); pascal(r, exact=False)
        leslie(b, b[1:]); qr_multiply(A, b); qr_update(*qr(A), b, b); qr_insert(*qr(A), b, 0); qr_delete(*qr(A), 0); solve_discrete_are(S / 10, S, S, S) | 1000; cossin(qr(A)[0], p=r // 2, q=r // 2) | 10000""",
    "linalg.blas": """dscal(-1.0, x); zscal(-1.0, z)""",
    "stats": """anderson_ksamp([x, y], variant="midrank") | 10000; circvar(y); tmax(x); tmin(x); tvar(x); tsem(x); zmap(x, y); trim1(x, 0.1); ttest_ind_from_stats(1.0, 2.0, 20, 1.5, 2.5, 30)
        yeojohnson_llf(0.5, x); yeojohnson_normmax(x); spearmanrho(x, y); logrank(y, w) | 10000; multinomial.pmf([3, 4, 5], 12, [0.2, 0.3, 0.5]); multivariate_hypergeom.pmf([3, 4, 5], [10, 10, 10], 12)
        matrix_normal.pdf(xp.eye(3), xp.zeros((3, 3))); multivariate_normal.cdf([0.2, 0.3, 0.5], xp.zeros(3), xp.eye(3) + 0.5); tiecorrect(x); contingency.expected_freq(xp.abs(I) + 1); contingency.margins(I); contingency.odds_ratio(TWO); contingency.relative_risk(7, 20, 3, 15)
        contingency.association(TWO); contingency.crosstab(k, k); qmc.geometric_discrepancy(U3) | 1000; qmc.scale(U3, [0.0, 0.0, 0.0], [1.0, 2.0, 3.0]); mstats.mquantiles(x); mstats.hdquantiles(x) | 1000; mstats.trimmed_mean(x)
        mstats.plotting_positions(x); random_table.pmf(TWO, [9, 12], [10, 11]); vonmises_fisher.pdf([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0); uniform_direction.rvs(3, size=n // 3, random_state=1)
        special_ortho_group.rvs(4, size=n // 9, random_state=1) | 1000; unitary_group.rvs(4, size=n // 9, random_state=1) | 1000; wasserstein_distance_nd(P, P + 0.1) | 100""",
    "signal": """whittaker_henderson(10 * xp.sin(20 * s) + x); argrelmin(x); iirfilter(4, 0.3, btype="lowpass"); iirdesign(0.2, 0.3, 1, 40); iirpeak(0.3, 30); iircomb(0.25, 30); cheb1ord(0.2, 0.3, 3, 40); cheb2ord(0.2, 0.3, 3, 40); ellipord(0.2, 0.3, 3, 40)
        buttap(4); cheb1ap(4, 1); cheb2ap(4, 40); ellipap(4, 1, 40); besselap(4); bilinear([1.0], [1.0, 2.0, 3.0]); lp2lp([1.0], [1.0, 2.0, 3.0], 2.0); lp2hp([1.0], [1.0, 2.0, 3.0], 2.0); lp2bp([1.0], [1.0, 2.0, 3.0], 2.0, 1.0); lp2bs([1.0], [1.0, 2.0, 3.0], 2.0, 1.0)
        freqs([1.0], [1.0, 2.0, 3.0]); freqresp(([1.0], [1.0, 2.0, 3.0])); gammatone(440, "iir", fs=16000); kaiserord(40, 0.1); kaiser_beta(40.0); lfiltic(ba[0], ba[1], [1.0, 2.0]); sosfilt_zi(sos); ss2tf(PA, PB, [[1.0, 0.0]], [[0.0]])
        dstep(([1.0], [1.0, 0.5], 1.0)); dimpulse(([1.0], [1.0, 0.5], 1.0)); dlsim(([1.0], [1.0, 0.5], 1.0), x[:100]); dfreqresp(([1.0], [1.0, 0.5], 1.0)); hilbert2(I); envelope(x); peak_widths(x, argrelmax(x)[0]); qspline1d_eval(x, u * 5); cspline2d(I); qspline2d(I)
        stft(xx); istft(stft(xx)[2]); sweep_poly(s, xp.asarray([1.0, 2.0, 3.0])); symiirorder2(x, 0.5, 0.3); zoom_fft(x, 0.3); check_COLA(xp.ones(8), 8, 4); check_NOLA(xp.ones(8), 8, 4); firwin_2d((7, 7), ("hamming", "hamming"), fc=0.5)
        windows.boxcar(n); windows.parzen(n); windows.bohman(n); windows.nuttall(n); windows.blackmanharris(n); windows.flattop(n); windows.barthann(n); windows.hann(n); windows.triang(n); windows.cosine(n); windows.bartlett(n); windows.kaiser_bessel_derived(2 * n, 5.0)
        windows.general_gaussian(n, 1.5, 7.0); windows.general_cosine(n, [0.5, 0.3, 0.2]); windows.general_hamming(n, 0.6); windows.exponential(n); windows.taylor(n); windows.lanczos(n)""",
    "ndimage": """minimum_position(I, LB, LI); generic_gradient_magnitude(I, sobel); generic_laplace(I, lambda a, axis, *rest: correlate1d(a, [1.0, -2.0, 1.0], axis)); vectorized_filter(I, xp.mean, size=3); generic_filter1d(I, lambda i, o: None, 3) | 1000""",
    "interpolate": """BarycentricInterpolator(s[:9], x[:9])(s[0] + u * (s[8] - s[0])); KroghInterpolator(s[:9], x[:9])(s[0] + u * (s[8] - s[0])); barycentric_interpolate(s[:9], x[:9], s[0] + u * (s[8] - s[0])); krogh_interpolate(s[:9], x[:9], s[0] + u * (s[8] - s[0])); splantider(splrep(s, x)); make_splprep([s, x], s=n)[0](u) | 1000; LSQBivariateSpline(u, v, x, [0.5], [0.0])(0.3, 0.2) | 10000""",
    "integrate": """quad(lambda a: math.exp(-a), 0.0, math.inf); tplquad(lambda a, b, c: a * b * c, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0); nquad(lambda a, b: a * b, [(0.0, 1.0), (0.0, 1.0)]); solve_ivp(lambda t, a: -a, (0.0, 5.0), x[:100], method="RK23").y""",
    "optimize": """fmin(rosen, x0, disp=0); fmin_bfgs(rosen, x0, disp=0); fmin_cg(rosen, x0, disp=0); fmin_l_bfgs_b(rosen, x0, rosen_der)[0]; fmin_powell(rosen, x0, disp=0); fmin_slsqp(rosen, x0, iprint=0); fmin_tnc(rosen, x0, rosen_der, disp=0)[0]; fmin_ncg(rosen, x0, rosen_der, disp=0)
        minimize(rosen, x0, method="COBYQA").x; minimize(rosen, x0, method="dogleg", jac=rosen_der, hess=rosen_hess).x; basinhopping(rosen, x0, niter=5, rng=1).x; brent(lambda a: (a - 2)**2); brenth(lambda a: a**3 - 1.5, 0.0, 3.0); fminbound(lambda a: (a - 2)**2, 0.0, 5.0)
        broyden1(lambda a: a**3 - 2, x0); broyden2(lambda a: a**3 - 2, x0); anderson(lambda a: a**3 - 2, x0); newton_krylov(lambda a: a**3 - 2, x0); diagbroyden(lambda a: a**3 - 2, x0); linearmixing(lambda a: a**3 - 2, x0, iter=5) ; check_grad(rosen, rosen_der, x0)
        line_search(rosen, rosen_der, x0, -rosen_der(x0)); elementwise.find_minimum(lambda a, c: (a - c)**2, (0 * y - 1, 0 * y, 0 * y + 20), args=(y,)).x; elementwise.bracket_root(lambda a, c: a - c, 0 * y, args=(y,)).bracket""",
    "spatial": """HalfspaceIntersection(xp.asarray([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 1.0, -1.0]]), xp.asarray([0.2, 0.2])).intersections; SphericalVoronoi(P4[:, :3] / xp.linalg.norm(P4[:, :3], axis=1)[:, None]).vertices | 1000
        transform.Slerp([0.0, 1.0], transform.Rotation.from_quat(P4[:2]))(u).as_quat(); transform.RotationSpline(s[:9], transform.Rotation.from_quat(P4[:9]))(s[:1]).as_quat() | 100; transform.RigidTransform.from_translation(P).apply(P)""",
    "spatial.distance": """cdist(xp.abs(I), xp.abs(I), "jensenshannon") | 10000; russellrao(x > 0, y > 5); sokalsneath(x > 0, y > 5); yule(x > 0, y > 5); is_valid_y(x[:45]); num_obs_y(x[:45]); num_obs_dm(S)""",
    "cluster": """hierarchy.weighted(P[:, 0]) | 0; hierarchy.is_monotonic(hierarchy.linkage(P, "ward")) | 1000; hierarchy.is_valid_linkage(hierarchy.linkage(P, "ward")) | 1000; hierarchy.maxdists(hierarchy.linkage(P, "ward")) | 1000
        hierarchy.fclusterdata(P, 1.0) | 1000; hierarchy.is_isomorphic(k, k); hierarchy.to_mlab_linkage(hierarchy.linkage(P, "ward")) | 1000; hierarchy.maxinconsts(hierarchy.linkage(P, "ward"), hierarchy.inconsistent(hierarchy.linkage(P, "ward"))) | 1000""",
    "sparse": """lil_array(D) | 10000; dok_array(D) | 10000; spdiags(x, 0, n, n); swapaxes(C, 0, 1); permute_dims(C, (1, 0)); bmat([[C, None], [None, C]]); kronsum(K, K) | 100; issparse(C); identity(n)""",
    "sparse.linalg": """bicg(K, x)[0]; cgs(K, x)[0]; qmr(K, x)[0]; tfqmr(K, x)[0]; lgmres(K, x)[0]; gcrotmk(K, x)[0]; matrix_power(K, 3); spbandwidth(K); is_sptriangular(KL); lobpcg(K, x[:, None], tol=1e-8, maxiter=200)[0] | 1000""",
    "sparse.csgraph": """min_weight_full_bipartite_matching(C + eye) | 1000; depth_first_tree(G, 0); csgraph_to_dense(G) | 1000; csgraph_masked_from_dense(D) | 10000; yen(G, 0, 1, 2) | 100; construct_dist_matrix(G, shortest_path(G, return_predecessors=True)[1]) | 100""",
    "fft": """ifft2(Z); ifftn(Z); irfft2(Z); rfftn(I); irfftn(Z); ihfft(x); hfft2(Z); ihfft2(I); hfftn(Z); ihfftn(I); idst(x); idctn(I); dstn(I); idstn(I)""",
    "fftpack": """convolve.convolve(x, x) | 0; ifft(x); fft2(I); ifft2(Z); fftn(I); ifftn(Z); idct(x); dst(x); idst(x); dctn(I); idctn(I); dstn(I); idstn(I); itilbert(x, 1.0); ihilbert(x); cc_diff(x, 2 / n, 1 / n); sc_diff(x, 2 / n, 1 / n); cs_diff(x, 2 / n, 1 / n); ss_diff(x, 2 / n, 1 / n)""",
    "differentiate": """hessian(lambda a: xp.sum(a**2 * a, axis=0), u[:3]).ddf""",
    "constants": """precision("electron mass"); unit("electron mass")""",
}

# Entries of scipy_speed.TABLE that are not calls of a function, that get arguments out of their domain, or that are written better
# above: OpenBLAS, for one, does nothing at all when it scales by 1.0.
NOT_CALLS = {"dscal(1.0, x)", "zscal(1.0, z)", "kron_", "convolve_", "sobol_indices", "generic_filter1d(I, lambda i, o: None, 3)", "quad(math.exp, 0.0, math.inf)",
             'cdist(I, I, "jensenshannon")', "min_weight_full_bipartite_matching(G + eye)", "hessian(rosen_, u[:3]).ddf",
             "lobpcg(K, x[:, None])[0]", "multivariate_normal.cdf(P[:1])", "whittaker_henderson(x)", "BarycentricInterpolator(s, x)(q)", "KroghInterpolator(s[:9], x[:9])(q)", "monte_carlo_test(x, lambda s: s, lambda a, axis: a.mean(axis), n_resamples=100)"}


# ---------------------------------------------------------------- the variables of the calls
MATRICES = {"A", "S", "L", "I", "Z", "M", "T", "D", "I8", "MK", "LB", "b", "c", "t", "g", "r"}
FIXED = {"H", "h", "x0", "R2", "PA", "PB", "LI", "TWO", "CROSS", "ba", "sos"}  # of one size, whatever n is
LAZY = {"ba", "sos", "C", "K", "KL", "G", "GI", "eye"}  # made by functions of the library itself, from the same arrays
_cache = {}


def variables(n, names):
    """Fresh copies of the NumPy variables ``names`` of size ``n``. ``variables`` of one size are the same in every run."""
    if _cache.get("n") != n:
        _cache.clear()
        _cache.update(n=n, values=scipy_speed.inputs(numpy, max(n, N[0]), "float64"))
    need = set(names) | ({"x", "cd", "ci", "cj"} if LAZY & set(names) else set())
    copy = lambda v: v.copy() if isinstance(v, numpy.ndarray) else v
    return {k: copy(v) for k, v in _cache["values"].items() if k in need}


def scope(library, xp, values, names):
    """What a call sees: the modules of ``library``, the variables as arrays of ``xp``, and ``math``."""
    package = lambda name: importlib.import_module(f"{library}.{name}")
    v = {k: xp.asarray(a) if isinstance(a, numpy.ndarray) else a for k, a in values.items()}
    if LAZY & set(names):
        n = len(values["x"])
        v["n"] = n
        filters, sparse = scipy_speed.lazily(package, xp, v)
        v |= filters | (sparse() if LAZY & set(names) - FIXED else {})
    return {k: v[k] for k in names if k in v} | {m: package(m) for m in TOP} | {"xp": xp, "math": math}


TOP = ["cluster", "constants", "differentiate", "fft", "fftpack", "integrate", "interpolate", "linalg", "ndimage",
       "optimize", "signal", "sparse", "spatial", "special", "stats"]
VARIABLES = set(scipy_speed.inputs(numpy, 9, "float64")) - {"xp", "math"} | LAZY


# ---------------------------------------------------------------- from the text of a call to a case
def qualify(call, module):
    """``solve(A, b)`` of ``linalg`` as ``linalg.solve(A, b)``, and the variables that it uses."""
    there = importlib.import_module(f"scipy.{module}")
    tokens = [t for t in tokenize.generate_tokens(io.StringIO(call).readline) if t.type not in (tokenize.NEWLINE, tokenize.ENDMARKER)]
    out, used, end = "", [], 0
    for i, t in enumerate(tokens):
        out += call[end:t.start[1]]
        end = t.end[1]
        attribute = i and tokens[i - 1].string == "."
        keyword = i + 1 < len(tokens) and tokens[i + 1].string == "=" and i and tokens[i - 1].string in "(,"
        plain = t.type == tokenize.NAME and not attribute and not keyword and t.string not in ("xp", "math", "lambda")
        if plain and hasattr(there, t.string) and (t.string not in VARIABLES or module == "stats" and t.string == "t"):
            out += f"{module}."
        elif plain and t.string in VARIABLES:
            used.append(t.string)
        out += t.string
    return out, tuple(dict.fromkeys(used))


def grows(name, used):
    """Whether the work grows with n: a call on ``x[:9]`` or on filters alone does not."""
    short = set(re.findall(r"\b(\w+)\[:\d+\]", name)) - set(re.findall(r"\b(\w+)\b(?!\[:\d+\])", name))
    bound = {p.strip(" *") for params in re.findall(r"lambda ([^:]*):", name) for p in params.split(",")}
    return bool(set(used) - FIXED - (short - LAZY) - bound)


CASES = []


# Lower limits than those of bench/scipy_speed.py, where one call of SciPy takes many seconds.
LIMITS = {
    "interpolate.make_splrep(s, x, s=n)(q)": 1_000,  # SciPy takes 400 seconds at 10,000
    "sparse.linalg.eigsh(K, 3)[0]": 1_000,  # both libraries take minutes at 10,000, as the eigenvalues lie close together
    "sparse.linalg.eigs(K, 3)[0]": 1_000,
    "sparse.linalg.svds(K, 3)[1]": 1_000,
    "sparse.random_array((n, n), density=1 / n, rng=1)": 10_000,  # sciers runs out of memory at 100,000: it needs n**2 numbers
    # One call of either library takes seconds at 1,000,000.
    "signal.whittaker_henderson(10 * xp.sin(20 * s) + x)": 100_000,
    "special.struve(y, u)": 100_000,
    "special.pbvv(w, y)": 100_000,
    "special.bdtrik(u, 40, 0.3)": 100_000,
    "special.bdtrin(5, u, 0.3)": 100_000,
    "special.nbdtrik(u, 5, 0.3)": 100_000,
    "special.nbdtrin(5, u, 0.3)": 100_000,
    "special.smirnovi(5, u)": 100_000,
    "stats.gamma.fit(y)": 100_000,
    "stats.weightedtau(x, y)": 100_000,
    "stats.logser.cdf(k, 0.6)": 100_000,
    "linalg.pascal(r, exact=False)": 100_000,
    "spatial.cKDTree(P).count_neighbors(spatial.cKDTree(P), 0.2)": 100_000,
    "signal.lombscargle(s, x, w[:100])": 100_000,
    "integrate.tanhsinh(xp.exp, 0.0, u).integral": 100_000,
    "interpolate.make_smoothing_spline(s, x, lam=1.0)": 100_000,
    "sparse.csgraph.maximum_bipartite_matching(G)": 100_000,
    "sparse.csgraph.structural_rank(G)": 100_000,
    # SciPy looks for the interval of each point from the last one, which is quadratic for points that are not sorted.
    "interpolate.make_interp_spline(s, x)(q)": 100_000,
    "interpolate.make_interp_spline(s, x, k=5)(q)": 100_000,
    'interpolate.interp1d(s, x, kind="cubic")(q)': 100_000,
    "interpolate.splev(q, interpolate.splrep(s, x))": 100_000,
    "interpolate.InterpolatedUnivariateSpline(s, x)(q)": 100_000,
    "interpolate.BSpline(interpolate.splrep(s, x)[0], interpolate.splrep(s, x)[1], 3)(q)": 100_000,
}


FROM = {"signal.cspline2d(I)": 1_000}  # at 100 elements SciPy says that a sum did not converge


def add(module, text):
    calls = text if isinstance(text, list) else [c.strip() for line in text.splitlines() for c in line.split(";")]
    for call in filter(None, calls):
        code, _, limit = call.replace("~", "").partition("|")
        if code.strip() in NOT_CALLS or limit.strip() == "0":
            continue
        name, used = qualify(code.strip(), module)
        sizes = [n for n in N if FROM.get(name, 0) <= n <= LIMITS.get(name, int(limit.strip() or N[-1]))] or N[:1]
        if name not in {c.name for c in CASES}:
            CASES.append(Case(name, module, sizes if grows(name, used) else ONCE, bool(MATRICES & set(used)), used))


def distributions():
    """pdf (or pmf) and cdf of every distribution that has no case yet, with the shapes that SciPy's own tests use."""
    from scipy.stats import _distr_params as params

    timed = " ".join(c.name for c in CASES)
    seen = set()
    for density, table, variable in (("pdf", params.distcont, "u"), ("pmf", params.distdiscrete, "k")):
        for name, shapes in table:
            if not isinstance(name, str) or name in seen or f"stats.{name}." in timed:
                continue
            seen.add(name)
            args = ", ".join(repr(float(a) if isinstance(a, float) else a) for a in (variable, *shapes)).replace("'", "")
            limit = " | 1000" if name in SLOW_DISTRIBUTIONS else ""
            add("stats", f"{name}.{density}({args}){limit}; {name}.cdf({args}){limit}")


SLOW_DISTRIBUTIONS = {"genhyperbolic", "geninvgauss", "norminvgauss", "kstwo", "ksone", "kappa4", "gausshyper", "burr", "crystalball",
                      "dpareto_lognorm", "levy_stable", "studentized_range", "vonmises_line", "nchypergeom_fisher", "nchypergeom_wallenius",
                      "recipinvgauss", "rel_breitwigner", "argus", "skellam", "poisson_binom", "betanbinom", "betabinom", "nhypergeom",
                      "genexpon", "tukeylambda", "irwinhall", "landau", "genhalflogistic", "jf_skew_t", "ncf", "zipfian"}
for _module in scipy_speed.TABLE:
    add(_module, scipy_speed.TABLE[_module])
    add(_module, MORE.get(_module, ""))
distributions()


# ---------------------------------------------------------------- results that a plain comparison would get wrong
# ``check(x, y, v, compare)`` gets the results of SciPy and sciers and the variables of the call, all as NumPy arrays, and
# returns None or what is wrong.
LINALG = (1e-7, 1e-9)


def first(count):
    """The first results only: what follows is work space or a parameter that the data leave undetermined."""
    return lambda x, y, v, compare: compare(x[:count], y[:count], *LINALG)


def ordered(key=lambda a: a, tolerance=(1e-9, 1e-12)):
    """The same values in any order."""
    def rows(a):
        a = numpy.asarray(key(a))
        return numpy.sort(a) if a.ndim == 1 else a[numpy.lexsort(a.round(8).T)]
    return lambda x, y, v, compare: compare(rows(x), rows(y), *tolerance)


def simplices(x, y, v, compare):
    """The same triangles: their order, and that of their corners, is free."""
    canon = lambda a: numpy.sort(a, axis=1)[numpy.lexsort(numpy.sort(a, axis=1).T)]
    return compare(canon(x[1]), canon(y[1]), 0, 0)


def by_modulus(w):
    return numpy.lexsort((w.imag.round(6), w.real.round(6)))


def eigen(x, y, v, compare):
    """Eigenvalues in any order, and unit eigenvectors, defined up to a complex factor of modulus 1."""
    pairs = isinstance(x, list)
    (w, a), (u, b) = (x[:2], y[:2]) if pairs else ((x, None), (y, None))
    o, p = by_modulus(w), by_modulus(u)
    if (why := compare(w[o], u[p], *LINALG)) is not None:
        return "eigenvalues: " + why
    return compare(a[:, o], b[:, p], 1e-6, 1e-7, True) if pairs else None


def geev(x, y, v, compare):
    """LAPACK's own order of results: the eigenvalues in one array or as real and imaginary parts, vectors not compared."""
    values = lambda r: r[0] if r[0].dtype.kind == "c" else r[0] + 1j * r[1]
    return eigen(values(x), values(y), v, compare)


def rebuilds(target, make):
    """The factors of sciers give the matrix back; they are not unique."""
    return lambda x, y, v, compare: compare(target(v), make(y), *LINALG)


def lowest(x, y, v, compare):
    """The minimum of Rosenbrock's function, at 1, no farther off than 10 times the distance of SciPy's, or 1e-4."""
    off = lambda r: float(numpy.abs(numpy.asarray(r) - 1).max())
    return None if off(y) <= max(10 * off(x), 1e-4) else f"{off(y):.3g} from the minimum, SciPy {off(x):.3g}"


def likelihood(x, y, v, compare):
    from scipy.stats import gamma
    a, b = (gamma.logpdf(v["y"], *p).sum() for p in (x, y))
    return None if b >= a - 1e-6 * abs(a) else f"log-likelihood {b} against {a} of SciPy"


def neighbours(x, y, v, compare):
    return None if [sorted(a) for a in x.tolist()] == [sorted(numpy.asarray(b).tolist()) for b in y] else "other neighbours"


def leaf_order(x, y, v, compare):
    """The order of the leaves is optimal: the distances between neighbours add up to no more than with SciPy's."""
    from scipy.cluster.hierarchy import leaves_list
    walk = lambda z: float(numpy.linalg.norm(numpy.diff(v["P"][leaves_list(z)], axis=0), axis=1).sum())
    return None if walk(y) <= walk(x) * (1 + 1e-9) else f"path {walk(y)} against {walk(x)} of SciPy"


def bandwidth(x, y, v, compare):
    """A permutation that makes the band about as narrow as SciPy's: ties are broken in another way."""
    n, i, j = len(x), v["ci"], v["cj"]
    if not numpy.array_equal(numpy.sort(y), numpy.arange(n)):
        return "not a permutation"
    width = lambda p: int(numpy.abs(numpy.argsort(p)[i] - numpy.argsort(p)[j]).max())
    return None if width(y) <= 1.1 * width(x) + 5 else f"bandwidth {width(y)} against {width(x)} of SciPy"


def roots(x, y, v, compare):
    """The polynomials of the roots and the gain: a fourfold root is only known to about 1e-4."""
    return compare([numpy.poly(x[0]), numpy.poly(x[1]), x[2]], [numpy.poly(y[0]), numpy.poly(y[1]), y[2]], 1e-9, 1e-9)


def sections(x, y, v, compare):
    from scipy.signal import sos2tf
    return compare([numpy.asarray(a) for a in sos2tf(x)], [numpy.asarray(a) for a in sos2tf(y.copy())], 1e-9, 1e-9)


def residues(x, y, v, compare):
    pairs = lambda r: numpy.stack([r[1], r[0]])[:, by_modulus(r[1])]
    return compare([pairs(x), x[2]], [pairs(y), y[2]], *LINALG)


def exact_cubic(x, y, v, compare):
    """SciPy solves for this spline iteratively, to about 1e-4, so sciers is compared with SciPy's direct solver."""
    from scipy.interpolate import RegularGridInterpolator
    from scipy.sparse.linalg import spsolve
    return compare(RegularGridInterpolator((v["g"], v["g"]), v["I"], method="cubic", solver=spsolve)(v["Q"]), y, *LINALG)


_H = lambda a: a.conj().T
_rosen = "optimize.rosen"
_deriv, _hess = f"jac={_rosen}_der", f"hess={_rosen}_hess"
CHECKS = {
    **dict.fromkeys(["linalg.rq(A)", "linalg.svd(A)", "linalg.eigh(S)", "linalg.orth(A)", "linalg.eigh_tridiagonal(x, x[1:])", "linalg.eig_banded(U2)",
                     "linalg.cossin(linalg.qr(A)[0], p=r // 2, q=r // 2)", "linalg.lapack.dgesdd(A)", "linalg.lapack.dgesvd(A)", "linalg.lapack.dsyev(S)",
                     "linalg.lapack.dsyevd(S)", "linalg.lapack.dstev(x, x[1:])"], "linalg sign"),
    **dict.fromkeys(["linalg.eig(A)", "linalg.eigvals(A)"], eigen),
    **dict.fromkeys(["linalg.lapack.dgeev(A)", "linalg.lapack.zgeev(Z)"], geev),
    "linalg.cho_factor(S)": lambda x, y, v, compare: compare(numpy.triu(x[0]), numpy.triu(y[0]), *LINALG),
    "linalg.schur(A)": rebuilds(lambda v: v["A"], lambda r: r[1] @ r[0] @ _H(r[1])),
    "linalg.lapack.dgees(lambda a, b: 0, A)": rebuilds(lambda v: v["A"], lambda r: r[4] @ r[0] @ _H(r[4])),
    "linalg.qz(A, A)": rebuilds(lambda v: [v["A"], v["A"]], lambda r: [r[2] @ r[0] @ _H(r[3]), r[2] @ r[1] @ _H(r[3])]),
    "linalg.ordqz(A, S)": rebuilds(lambda v: [v["A"], v["S"]], lambda r: [r[4] @ r[0] @ _H(r[5]), r[4] @ r[1] @ _H(r[5])]),
    "linalg.lapack.dgeqrf(A)": first(2),
    "linalg.lapack.dsyevr(S)": lambda x, y, v, compare: compare(x[:2], y[:2], *LINALG, True),
    "linalg.blas.sdot(x, x)": lambda x, y, v, compare: compare(x, y, 1e-5, 1e-6),
    **dict.fromkeys(["stats.trimboth(x, 0.1)", "stats.trim1(x, 0.1)", "interpolate.sproot(interpolate.splrep(s, x))"], ordered()),
    "spatial.SphericalVoronoi(P4[:, :3] / xp.linalg.norm(P4[:, :3], axis=1)[:, None]).vertices": ordered(),
    "spatial.HalfspaceIntersection(xp.asarray([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 1.0, -1.0]]), xp.asarray([0.2, 0.2])).intersections": ordered(),
    "spatial.Voronoi(Q)": ordered(lambda r: r[1], LINALG),
    **dict.fromkeys(["spatial.Delaunay(Q)", "spatial.Delaunay(P)"], simplices),
    "spatial.cKDTree(P).query_ball_point(P, 0.2)": neighbours,
    'cluster.hierarchy.optimal_leaf_ordering(cluster.hierarchy.linkage(P, "ward"), P)': leaf_order,
    "sparse.csgraph.reverse_cuthill_mckee(G)": bandwidth,
    "signal.tf2zpk(*ba)": roots,
    "signal.tf2sos(*ba)": sections,
    "signal.residue(*ba)": residues,
    'interpolate.RegularGridInterpolator((g, g), I, method="cubic")(Q)': exact_cubic,
    "stats.gamma.fit(y)": likelihood,
    # SciPy subtracts the probability from 1, which leaves up to 3e-7 of p-values that are really 0.
    **dict.fromkeys(['stats.cramervonmises(x, "norm")', "stats.cramervonmises_2samp(x, y)"],
                    lambda x, y, v, compare: compare(x[0], y[0], 1e-9, 0) or compare(x[1], y[1], 1e-6, 1e-6)),
    # Random resamples, not the same ones: a standard error of 100 of them is known to about a tenth.
    "stats.bootstrap((x,), xp.mean, n_resamples=100, vectorized=True)": lambda x, y, v, compare: compare(x, y, 0.5, 0),
    # Rounding of a badly conditioned problem, and results that an iteration stops at.
    **dict.fromkeys(["signal.group_delay(ba)", "stats.tukey_hsd(x, y, u)", "interpolate.RBFInterpolator(Q, x[:len(Q)])(Q)",
                     "interpolate.Rbf(s, x)(q)", "differentiate.jacobian(lambda a: xp.sin(a), u).df",
                     "differentiate.hessian(lambda a: xp.sum(a**2 * a, axis=0), u[:3]).ddf"], "linalg"),
    **dict.fromkeys(["stats.boxcox(y)", "stats.boxcox_normmax(y)", "stats.yeojohnson(x)", "stats.yeojohnson_normmax(x)", "stats.ppcc_max(x)", "interpolate.make_smoothing_spline(s, x, lam=1.0)",
                     "signal.whittaker_henderson(10 * xp.sin(20 * s) + x)", "cluster.vq.vq(I, I[:3])",
                     "optimize.curve_fit(lambda a, b, c: b * xp.exp(-c * a), u, 2 * xp.exp(-u) + 0.01 * x)[0]",
                     'integrate.solve_ivp(lambda t, a: -a, (0.0, 5.0), x[:100], method="DOP853").y'], "iterative"),
    "stats.multivariate_normal.cdf([0.2, 0.3, 0.5], xp.zeros(3), xp.eye(3) + 0.5)": lambda x, y, v, compare: compare(x, y, 1e-4, 1e-5),
}
MINIMA = ("optimize.minimize(optimize.rosen", "optimize.fmin", "optimize.differential_evolution", "optimize.dual_annealing", "optimize.basinhopping",
          "optimize.shgo", "optimize.direct", "optimize.brute")
for _c in CASES:
    usual = "linalg" if _c.group.split(".")[0] in ("linalg", "sparse") else "close"
    _c.check = CHECKS.get(_c.name, lowest if _c.name.startswith(MINIMA) and "fminbound" not in _c.name else usual)
_unknown = set(CHECKS) - {c.name for c in CASES}
assert not _unknown, f"checks without a case: {_unknown}"


# ---------------------------------------------------------------- what is known of the results that differ
# Checked with mpmath at 30 digits, by putting an inverse back into its function, or by the Wronskian.
CLOSER = "sciers is the closer one"
NOTES = {
    "special.itairy(x)": f"{CLOSER}: within 1e-14 of mpmath, SciPy within 7e-4",
    "special.pbvv(w, y)": f"{CLOSER}: within 1e-13 of mpmath, SciPy within 3e-7",
    "special.y0_zeros(20)": f"{CLOSER}: the fifth zero of SciPy is off by 2e-8",
    "special.y1_zeros(20)": f"{CLOSER}: the fifth zero of SciPy is off by 1e-8",
    "special.y1p_zeros(20)": f"{CLOSER}: within 2e-14 of mpmath, SciPy within 2e-8",
    "special.obl_rad2(1, 2, 1.0, u)": f"{CLOSER}: the Wronskian holds to 2e-15 for sciers, and not at all for SciPy",
    "special.pro_rad2(1, 2, 1.0, w)": f"{CLOSER}: the Wronskian holds to 2e-15 for sciers, to 0.12 for SciPy",
    "special.ncfdtri(w, y, 2.0, u)": f"{CLOSER}: SciPy gives infinity for some quantiles that exist",
    "special.fdtridfd(w, u, y)": f"{CLOSER}: put back into fdtr, its value holds to 16 digits, and SciPy gives 1e100",
    "special.ncfdtridfd(w, u, 2.0, y)": f"{CLOSER} where an answer exists; where none does, both stop at a bound, not at the same one",
    "special.ncfdtrinc(w, y, u, y)": f"{CLOSER}: put back into ncfdtr, the median error is 5e-15 for sciers, 3e-5 for SciPy",
    "special.nctdtrinc(w, u, y)": f"{CLOSER}: put back into nctdtr, the median error is 6e-16 for sciers, 1e-8 for SciPy",
    "stats.kstwobign.pdf(u)": f"{CLOSER}: within 3e-15 of mpmath, SciPy within 3e-8",
    "stats.levy_stable.pdf(x, 1.5, 0.5)": f"{CLOSER}: within 1e-15 of mpmath at the value that differs, SciPy within 5e-4",
    "fftpack.shift(x, 0.5)": "a difference on purpose, for an even number of points: see COMPATIBILITY.md",
    'stats.cramervonmises(x, "norm")': "the p-value is 0 to all digits: SciPy gives NaN at 1,000,000 elements",
    "linalg.det(Z)": "the determinant is too large for a float: SciPy gives infinities, sciers NaN",
    "interpolate.splev(q, interpolate.splrep(s, x))": "the points `q` are not sorted, for which SciPy takes quadratic time; so for the other splines at `q`",
    "sparse.random_array((n, n), density=1 / n, rng=1)": "stops at 10,000, as sciers runs out of memory at 100,000: it makes n**2 numbers",
}
for _c in CASES:
    _c.note = NOTES.get(_c.name, "")
_unknown = set(NOTES) - {c.name for c in CASES}
assert not _unknown, f"notes without a case: {_unknown}"


# ---------------------------------------------------------------- what is not timed
MODULES = ["cluster.hierarchy", "cluster.vq", "constants", "differentiate", "fft", "fftpack", "integrate", "interpolate", "linalg",
           "linalg.interpolative", "ndimage", "optimize", "optimize.elementwise", "signal", "signal.windows", "sparse", "sparse.csgraph",
           "sparse.linalg", "spatial", "spatial.distance", "spatial.transform", "special", "stats", "stats.contingency", "stats.mstats",
           "stats.qmc", "stats.sampling"]
TYPES = "a type or class: nothing to time by itself"
CONFIG = "configuration or state"
IO = "file I/O"
PLOT = "plotting"
ALIKE = "an older name or an older class of what is timed under its newer one"
MASKED = "a masked-array version of a function of stats; some of `stats.mstats` are timed, not all of them"
SKIPPED = {
    **dict.fromkeys(["cluster.hierarchy.ClusterNode", "cluster.hierarchy.DisjointSet", "integrate.DenseOutput", "integrate.OdeSolution", "integrate.OdeSolver",
                     "integrate.BDF", "integrate.DOP853", "integrate.LSODA", "integrate.RK23", "integrate.RK45", "integrate.Radau", "integrate.ode",
                     "integrate.complex_ode", "interpolate.BivariateSpline", "optimize.BFGS", "optimize.SR1", "optimize.BroydenFirst", "optimize.HessianUpdateStrategy",
                     "optimize.InverseJacobian", "optimize.KrylovJacobian", "optimize.LbfgsInvHessProduct", "optimize.LinearConstraint", "optimize.NonlinearConstraint",
                     "optimize.OptimizeResult", "optimize.RootResults", "signal.StateSpace", "signal.TransferFunction", "signal.ZerosPolesGain", "signal.lti", "signal.dlti",
                     "sparse.sparray", "sparse.spmatrix", "sparse.linalg.LinearOperator", "sparse.linalg.SuperLU", "spatial.Rectangle", "stats.BootstrapMethod",
                     "stats.CensoredData", "stats.Covariance", "stats.MonteCarloMethod", "stats.PermutationMethod", "stats.rv_continuous", "stats.rv_discrete",
                     "stats.qmc.QMCEngine"], TYPES),
    **dict.fromkeys(["fft.get_workers", "fft.set_workers", "fft.register_backend", "fft.set_backend", "fft.set_global_backend", "fft.skip_backend",
                     "cluster.hierarchy.set_link_color_palette", "optimize.linprog_verbose_callback", "optimize.show_options", "sparse.linalg.use_solver",
                     "special.errstate", "special.geterr", "special.seterr"], CONFIG),
    **dict.fromkeys(["sparse.load_npz", "sparse.save_npz"], IO),
    **dict.fromkeys(["spatial.convex_hull_plot_2d", "spatial.delaunay_plot_2d", "spatial.voronoi_plot_2d", "stats.boxcox_normplot", "stats.ppcc_plot",
                     "stats.yeojohnson_normplot"], PLOT),
    **dict.fromkeys([f"sparse.{f}_matrix" for f in ("bsr", "coo", "csc", "csr", "dia", "dok", "lil")] + ["sparse.diags", "sparse.eye", "sparse.rand", "sparse.random"]
                    + ["sparse.isspmatrix"] + [f"sparse.isspmatrix_{f}" for f in ("bsr", "coo", "csc", "csr", "dia", "dok", "lil")], ALIKE),
}


def coverage():
    """Every public name of SciPy's modules, as {"timed", "aliases", "skipped", "missing", "not_in_sciers"}."""
    text = " ".join(c.name for c in CASES)
    out = {"timed": [], "aliases": {}, "skipped": {}, "missing": [], "not_in_sciers": []}
    public = {}
    for module in MODULES:
        theirs = importlib.import_module(f"scipy.{module}")
        public |= {f"{module}.{n}": getattr(theirs, n) for n in sorted(set(theirs.__all__)) if callable(getattr(theirs, n))}
    timed = {id(obj): full for full, obj in public.items() if re.search(rf"(?<![\w.]){re.escape(full)}\b", text)}
    for full, obj in public.items():
        module, _, n = full.rpartition(".")
        if not hasattr(importlib.import_module(f"sciers.{module}"), n):
            out["not_in_sciers"].append(full)
        elif id(obj) in timed:
            if timed[id(obj)] == full or re.search(rf"(?<![\w.]){re.escape(full)}\b", text):
                out["timed"].append(full)
            else:
                out["aliases"][full] = timed[id(obj)]
        elif full in SKIPPED:
            out["skipped"][full] = SKIPPED[full]
        elif inspect.isclass(obj) and issubclass(obj, Exception):
            out["skipped"][full] = "an exception or warning"
        elif module == "stats.mstats":
            out["skipped"][full] = MASKED
        else:
            out["missing"].append(full)
    return out
