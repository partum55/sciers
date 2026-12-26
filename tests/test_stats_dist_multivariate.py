"""The multivariate distributions of ``sciers.stats`` against those of ``scipy.stats``, and against mathematics."""

import pickle
import warnings

import numers as nm
import numpy as np
import pytest
import sciers.stats as st
import scipy.stats as sp

rng = np.random.default_rng(12)


def values(x):
    """A NumPy copy of an array of either library, or of a tuple of them."""
    if isinstance(x, tuple):
        return np.concatenate([np.ravel(values(y)) for y in x])
    return np.asarray(x.tolist() if hasattr(x, "tolist") else x)


def same(ours, theirs, rtol=1e-12, atol=0.0):
    ours, theirs = values(ours), values(theirs)
    assert ours.shape == theirs.shape
    np.testing.assert_allclose(ours, theirs, rtol=rtol, atol=atol)


def positive_definite(n):
    a = rng.normal(size=(n, n + 2))
    return a @ a.T / n


def correlations(n, r):
    return (1 - r) * np.eye(n) + r


# -- normal and t ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dim", [1, 2, 3, 5])
def test_normal_density(dim):
    mean, cov, x = rng.normal(size=dim), positive_definite(dim), rng.normal(size=(4, dim))
    for name in ["pdf", "logpdf"]:
        same(getattr(st.multivariate_normal, name)(x, mean, cov), getattr(sp.multivariate_normal, name)(x, mean, cov),
             rtol=1e-10)
        same(getattr(st.multivariate_normal(mean, cov), name)(x), getattr(sp.multivariate_normal(mean, cov), name)(x),
             rtol=1e-10)
    same(st.multivariate_normal.entropy(mean, cov), sp.multivariate_normal.entropy(mean, cov))


def test_normal_singular():
    cov = [[1.0, 1.0], [1.0, 1.0]]
    x = [[0.5, 0.5], [0.5, -0.5]]
    with pytest.raises(nm.linalg.LinAlgError):
        st.multivariate_normal.pdf(x, cov=cov)
    same(st.multivariate_normal.pdf(x, cov=cov, allow_singular=True),
         sp.multivariate_normal.pdf(x, cov=cov, allow_singular=True))
    same(st.multivariate_normal(cov=cov, allow_singular=True).logpdf(x),
         sp.multivariate_normal(cov=cov, allow_singular=True).logpdf(x))


@pytest.mark.parametrize("dim", [1, 2])
def test_normal_cdf_computed(dim):
    mean, cov, x = rng.normal(size=dim), positive_definite(dim), rng.normal(size=(6, dim))
    same(st.multivariate_normal.cdf(x, mean, cov), sp.multivariate_normal.cdf(x, mean, cov), rtol=1e-11, atol=1e-15)
    low = x - rng.uniform(0.1, 2.0, size=x.shape)
    same(st.multivariate_normal.cdf(x, mean, cov, lower_limit=low[0]),
         sp.multivariate_normal.cdf(x, mean, cov, lower_limit=low[0]), rtol=1e-10, atol=1e-15)


def test_normal_cdf_two_dimensions_in_the_tail():
    # Independent variables: the product of the two, however small.
    out = st.multivariate_normal.cdf([-12.0, -9.0], cov=[[1.0, 1e-300], [1e-300, 1.0]])
    np.testing.assert_allclose(out, sp.norm.cdf(-12.0) * sp.norm.cdf(-9.0), rtol=1e-12)


@pytest.mark.parametrize("dim", [3, 4, 6])
def test_normal_cdf_integrated(dim):
    cov, x = positive_definite(dim), rng.normal(size=(3, dim)) + 0.5
    # The same seed gives the same lattices.
    ours = st.multivariate_normal.cdf(x, cov=cov, rng=np_seed(dim))
    theirs = sp.multivariate_normal.cdf(x, cov=cov, rng=np.random.default_rng(dim))
    same(ours, theirs, atol=3e-5, rtol=0)


def np_seed(seed):
    return nm.random.default_rng(seed)


@pytest.mark.parametrize("dim", [3, 5, 8])
def test_normal_cdf_orthant_of_equal_correlations(dim):
    # With correlations of 1/2 the orthant has probability 1 / (dim + 1).
    out = st.multivariate_normal.cdf(np.zeros(dim), cov=correlations(dim, 0.5), rng=1)
    np.testing.assert_allclose(out, 1 / (dim + 1), atol=3e-5)


def test_normal_cdf_exchanged_limits():
    cov = correlations(3, 0.3)
    low, high = [-1.0, -0.5, 0.0], [0.5, 1.0, 1.5]
    plain = st.multivariate_normal.cdf(high, cov=cov, lower_limit=low, rng=3)
    swapped = st.multivariate_normal.cdf([low[0], *high[1:]], cov=cov, lower_limit=[high[0], *low[1:]], rng=3)
    np.testing.assert_allclose(swapped, -plain, atol=3e-5)
    assert np.iscomplex(values(st.multivariate_normal.logcdf([low[0], 1.0, 1.5], cov=cov,
                                                             lower_limit=[high[0], -0.5, 0.0])))


def test_normal_fit_marginal_rvs():
    x = rng.normal(size=(40, 3))
    same(st.multivariate_normal.fit(x), sp.multivariate_normal.fit(x))
    same(st.multivariate_normal.marginal([2, 0], cov=correlations(3, 0.4)).cov,
         sp.multivariate_normal.marginal([2, 0], cov=correlations(3, 0.4)).cov)
    # Of a diagonal covariance both draw alike.
    same(st.multivariate_normal.rvs(2.0, 3.0, size=4, random_state=5),
         sp.multivariate_normal.rvs(2.0, 3.0, size=4, random_state=5))


@pytest.mark.parametrize("df", [0.5, 3.0, 40.0, 1e8])
def test_t_density_and_entropy(df):
    loc, shape, x = rng.normal(size=3), positive_definite(3), rng.normal(size=(4, 3))
    for name in ["pdf", "logpdf"]:
        # Past 1e6 the constant is a difference of huge logarithms, in both.
        same(getattr(st.multivariate_t, name)(x, loc, shape, df), getattr(sp.multivariate_t, name)(x, loc, shape, df),
             rtol=1e-7 if df > 1e6 else 1e-10)
    same(st.multivariate_t.entropy(loc, shape, df), sp.multivariate_t.entropy(loc, shape, df), rtol=1e-10)


@pytest.mark.parametrize("dim,df", [(1, 3.0), (2, 1.0), (2, 7.5), (4, 20.0), (4, 0.3)])
def test_t_cdf(dim, df):
    shape, x = positive_definite(dim), rng.normal(size=(3, dim)) + 0.5
    ours = st.multivariate_t.cdf(x, shape=shape, df=df, random_state=np_seed(1), maxpts=20000)
    theirs = sp.multivariate_t.cdf(x, shape=shape, df=df, random_state=np.random.default_rng(1), maxpts=20000)
    same(ours, theirs, atol=1e-3, rtol=0)


def test_t_of_infinite_degrees_of_freedom_is_the_normal():
    # SciPy fails or gives 0 here.
    out = st.multivariate_t.cdf([0.0, 0.0, 0.0], shape=np.eye(3), df=np.inf, random_state=1)
    np.testing.assert_allclose(out, 0.125, atol=1e-5)
    x, shape = [0.3, -0.2], [[2.0, 0.5], [0.5, 1.0]]
    same(st.multivariate_t.pdf(x, shape=shape, df=np.inf), sp.multivariate_normal.pdf(x, cov=shape))


def test_t_density_of_many_degrees_of_freedom_is_near_the_normal():
    # SciPy loses all digits of the constant here.
    for df, rtol in [(1e15, 1e-13), (1e300, 1e-13)]:
        same(st.multivariate_t.logpdf([0.3, 0.1, 0.1], shape=np.eye(3), df=df),
             sp.multivariate_normal.logpdf([0.3, 0.1, 0.1], cov=np.eye(3)), rtol=rtol)


def test_t_cdf_of_almost_no_degrees_of_freedom_is_a_probability():
    out = st.multivariate_t.cdf([0.3, 0.1, 0.1], shape=np.eye(3), df=1e-320, random_state=1)
    assert 0 <= out <= 1


@pytest.mark.parametrize("maxpts", [1e-300, 0.5, 1, 10, np.inf])
def test_normal_cdf_of_few_or_many_points(maxpts):
    out = st.multivariate_normal.cdf([0.3, 0.3, 0.1], cov=correlations(3, 0.5), maxpts=maxpts, rng=1)
    np.testing.assert_allclose(out, 0.3387, atol=0.2 if maxpts < 100 else 3e-5)


def test_cdf_at_one_number_for_all_dimensions():
    # SciPy takes it for each component; dunnett calls the distribution so.
    shape = correlations(3, 0.5)
    for lower in [None, -np.inf, -2.0]:
        kwds = {"shape": shape, "df": 10, "lower_limit": lower, "random_state": 1}
        np.testing.assert_allclose(st.multivariate_t.cdf([[2.34]], **kwds),
                                   sp.multivariate_t.cdf([[2.34]], **kwds), atol=2e-3)


def test_t_rvs_diagonal():
    same(st.multivariate_t.rvs(1.0, 2.0, 5.0, size=3, random_state=8),
         sp.multivariate_t.rvs(1.0, 2.0, 5.0, size=3, random_state=8))


# -- Covariance --------------------------------------------------------------------------------------------------------

def covariances(module):
    a = np.array([[2.0, 0.3, 0.1], [0.3, 1.5, 0.4], [0.1, 0.4, 1.0]])
    w, v = np.linalg.eigh(a)
    return [module.from_diagonal([1.0, 4.0, 0.0]), module.from_precision(np.linalg.inv(a)),
            module.from_cholesky(np.linalg.cholesky(a)), module.from_eigendecomposition((w, v)),
            module.from_precision(np.linalg.inv(a), a)]


@pytest.mark.parametrize("kind", range(5))
def test_covariance(kind):
    ours, theirs = covariances(st.Covariance)[kind], covariances(sp.Covariance)[kind]
    x = rng.normal(size=(2, 5, 3))
    for name in ["rank", "log_pdet", "covariance", "shape"]:
        same(getattr(ours, name), getattr(theirs, name))
    same(ours.whiten(x), theirs.whiten(x))
    same(ours.colorize(x), theirs.colorize(x))
    same(ours.whiten(x[0, 0]), theirs.whiten(x[0, 0]))
    same(st.multivariate_normal.pdf(x, cov=ours), sp.multivariate_normal.pdf(x, cov=theirs))
    same(st.multivariate_normal.rvs(cov=ours, size=3, random_state=4),
         sp.multivariate_normal.rvs(cov=theirs, size=3, random_state=4))


def test_covariance_cannot_be_made_directly():
    with pytest.raises(NotImplementedError):
        st.Covariance()


# -- shares and counts -------------------------------------------------------------------------------------------------

def test_dirichlet():
    alpha = [0.5, 2.0, 3.5]
    x = [[0.2, 0.1], [0.3, 0.6]]
    for name in ["pdf", "logpdf"]:
        same(getattr(st.dirichlet, name)(x, alpha), getattr(sp.dirichlet, name)(x, alpha))
    for name in ["mean", "var", "cov", "entropy"]:
        same(getattr(st.dirichlet, name)(alpha), getattr(sp.dirichlet, name)(alpha))
        same(getattr(st.dirichlet(alpha), name)(), getattr(sp.dirichlet(alpha), name)())
    same(st.dirichlet.rvs(alpha, size=3, random_state=2), sp.dirichlet.rvs(alpha, size=3, random_state=2))


@pytest.mark.parametrize("n,p", [(8, [0.3, 0.2, 0.5]), ([0, 5, 30], [0.25, 0.75]), (4, [[0.1, 0.9], [0.5, 0.6]]),
                                 (-1, [0.5, 0.5])])
def test_multinomial(n, p):
    x = np.zeros((*np.broadcast_shapes(np.shape(n), np.shape(p)[:-1]), np.shape(p)[-1]), dtype=int)
    x[..., 0] = np.maximum(n, 0)
    for name in ["pmf", "logpmf"]:
        same(getattr(st.multinomial, name)(x, n, p), getattr(sp.multinomial, name)(x, n, p))
    for name in ["mean", "cov", "entropy"]:
        same(getattr(st.multinomial, name)(n, p), getattr(sp.multinomial, name)(n, p), rtol=1e-11, atol=1e-13)


def test_multinomial_rvs():
    same(st.multinomial.rvs(20, [0.2, 0.3, 0.5], size=4, random_state=6),
         sp.multinomial.rvs(20, [0.2, 0.3, 0.5], size=4, random_state=6))


@pytest.mark.parametrize("alpha,n", [([1.0, 2.0, 3.0], 7), ([[0.5, 0.5], [3.0, 1.0]], [4, 0])])
def test_dirichlet_multinomial(alpha, n):
    x = np.zeros((*np.shape(n), np.shape(alpha)[-1]), dtype=int)
    x[..., -1] = n
    for name in ["pmf", "logpmf"]:
        same(getattr(st.dirichlet_multinomial, name)(x, alpha, n), getattr(sp.dirichlet_multinomial, name)(x, alpha, n))
    for name in ["mean", "var", "cov"]:
        same(getattr(st.dirichlet_multinomial, name)(alpha, n), getattr(sp.dirichlet_multinomial, name)(alpha, n))
        same(getattr(st.dirichlet_multinomial(alpha, n), name)(), getattr(sp.dirichlet_multinomial(alpha, n), name)())


@pytest.mark.parametrize("m,n,x", [([10, 20], 12, [8, 4]), ([10, 20], 12, [11, 1]), ([10, 20], 40, [8, 4]),
                                   ([[3, 4], [5, 6]], [2, 3], [[1, 1], [2, 2]]), ([-1, 5], 2, [1, 1]),
                                   ([1, 0], 1, [1, 0]), ([0, 0], 0, [0, 0])])
def test_multivariate_hypergeom(m, n, x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in ["pmf", "logpmf"]:
            same(getattr(st.multivariate_hypergeom, name)(x, m, n),
                 getattr(sp.multivariate_hypergeom, name)(x, m, n), rtol=1e-10)
        for name in ["mean", "var", "cov"]:
            same(getattr(st.multivariate_hypergeom, name)(m, n), getattr(sp.multivariate_hypergeom, name)(m, n))


def test_multivariate_hypergeom_rvs():
    same(st.multivariate_hypergeom.rvs([10, 20, 5], 17, size=5, random_state=3),
         sp.multivariate_hypergeom.rvs([10, 20, 5], 17, size=5, random_state=3))


# -- directions and the normal-inverse-gamma ---------------------------------------------------------------------------

def test_uniform_direction():
    same(st.uniform_direction.rvs(4, size=(2, 3), random_state=1), sp.uniform_direction.rvs(4, size=(2, 3),
                                                                                           random_state=1))
    same(st.uniform_direction(3).rvs(random_state=1), sp.uniform_direction(3).rvs(random_state=1))


def unit(v):
    return np.asarray(v, dtype=float) / np.linalg.norm(v)


@pytest.mark.parametrize("mu,kappa", [([0.6, 0.8], 0.01), ([0.0, -1.0], 30.0), ([1.0, 2.0, 2.0], 5.0),
                                      ([-1.0, 0.0, 0.0], 0.5), ([1.0, 1.0, -1.0, 1.0], 2.0), ([3.0, 0, 0, 4.0], 400.0),
                                      ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 1e4)])
def test_vonmises_fisher(mu, kappa):
    mu = unit(mu)
    x = np.array([unit(rng.normal(size=mu.size)) for _ in range(3)] + [mu])
    for name in ["pdf", "logpdf"]:
        same(getattr(st.vonmises_fisher, name)(x, mu, kappa), getattr(sp.vonmises_fisher, name)(x, mu, kappa),
             rtol=1e-11)
    same(st.vonmises_fisher.entropy(mu, kappa), sp.vonmises_fisher.entropy(mu, kappa), rtol=1e-10, atol=1e-12)
    same(st.vonmises_fisher.rvs(mu, kappa, size=50, random_state=7),
         sp.vonmises_fisher.rvs(mu, kappa, size=50, random_state=7), rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("dim", [2, 3, 7])
@pytest.mark.parametrize("kappa", [1e-300, 1e-8, 1e8, 1e200, np.inf])
def test_vonmises_fisher_extreme_concentrations(dim, kappa):
    mu = unit(np.arange(1, dim + 1))
    out = values(st.vonmises_fisher.rvs(mu, kappa, size=200, random_state=1))
    np.testing.assert_allclose(np.linalg.norm(out, axis=-1), 1.0, rtol=1e-12)
    if kappa >= 1e200:
        np.testing.assert_allclose(out, np.broadcast_to(mu, out.shape), atol=1e-7)
    if kappa <= 1e-8:
        assert np.abs(out.mean(axis=0)).max() < 0.2


@pytest.mark.parametrize("dim", [2, 5, 50])
def test_vonmises_fisher_of_a_huge_concentration(dim):
    # Near its mean the density is that of a normal of variance 1 / kappa in the dim - 1 directions; SciPy gives NaN.
    mu = np.eye(dim)[0]
    for kappa in [1e10, 1e300]:
        peak = (dim - 1) / 2 * np.log(kappa / (2 * np.pi))
        np.testing.assert_allclose(st.vonmises_fisher.logpdf(mu, mu, kappa), peak, rtol=1e-9)
        np.testing.assert_allclose(st.vonmises_fisher.entropy(mu, kappa), (dim - 1) / 2 - peak, rtol=1e-9)


def test_counts_that_do_not_fit_an_integer():
    with pytest.raises(OverflowError):
        st.multinomial.mean(1e300, [0.5, 0.5])
    # Products of the counts that do not fit 64 bits: one draw from 10**18 + 5 things.
    share = 5 / (10**18 + 5)
    np.testing.assert_allclose(values(st.multivariate_hypergeom.cov([10**18, 5], 1)),
                               share * np.array([[1, -1], [-1, 1]]), rtol=1e-12)
    assert values(st.wishart.rvs(3, np.eye(0), size=2)).size == 0


def test_vonmises_fisher_fit():
    x = sp.vonmises_fisher.rvs(unit([1.0, 2.0, 3.0]), 8.0, size=100, random_state=1)
    same(st.vonmises_fisher.fit(x), sp.vonmises_fisher.fit(x), rtol=1e-9)


def test_normal_inverse_gamma_of_one_point():
    """Floats take a path of their own, which must give what arrays do."""
    inf, nan = float("inf"), float("nan")
    shapes = (0.4, 1.5, 2.5, 1.3)
    for x, s2 in [(0.3, 1.2), (1e200, 1.0), (0.3, 1e-320), (0.3, 1e308), (inf, 1.0), (0.3, inf), (nan, 1.0),
                  (0.3, -1.0), (0.3, 0.0)]:
        one = st.normal_inverse_gamma.logpdf(x, s2, *shapes)
        many = st.normal_inverse_gamma.logpdf(nm.asarray([x]), nm.asarray([s2]), *shapes)
        nm.testing.assert_allclose(one, many[0], rtol=1e-13)


def test_normal_inverse_gamma():
    shapes = [0.5, 2.0, 3.0, 4.0]
    x, s2 = [-1.0, 0.5, 2.0], [0.5, 1.0, -1.0]
    for name in ["pdf", "logpdf"]:
        same(getattr(st.normal_inverse_gamma, name)(x, s2, *shapes),
             getattr(sp.normal_inverse_gamma, name)(x, s2, *shapes))
    for name in ["mean", "var"]:
        for a in [3.0, 1.5, 0.5, -1.0]:
            same(getattr(st.normal_inverse_gamma, name)(a=a), getattr(sp.normal_inverse_gamma, name)(a=a))
    same(st.normal_inverse_gamma.rvs(*shapes, size=4, random_state=2),
         sp.normal_inverse_gamma.rvs(*shapes, size=4, random_state=2), rtol=1e-10)


# -- matrices ----------------------------------------------------------------------------------------------------------

def test_matrix_normal():
    mean, rows, cols = rng.normal(size=(2, 3)), positive_definite(2), positive_definite(3)
    x = rng.normal(size=(4, 2, 3))
    for name in ["pdf", "logpdf"]:
        same(getattr(st.matrix_normal, name)(x, mean, rows, cols), getattr(sp.matrix_normal, name)(x, mean, rows, cols))
        same(getattr(st.matrix_normal(mean, rows, cols), name)(x[0]),
             getattr(sp.matrix_normal(mean, rows, cols), name)(x[0]))
    same(st.matrix_normal.entropy(rows, cols), sp.matrix_normal.entropy(rows, cols))
    for size in [1, 3]:
        same(st.matrix_normal.rvs(mean, rows, cols, size=size, random_state=3),
             sp.matrix_normal.rvs(mean, rows, cols, size=size, random_state=3))


@pytest.mark.parametrize("shape", [(2, 3), (3, 2)])
def test_matrix_t(shape):
    m, n = shape
    mean, rows, cols = rng.normal(size=shape), positive_definite(m), positive_definite(n)
    x = rng.normal(size=(4, *shape))
    for name in ["pdf", "logpdf"]:
        same(getattr(st.matrix_t, name)(x, mean, rows, cols, 4.0), getattr(sp.matrix_t, name)(x, mean, rows, cols, 4.0))
        same(getattr(st.matrix_t(mean, rows, cols, 4.0), name)(x[0]),
             getattr(sp.matrix_t(mean, rows, cols, 4.0), name)(x[0]))
    for size in [1, 3]:
        same(st.matrix_t.rvs(mean, rows, cols, 4.0, size=size, random_state=3),
             sp.matrix_t.rvs(mean, rows, cols, 4.0, size=size, random_state=3), rtol=1e-10)


@pytest.mark.parametrize("name", ["wishart", "invwishart"])
@pytest.mark.parametrize("dim,df", [(1, 3.0), (3, 7.5), (4, 9)])
def test_wishart(name, dim, df):
    ours, theirs = getattr(st, name), getattr(sp, name)
    scale = positive_definite(dim)
    x = np.stack([positive_definite(dim) for _ in range(3)], axis=-1)
    for method in ["pdf", "logpdf"]:
        same(getattr(ours, method)(x, df, scale), getattr(theirs, method)(x, df, scale), rtol=1e-11)
        same(getattr(ours(df, scale), method)(x), getattr(theirs(df, scale), method)(x), rtol=1e-11)
    for method in ["mean", "mode", "var", "entropy"]:
        expected = getattr(theirs, method)(df, scale)
        for out in [getattr(ours, method)(df, scale), getattr(ours(df, scale), method)()]:
            if expected is None:
                assert out is None
            else:
                same(out, expected)
    for size in [1, 4, (2, 3)]:
        same(ours.rvs(df, scale, size=size, random_state=5), theirs.rvs(df, scale, size=size, random_state=5),
             rtol=1e-9)


def test_wishart_without_moments():
    assert st.invwishart.mean(2.5, np.eye(2)) is None
    assert st.invwishart.var(5.0, np.eye(2)) is None
    assert st.wishart.mode(1.5, np.eye(2)) is None


@pytest.mark.parametrize("name", ["ortho_group", "special_ortho_group", "unitary_group"])
@pytest.mark.parametrize("dim,size", [(1, 1), (3, 1), (4, 5)])
def test_random_groups(name, dim, size):
    ours = getattr(st, name).rvs(dim, size=size, random_state=9)
    same(ours, getattr(sp, name).rvs(dim, size=size, random_state=9), rtol=1e-10, atol=1e-12)
    same(getattr(st, name)(dim, seed=9).rvs(size=size), ours)


def test_random_correlation():
    eigs = [0.2, 0.5, 1.3, 2.0]
    ours = values(st.random_correlation.rvs(eigs, random_state=4))
    same(ours, sp.random_correlation.rvs(eigs, random_state=4), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(np.diag(ours), 1.0)
    np.testing.assert_allclose(np.linalg.eigvalsh(ours), eigs)
    with pytest.raises(ValueError):
        st.random_correlation.rvs([1.0, 2.0])


TABLES = [([1, 2], [2, 1]), ([3, 0, 4], [2, 2, 3]), ([10, 20, 5], [7, 8, 20]), ([5], [2, 3]), ([2, 3], [5]),
          ([400, 0, 600], [300, 0, 700]), ([10**5, 3 * 10**5], [2 * 10**5, 2 * 10**5]), ([0, 0], [0, 0]), ([], [])]


@pytest.mark.parametrize("row,col", TABLES)
@pytest.mark.parametrize("method", ["boyett", "patefield", None])
def test_random_table_rvs(row, col, method):
    if sum(row) > 10**5 and method == "boyett":
        return
    for seed in [1, 2]:
        ours_state, theirs_state = nm.random.default_rng(seed), np.random.default_rng(seed)
        ours = st.random_table.rvs(row, col, size=6, method=method, random_state=ours_state)
        if len(row) == 1 or len(col) == 1:
            # SciPy's Patefield writes past the table of one column: the table is the sums.
            table = np.outer(row, col) / max(sum(row), 1)
            same(ours, np.broadcast_to(table.astype(int), (6, *table.shape)))
            continue
        same(ours, sp.random_table.rvs(row, col, size=6, method=method, random_state=theirs_state))
        # And the generator is left where SciPy leaves it.
        same(ours_state.random(3), theirs_state.random(3))


def test_random_table_where_scipys_patefield_fails():
    # A first row of zeros left SciPy's table empty.
    same(st.random_table.rvs([0, 5], [0, 5], method="patefield", random_state=1), [[0, 0], [0, 5]])
    for total in [10**13, 2**62]:
        with pytest.raises(ValueError):
            st.random_table.rvs([total, 5], [total, 5], method="patefield")
    table = values(st.random_table.rvs([10**12, 5], [10**12, 5], method="patefield", random_state=1))
    np.testing.assert_array_equal(table.sum(axis=0), [10**12, 5])


def test_random_table_density():
    row, col = [3, 4], [2, 5]
    x = np.array([[[0, 3], [2, 2]], [[1, 2], [1, 3]], [[2, 2], [0, 3]]])
    for name in ["pmf", "logpmf"]:
        same(getattr(st.random_table, name)(x, row, col), getattr(sp.random_table, name)(x, row, col))
        same(getattr(st.random_table(row, col), name)(x[1]), getattr(sp.random_table(row, col), name)(x[1]))
    same(st.random_table.mean(row, col), sp.random_table.mean(row, col))


# -- the mean, variance and standard deviation behind a sample ---------------------------------------------------------

@pytest.mark.parametrize("n", [2, 7, 1000, 1001])
def test_bayes_mvs(n):
    data = rng.normal(3.0, 2.0, size=n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ours, theirs in zip(st.bayes_mvs(data, 0.8), sp.bayes_mvs(data, 0.8), strict=True):
            same(ours.statistic, theirs.statistic, rtol=1e-10)
            same(ours.minmax, theirs.minmax, rtol=1e-10)
        for ours, theirs in zip(st.mvsdist(data), sp.mvsdist(data), strict=True):
            same(ours.var(), theirs.var(), rtol=1e-9)


@pytest.mark.parametrize("data,alpha", [([1.0], 0.9), ([], 0.9), ([1.0, 2.0], 1.0), ([1.0, 2.0], 0.0)])
def test_bayes_mvs_refuses(data, alpha):
    with pytest.raises(ValueError):
        st.bayes_mvs(data, alpha)


# -- what holds for all ------------------------------------------------------------------------------------------------

FROZEN = [
    ("multivariate_normal", ([1.0, 2.0], [[2.0, 0.5], [0.5, 1.0]]), "pdf", [0.0, 1.0]),
    ("multivariate_t", ([1.0, 2.0], [[2.0, 0.5], [0.5, 1.0]], 3.0), "pdf", [0.0, 1.0]),
    ("matrix_normal", (np.eye(2),), "pdf", np.zeros((2, 2))),
    ("matrix_t", (np.eye(2), 1.0, 1.0, 3.0), "pdf", np.zeros((2, 2))),
    ("dirichlet", ([1.0, 2.0],), "pdf", [0.3, 0.7]),
    ("wishart", (3, np.eye(2)), "pdf", np.eye(2)),
    ("invwishart", (3, np.eye(2)), "pdf", np.eye(2)),
    ("multinomial", (3, [0.5, 0.5]), "pmf", [1, 2]),
    ("multivariate_hypergeom", ([3, 4], 2), "pmf", [1, 1]),
    ("dirichlet_multinomial", ([1.0, 2.0], 3), "pmf", [1, 2]),
    ("vonmises_fisher", ([0.6, 0.8], 2.0), "pdf", [1.0, 0.0]),
    ("random_table", ([1, 2], [2, 1]), "pmf", [[1, 0], [1, 1]]),
    ("normal_inverse_gamma", (0.0, 1.0, 2.0, 1.0), "mean", None),
    ("ortho_group", (3,), "rvs", None),
    ("uniform_direction", (3,), "rvs", None),
]


@pytest.mark.parametrize("name,args,method,x", FROZEN)
def test_frozen_distributions_can_be_pickled(name, args, method, x):
    frozen = getattr(st, name)(*args)
    again = pickle.loads(pickle.dumps(frozen))
    if method != "rvs":
        points = () if x is None else (x,)
        same(getattr(again, method)(*points), getattr(frozen, method)(*points))
    pickle.loads(pickle.dumps(getattr(st, name)))


@pytest.mark.parametrize("name,args,method,x", FROZEN)
def test_frozen_random_state(name, args, method, x):
    frozen = getattr(st, name)(*args)
    frozen.random_state = 3
    assert isinstance(frozen.random_state, nm.random.RandomState)


@pytest.mark.parametrize("call", [
    lambda: st.multivariate_normal.rvs(cov=np.eye(2), size=10**15),
    lambda: st.dirichlet.rvs([1.0, 2.0], size=10**15),
    lambda: st.wishart.rvs(3, np.eye(2), size=10**15),
    lambda: st.invwishart.rvs(3, np.eye(2), size=10**15),
    lambda: st.matrix_normal.rvs(np.eye(2), size=10**15),
    lambda: st.matrix_t.rvs(np.eye(2), size=10**15),
    lambda: st.ortho_group.rvs(10**8),
    lambda: st.unitary_group.rvs(3, size=10**15),
    lambda: st.uniform_direction.rvs(10**15),
    lambda: st.vonmises_fisher.rvs([0.0, 0.0, 0.0, 1.0], size=10**15),
    lambda: st.random_table.rvs([10**15], [10**15], method="boyett"),
    lambda: st.random_table.rvs([2, 2], [2, 2], size=10**15),
    lambda: st.multinomial.entropy(10**15, [0.5, 0.5]),
])
def test_huge_sizes(call):
    with pytest.raises((MemoryError, ValueError)):
        call()
