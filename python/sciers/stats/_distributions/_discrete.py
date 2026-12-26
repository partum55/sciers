"""The discrete distributions. Their functions are in the Rust core; here are their parameters and their samplers."""

import numers as _nm

from ... import special as _special
from ..._sciers import _stats_distributions
from ._core import call, from_core
from ._infrastructure import _isintegral, _ShapeInfo, _vectorize_rvs_over_shapes, rv_discrete, rv_discrete_frozen

__all__ = ["bernoulli", "betabinom", "betanbinom", "binom", "boltzmann", "dlaplace", "geom", "hypergeom", "logser",
           "nbinom", "nchypergeom_fisher", "nchypergeom_wallenius", "nhypergeom", "planck", "poisson",
           "poisson_binom", "randint", "skellam", "yulesimon", "zipf", "zipfian"]


def _count(name, upper=_nm.inf):
    return _ShapeInfo(name, True, (0, upper), (True, False))


def _positive(name):
    return _ShapeInfo(name, False, (0, _nm.inf), (False, False))


def _probability():
    return _ShapeInfo("p", False, (0, 1), (True, True))


def _integers(n):
    if not _nm.all(n == _nm.floor(n)):
        raise ValueError("`n` must be integral.")
    return _nm.asarray(n).astype(_nm.int64)


@from_core("n p", without="_entropy")
class binom_gen(rv_discrete):
    """The number of successes of ``n`` tries that succeed with probability ``p``."""

    def _shape_info(self):
        return [_count("n"), _probability()]

    def _rvs(self, n, p, size=None, random_state=None):
        return random_state.binomial(_integers(n), p, size)

    def _argcheck(self, n, p):
        return (n >= 0) & _isintegral(n) & (p >= 0) & (p <= 1)

    def _get_support(self, n, p):
        return self.a, n


binom = binom_gen(name="binom")


@from_core("p")
class bernoulli_gen(binom_gen):
    """The Bernoulli distribution: one try that succeeds with probability ``p``."""

    def _shape_info(self):
        return [_probability()]

    def _rvs(self, p, size=None, random_state=None):
        return binom_gen._rvs(self, 1, p, size=size, random_state=random_state)

    def _argcheck(self, p):
        return (p >= 0) & (p <= 1)

    def _get_support(self, p):
        return self.a, self.b


bernoulli = bernoulli_gen(b=1, name="bernoulli")


@from_core("n a b", without="_entropy")
class betabinom_gen(rv_discrete):
    """A binomial variable whose probability has the beta distribution ``(a, b)``."""

    def _shape_info(self):
        return [_count("n"), _positive("a"), _positive("b")]

    def _rvs(self, n, a, b, size=None, random_state=None):
        p = random_state.beta(a, b, size)
        return random_state.binomial(_integers(n), p, size)

    def _get_support(self, n, a, b):
        return 0, n

    def _argcheck(self, n, a, b):
        return (n >= 0) & _isintegral(n) & (a > 0) & (b > 0)


betabinom = betabinom_gen(name="betabinom")


@from_core("n p", without="_entropy")
class nbinom_gen(rv_discrete):
    """The number of failures before the ``n``-th success."""

    def _shape_info(self):
        return [_count("n"), _probability()]

    def _rvs(self, n, p, size=None, random_state=None):
        return random_state.negative_binomial(n, p, size)

    def _argcheck(self, n, p):
        return (n > 0) & (p > 0) & (p <= 1)


nbinom = nbinom_gen(name="nbinom")


@from_core("n a b", without="_entropy")
class betanbinom_gen(rv_discrete):
    """A negative binomial variable whose probability has the beta distribution ``(a, b)``."""

    def _shape_info(self):
        return [_count("n"), _positive("a"), _positive("b")]

    def _rvs(self, n, a, b, size=None, random_state=None):
        p = random_state.beta(a, b, size)
        return random_state.negative_binomial(n, p, size)

    def _argcheck(self, n, a, b):
        return (n >= 0) & _isintegral(n) & (a > 0) & (b > 0)


betanbinom = betanbinom_gen(name="betanbinom")


@from_core("p")
class geom_gen(rv_discrete):
    """The number of tries to the first success."""

    def _shape_info(self):
        return [_probability()]

    def _rvs(self, p, size=None, random_state=None):
        res = _nm.asarray(random_state.geometric(p, size=size))
        return _nm.where(res < 0, _nm.iinfo(res.dtype).max, res)

    def _argcheck(self, p):
        return (p <= 1) & (p > 0)


geom = geom_gen(a=1, name="geom", longname="A geometric")


@from_core("M n N")
class hypergeom_gen(rv_discrete):
    """The number of successes in ``N`` draws without replacement from ``M`` objects, ``n`` of them successes."""

    def _shape_info(self):
        return [_count("M"), _count("n"), _count("N")]

    def _rvs(self, M, n, N, size=None, random_state=None):
        return random_state.hypergeometric(n, M - n, N, size=size)

    def _get_support(self, M, n, N):
        return _nm.maximum(N - (M - n), 0), _nm.minimum(n, N)

    def _argcheck(self, M, n, N):
        cond = (M > 0) & (n >= 0) & (N >= 0) & (n <= M) & (N <= M)
        return cond & _isintegral(M) & _isintegral(n) & _isintegral(N)


hypergeom = hypergeom_gen(name="hypergeom")


@from_core("M n r", without="_entropy")
class nhypergeom_gen(rv_discrete):
    """The number of successes drawn before the ``r``-th failure, from ``M`` objects, ``n`` of them successes."""

    def _shape_info(self):
        return [_count("M"), _count("n"), _count("r")]

    def _get_support(self, M, n, r):
        return 0, n

    def _argcheck(self, M, n, r):
        cond = (n >= 0) & (n <= M) & (r >= 0) & (r <= M - n)
        return cond & _isintegral(M) & _isintegral(n) & _isintegral(r)

    def _rvs(self, M, n, r, size=None, random_state=None):
        @_vectorize_rvs_over_shapes
        def one(M, n, r, size, random_state):
            values = self._ppf(random_state.uniform(size=size), M, n, r).astype(_nm.int64)
            return values.item() if size is None else values

        return one(M, n, r, size=size, random_state=random_state)

    def _stats(self, M, n, r):
        mu, var, _, _ = call("nhypergeom", "stats", M, n, r)
        return mu, var, None, None


nhypergeom = nhypergeom_gen(name="nhypergeom")


@from_core("p", without="_entropy")
class logser_gen(rv_discrete):
    """The logarithmic series distribution."""

    def _shape_info(self):
        return [_probability()]

    def _rvs(self, p, size=None, random_state=None):
        return random_state.logseries(p, size=size)

    def _argcheck(self, p):
        return (p > 0) & (p < 1)


logser = logser_gen(a=1, name="logser", longname="A logarithmic")


@from_core("mu", without="_entropy")
class poisson_gen(rv_discrete):
    """The number of events in a unit of time, of ``mu`` expected."""

    def _shape_info(self):
        return [_ShapeInfo("mu", False, (0, _nm.inf), (True, False))]

    def _argcheck(self, mu):
        return mu >= 0

    def _rvs(self, mu, size=None, random_state=None):
        return random_state.poisson(mu, size)


poisson = poisson_gen(name="poisson", longname="A Poisson")


@from_core("lambda_")
class planck_gen(rv_discrete):
    """Planck's discrete exponential distribution."""

    def _shape_info(self):
        return [_positive("lambda_")]

    def _argcheck(self, lambda_):
        return lambda_ > 0

    def _rvs(self, lambda_, size=None, random_state=None):
        return random_state.geometric(-_nm.expm1(-lambda_), size=size) - 1.0


planck = planck_gen(a=0, name="planck", longname="A discrete exponential ")


@from_core("lambda_ N", without="_entropy")
class boltzmann_gen(rv_discrete):
    """Planck's distribution cut to the ``N`` values from 0."""

    def _shape_info(self):
        return [_positive("lambda_"), _ShapeInfo("N", True, (0, _nm.inf), (False, False))]

    def _argcheck(self, lambda_, N):
        return (lambda_ > 0) & (N > 0) & _isintegral(N)

    def _get_support(self, lambda_, N):
        return self.a, N - 1


boltzmann = boltzmann_gen(name="boltzmann", a=0, longname="A truncated discrete exponential ")


def _integers_in(random_state, low, high, size):
    """Uniform whole numbers from ``low`` to before ``high``, with either kind of generator."""
    draw = getattr(random_state, "integers", None) or random_state.randint
    return draw(low, high, size=size)


@from_core("low high")
class randint_gen(rv_discrete):
    """The uniform distribution of the whole numbers from ``low`` to before ``high``."""

    def _shape_info(self):
        return [_ShapeInfo("low", True, (-_nm.inf, _nm.inf), (False, False)),
                _ShapeInfo("high", True, (-_nm.inf, _nm.inf), (False, False))]

    def _argcheck(self, low, high):
        return (high > low) & _isintegral(low) & _isintegral(high)

    def _get_support(self, low, high):
        return low, high - 1

    def _rvs(self, low, high, size=None, random_state=None):
        if _nm.asarray(low).size == 1 and _nm.asarray(high).size == 1:
            return _integers_in(random_state, low, high, size)
        if size is not None:
            low = _nm.broadcast_to(low, size)
            high = _nm.broadcast_to(high, size)
        draw = _nm.vectorize(lambda a, b: _integers_in(random_state, a, b, None), otypes=[_nm.int64])
        return draw(low, high)


randint = randint_gen(name="randint", longname="A discrete uniform (random integer)")


@from_core("a", without="_stats _entropy")
class zipf_gen(rv_discrete):
    """Zipf's distribution, whose probabilities fall as ``k**-a``."""

    def _shape_info(self):
        return [_ShapeInfo("a", False, (1, _nm.inf), (False, False))]

    def _rvs(self, a, size=None, random_state=None):
        return random_state.zipf(a, size=size)

    def _argcheck(self, a):
        return a > 1

    def _munp(self, n, a):
        a, n = _nm.broadcast_arrays(a, n)
        out = _nm.full(a.shape, _nm.inf)
        finite = _nm.asarray(a > n + 1)
        out[finite] = _special.zeta(a[finite] - n[finite], 1) / _special.zeta(a[finite], 1)
        return out


zipf = zipf_gen(a=1, name="zipf", longname="A Zipf")


@from_core("a n", without="_entropy")
class zipfian_gen(rv_discrete):
    """Zipf's distribution of the values 1 to ``n``."""

    def _shape_info(self):
        return [_ShapeInfo("a", False, (0, _nm.inf), (True, False)),
                _ShapeInfo("n", True, (0, _nm.inf), (False, False))]

    def _argcheck(self, a, n):
        return (a >= 0) & (n == _nm.clip(n, 1, 2**31 - 1).astype(_nm.int64))

    def _get_support(self, a, n):
        return 1, _nm.floor(n)


zipfian = zipfian_gen(a=1, name="zipfian", longname="A Zipfian")


@from_core("a")
class dlaplace_gen(rv_discrete):
    """The symmetric discrete Laplace distribution."""

    def _shape_info(self):
        return [_positive("a")]

    def _rvs(self, a, size=None, random_state=None):
        p = -_nm.expm1(-_nm.asarray(a))
        x = random_state.geometric(p, size=size)
        return x - random_state.geometric(p, size=size)


dlaplace = dlaplace_gen(a=-_nm.inf, name="dlaplace", longname="A discrete Laplacian")


class poisson_binomial_frozen(rv_discrete_frozen):
    """The Poisson binomial distribution with its probabilities and location fixed."""

    def __init__(self, dist, *args, **kwds):
        self.args = args
        self.kwds = kwds
        self.dist = dist.__class__(**dist._updated_ctor_param())
        self.dist._take_probabilities()
        shapes, _, _ = self.dist._parse_args(*args, **kwds)
        self.a, self.b = self.dist._get_support(*shapes)

    def expect(self, func=None, lb=None, ub=None, conditional=False, **kwds):
        _, loc, _ = self.dist._parse_args(*self.args, **self.kwds)
        return self.dist.expect(func, self.args, loc, lb, ub, conditional, **kwds)


# The parsers of arguments: the probabilities are the last axis of one array.
def _parse_args_rvs(self, p, loc=0, size=None):
    return tuple(_nm.moveaxis(_nm.asarray(p), -1, 0)), loc, 1.0, size


def _parse_args_stats(self, p, loc=0, moments="mv"):
    return tuple(_nm.moveaxis(_nm.asarray(p), -1, 0)), loc, 1.0, moments


def _parse_args(self, p, loc=0):
    return tuple(_nm.moveaxis(_nm.asarray(p), -1, 0)), loc, 1.0


class poisson_binom_gen(rv_discrete):
    """The number of successes of independent tries that succeed with the probabilities ``p``."""

    def _shape_info(self):
        return []

    def _take_probabilities(self):
        for f in (_parse_args_rvs, _parse_args_stats, _parse_args):
            setattr(self, f.__name__, f.__get__(self, type(self)))

    def _attach_methods(self):
        super()._attach_methods()
        self._take_probabilities()

    def _argcheck(self, *args):
        p = _nm.stack(args, axis=0)
        return _nm.all((0 <= p) & (p <= 1), axis=0)

    def _rvs(self, *args, size=None, random_state=None):
        p = _nm.stack(args, axis=-1)
        size = p.shape if size is None else (size, 1) if _nm.isscalar(size) else tuple(size) + (1,)
        size = _nm.broadcast_shapes(p.shape, size)
        return bernoulli._rvs(p, size=size, random_state=random_state).sum(axis=-1)

    def _get_support(self, *args):
        return 0, len(args)

    def _sum(self, k, args, cumulative):
        k, *args = _nm.broadcast_arrays(_nm.atleast_1d(k), *args)
        p = _nm.stack(args, axis=-1).astype(_nm.float64)
        return _stats_distributions.poisson_binom(k.astype(_nm.float64).ravel(), p.reshape(k.size, len(args)),
                                                     cumulative).reshape(k.shape)

    def _pmf(self, k, *args):
        return self._sum(k, args, False)

    def _cdf(self, k, *args):
        return self._sum(k, args, True)

    def _stats(self, *args, **kwds):
        p = _nm.stack(args, axis=0)
        return _nm.sum(p, axis=0), _nm.sum(p * (1 - p), axis=0), None, None

    def __call__(self, *args, **kwds):
        return poisson_binomial_frozen(self, *args, **kwds)

    def freeze(self, *args, **kwds):
        return poisson_binomial_frozen(self, *args, **kwds)


poisson_binom = poisson_binom_gen(name="poisson_binom", longname="A Poisson binomial", shapes="p")


@from_core("mu1 mu2", without="_entropy")
class skellam_gen(rv_discrete):
    """The difference of two Poisson variables."""

    def _shape_info(self):
        return [_positive("mu1"), _positive("mu2")]

    def _rvs(self, mu1, mu2, size=None, random_state=None):
        return random_state.poisson(mu1, size) - random_state.poisson(mu2, size)


skellam = skellam_gen(a=-_nm.inf, name="skellam", longname="A Skellam")


@from_core("alpha", without="_entropy")
class yulesimon_gen(rv_discrete):
    """The Yule-Simon distribution."""

    def _shape_info(self):
        return [_positive("alpha")]

    def _pmf(self, k, alpha):
        # Also between the integers, for sums that take a tail from the integral; ``pmf`` gives 0 there.
        return alpha * _special.beta(k, alpha + 1)

    def _rvs(self, alpha, size=None, random_state=None):
        e1 = random_state.standard_exponential(size)
        e2 = random_state.standard_exponential(size)
        return _nm.ceil(-e1 / _nm.log1p(-_nm.exp(-e2 / alpha)))

    def _argcheck(self, alpha):
        return alpha > 0


yulesimon = yulesimon_gen(name="yulesimon", a=1)


class _nchypergeom_gen(rv_discrete):
    """What the noncentral hypergeometric distributions share."""

    def _shape_info(self):
        return [_count("M"), _count("n"), _count("N"), _positive("odds")]

    def _get_support(self, M, n, N, odds):
        return _nm.maximum(0, N - (M - n)), _nm.minimum(N, n)

    def _argcheck(self, M, n, N, odds):
        M, n, N, odds = (_nm.asarray(v) for v in (M, n, N, odds))
        cond = (M >= 0) & _isintegral(M) & (n >= 0) & _isintegral(n) & (N >= 0) & _isintegral(N)
        return cond & (odds > 0) & (N <= M) & (n <= M)

    def _rvs(self, M, n, N, odds, size=None, random_state=None):
        # By inversion: SciPy's samplers are not to be used outside of it, so a seed gives other samples.
        @_vectorize_rvs_over_shapes
        def one(M, n, N, odds, size, random_state):
            values = self._ppf(random_state.uniform(size=size), M, n, N, odds).astype(_nm.int64)
            return values.item() if size is None else values

        return one(M, n, N, odds, size=size, random_state=random_state)


@from_core("M n N odds", without="_entropy")
class nchypergeom_fisher_gen(_nchypergeom_gen):
    """Fisher's noncentral hypergeometric distribution."""

    def _stats(self, M, n, N, odds):
        mu, var, _, _ = call("nchypergeom_fisher", "stats", M, n, N, odds)
        return mu, var, None, None


@from_core("M n N odds", without="_entropy")
class nchypergeom_wallenius_gen(_nchypergeom_gen):
    """Wallenius' noncentral hypergeometric distribution."""

    def _stats(self, M, n, N, odds):
        mu, var, _, _ = call("nchypergeom_wallenius", "stats", M, n, N, odds)
        return mu, var, None, None


nchypergeom_fisher = nchypergeom_fisher_gen(name="nchypergeom_fisher",
                                            longname="A Fisher's noncentral hypergeometric")
nchypergeom_wallenius = nchypergeom_wallenius_gen(name="nchypergeom_wallenius",
                                                  longname="A Wallenius' noncentral hypergeometric")
