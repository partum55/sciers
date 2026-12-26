"""Tests of normality and of goodness of fit."""

import warnings

import numers as _nm

from ... import special
from ..._sciers import _stats_statistics as _rs
from . import _axis
from ._resampling import MonteCarloMethod, permutation_test
from ._result import SignificanceResult, bunch, code, renamed_method, samples_of

__all__ = ["anderson", "anderson_ksamp", "chisquare", "cramervonmises", "cramervonmises_2samp", "epps_singleton_2samp",
           "jarque_bera", "ks_1samp", "ks_2samp", "kstest", "kurtosistest", "normaltest", "power_divergence",
           "shapiro", "skewtest"]

_NEARLY, _UNEQUAL, _TOO_LARGE = 128, 8, 16
_LAMBDAS = {"pearson": 1, "log-likelihood": 0, "freeman-tukey": -0.5, "mod-log-likelihood": -1, "neyman": -2,
            "cressie-read": 2 / 3}
_KS_METHODS = {"auto": 0, "exact": 1, "asymp": 2, "approx": 0}

SkewtestResult = bunch("SkewtestResult", "statistic pvalue")
KurtosistestResult = bunch("KurtosistestResult", "statistic pvalue")
NormaltestResult = bunch("NormaltestResult", "statistic pvalue")
ShapiroResult = bunch("ShapiroResult", "statistic pvalue")
Power_divergenceResult = bunch("Power_divergenceResult", "statistic pvalue")
KstestResult = bunch("KstestResult", "statistic pvalue", "statistic_location statistic_sign")
CramerVonMisesResult = bunch("CramerVonMisesResult", "statistic pvalue")
AndersonResult = bunch("AndersonResult", "statistic critical_values significance_level", "fit_result")
Anderson_ksampResult = bunch("Anderson_ksampResult", "statistic critical_values pvalue", "significance_level")
Epps_Singleton_2sampResult = bunch("Epps_Singleton_2sampResult", "statistic pvalue")
FitParams = bunch("FitParams", "loc scale")


def _test(name, samples, params=(), *, axis=0, nan_policy="propagate", keepdims=False, dtype=None, outputs=2,
          warn=True, ndim=None):
    return _axis.reduce(name, samples, params, axis=axis, nan_policy=nan_policy, keepdims=keepdims, dtype=dtype,
                        outputs=outputs, warn=warn, ndim=ndim)


def _one_sample(name, a, params, axis, nan_policy, keepdims):
    (a,), dtype = samples_of((a,))
    values, _ = _test(name, [a], params, axis=axis, nan_policy=nan_policy, keepdims=keepdims, dtype=dtype)
    return values


def skewtest(a, axis=0, nan_policy="propagate", alternative="two-sided", *, keepdims=False):
    """The test that a sample of 8 values or more has the skewness of a normal distribution."""
    return SkewtestResult(*_one_sample("skewtest", a, [code(alternative)], axis, nan_policy, keepdims))


def kurtosistest(a, axis=0, nan_policy="propagate", alternative="two-sided", *, keepdims=False):
    """The test that a sample of 5 values or more has the kurtosis of a normal distribution."""
    return KurtosistestResult(*_one_sample("kurtosistest", a, [code(alternative)], axis, nan_policy, keepdims))


def normaltest(a, axis=0, nan_policy="propagate", *, keepdims=False):
    """D'Agostino and Pearson's test of normality, from the skewness and the kurtosis."""
    return NormaltestResult(*_one_sample("normaltest", a, [], axis, nan_policy, keepdims))


def jarque_bera(x, *, axis=None, nan_policy="propagate", keepdims=False):
    """Jarque and Bera's test of normality."""
    return SignificanceResult(*_one_sample("jarque_bera", x, [], axis, nan_policy, keepdims))


def shapiro(x, *, axis=None, nan_policy="propagate", keepdims=False):
    """Shapiro and Wilk's test of normality, by the approximations of Royston."""
    (x,), dtype = samples_of((x,))
    n = x.size if axis is None else (x.shape[axis] if x.ndim and -x.ndim <= axis < x.ndim else 0)
    if n > 5000:
        warnings.warn(f"scipy.stats.shapiro: For N > 5000, computed p-value may not be accurate. Current N is {n}.",
                      stacklevel=2)
    (w, p), _ = _test("shapiro", [x], axis=axis, nan_policy=nan_policy, keepdims=keepdims, dtype=dtype)
    return ShapiroResult(w, p)


def _power(f_obs, f_exp, ddof, axis, lambda_, check, nan_policy, keepdims):
    if isinstance(lambda_, str):
        if lambda_ not in _LAMBDAS:
            names = repr(list(_LAMBDAS))[1:-1]
            raise ValueError(f"invalid string for lambda_: {lambda_!r}. Valid strings are {names}")
        lambda_ = _LAMBDAS[lambda_]
    elif lambda_ is None:
        lambda_ = 1
    samples, dtype = samples_of((f_obs,) if f_exp is None else (f_obs, f_exp))
    rtol = _axis.eps(dtype) ** 0.5
    params = [lambda_, 0, rtol if check else _nm.nan]
    (statistic, p, count), flags = _test("power_divergence", samples, params, axis=axis, nan_policy=nan_policy,
                                         keepdims=keepdims, dtype=_nm.float64, outputs=3, warn=False)
    if flags & _UNEQUAL:
        raise ValueError("For each axis slice, the sum of the observed frequencies must agree with the sum of the "
                         f"expected frequencies to a relative tolerance of {rtol}")
    if _nm.any(_nm.asarray(ddof) != 0):
        # ``ddof`` may broadcast with the statistics.
        p = special.chdtrc(count - 1 - _nm.asarray(ddof), statistic)
    statistic, p = (_axis.scalar(_nm.asarray(v).astype(dtype)) for v in (statistic, p))
    return Power_divergenceResult(statistic, p)


def power_divergence(f_obs, f_exp=None, ddof=0, axis=0, lambda_=None, *, nan_policy="propagate", keepdims=False):
    """The Cressie-Read power divergence of observed from expected frequencies, and its p-value by chi square."""
    return _power(f_obs, f_exp, ddof, axis, lambda_, True, nan_policy, keepdims)


def chisquare(f_obs, f_exp=None, ddof=0, axis=0, *, sum_check=True, nan_policy="propagate", keepdims=False):
    """Pearson's chi square test of observed against expected frequencies (equal ones without ``f_exp``)."""
    return _power(f_obs, f_exp, ddof, axis, "pearson", sum_check, nan_policy, keepdims)


def _alternative(alternative):
    name = {"t": "two-sided", "g": "greater", "l": "less"}.get(alternative.lower()[:1], alternative)
    return name, code(name)


def _cdf_of(cdf):
    if not isinstance(cdf, str):
        return cdf
    if cdf == "norm":
        def normal(x, loc=0, scale=1):
            return special.ndtr((x - loc) / scale)
        return normal
    from ... import stats

    if cdf not in getattr(stats, "__all__", ()):
        raise NotImplementedError(f"the distribution {cdf!r} is not supported yet")
    return getattr(stats, cdf).cdf


def _ks(samples, params, axis, nan_policy, keepdims, dtype):
    values, flags = _test(params[0], samples, params[1], axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                          dtype=_nm.float64, outputs=4)
    d, p, location, sign = values
    d, p, location = (_axis.scalar(_nm.asarray(v).astype(dtype)) for v in (d, p, location))
    sign = _nm.asarray(sign)
    # A NaN, of a sample that holds one, has no integer.
    sign = _axis.scalar(sign if _nm.isnan(sign).any() else sign.astype(_nm.int8))
    return KstestResult(d, p, statistic_location=location, statistic_sign=sign), flags


def ks_1samp(x, cdf, args=(), alternative="two-sided", method="auto", *, axis=0, nan_policy="propagate",
             keepdims=False, **renamed):
    """Kolmogorov and Smirnov's test that ``x`` comes from the continuous distribution ``cdf``."""
    method = renamed_method("ks_1samp", method, renamed)
    if method not in _KS_METHODS:
        raise ValueError(f"Invalid value for method: {method!r}. Must be one of 'auto', 'exact', 'approx', 'asymp'.")
    _, number = _alternative(alternative)
    (x,), dtype = samples_of((x,))
    # The core sorts the pairs of the values and their probabilities.
    values = _nm.asarray(_cdf_of(cdf)(x, *args))
    result, _ = _ks([x, values], ("ks_1samp", [number, _KS_METHODS[method], method == "approx"]), axis, nan_policy,
                    keepdims, dtype)
    return result


def ks_2samp(data1, data2, alternative="two-sided", method="auto", *, axis=0, nan_policy="propagate",
             keepdims=False, **renamed):
    """Kolmogorov and Smirnov's test that two samples come from one continuous distribution."""
    method = renamed_method("ks_2samp", method, renamed)
    if method not in ("auto", "exact", "asymp"):
        raise ValueError(f"Invalid value for mode: {method}")
    _, number = _alternative(alternative)
    (data1, data2), dtype = samples_of((data1, data2))
    result, flags = _ks([data1, data2], ("ks_2samp", [number, _KS_METHODS[method]]), axis, nan_policy, keepdims,
                        dtype)
    if flags & _TOO_LARGE:
        warnings.warn("ks_2samp: Exact calculation unsuccessful. Switching to method=asymp.", RuntimeWarning,
                      stacklevel=2)
    return result


def kstest(rvs, cdf, args=(), N=20, alternative="two-sided", method="auto", *, axis=0, nan_policy="propagate",
           keepdims=False, **renamed):
    """:func:`ks_1samp` if ``cdf`` is a distribution function or its name, :func:`ks_2samp` if it is a sample."""
    method = renamed_method("kstest", method, renamed)
    if alternative == "two_sided":
        alternative = "two-sided"
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"Unexpected alternative: {alternative}")
    if isinstance(rvs, str):
        from ... import stats

        if rvs not in getattr(stats, "__all__", ()):
            raise NotImplementedError(f"random values of the distribution {rvs!r} are not supported yet")
        rvs = getattr(stats, rvs).rvs
    if callable(rvs):
        rvs = rvs(*args, size=N)
    kwargs = {"alternative": alternative, "method": method, "axis": axis, "nan_policy": nan_policy,
              "keepdims": keepdims}
    if isinstance(cdf, str) or callable(cdf):
        return ks_1samp(rvs, cdf, args, **kwargs)
    return ks_2samp(rvs, cdf, **kwargs)


def cramervonmises(rvs, cdf, args=(), *, axis=0, nan_policy="propagate", keepdims=False):
    """Cramér and von Mises' test that a sample comes from the continuous distribution ``cdf``."""
    (x,), dtype = samples_of((rvs,))
    x = _nm.atleast_1d(x)
    values = _nm.asarray(_cdf_of(cdf)(x, *args))
    (w, p), _ = _test("cramervonmises", [values], axis=axis, nan_policy=nan_policy, keepdims=keepdims, dtype=dtype)
    return CramerVonMisesResult(w, p)


def cramervonmises_2samp(x, y, method="auto", *, axis=0, nan_policy="propagate", keepdims=False):
    """Cramér and von Mises' test that two samples come from one continuous distribution."""
    if method not in ("auto", "exact", "asymptotic"):
        raise ValueError("method must be either auto, exact or asymptotic.")
    (x, y), dtype = samples_of((x, y))
    x, y = _nm.atleast_1d(x), _nm.atleast_1d(y)
    (t, p), flags = _test("cramervonmises_2samp", [x, y], [_KS_METHODS.get(method, 2)], axis=axis,
                          nan_policy=nan_policy, keepdims=keepdims, dtype=dtype)
    if flags & _TOO_LARGE:
        raise MemoryError("the samples are too large for the exact distribution")
    return CramerVonMisesResult(t, p)


class _AndersonFit:
    """The distribution that :func:`anderson` fitted: its parameters."""

    def __init__(self, params):
        self.params = params
        self.success = True
        self.message = "`anderson` successfully fit the distribution to the data."

    def __repr__(self):
        return f"FitResult(params={self.params!r}, success={self.success}, message={self.message!r})"


# the critical values of Lockhart and Stephens (1994) for the Weibull distribution of shape `m`, from SciPy: a row for
# each `1 / m` of 0, 0.05, ..., 0.5, a column for each of the levels
_WEIBULL_CRITICAL = ((0.292, 0.395, 0.467, 0.522, 0.617, 0.711, 0.836, 0.931),
                     (0.295, 0.399, 0.471, 0.527, 0.623, 0.719, 0.845, 0.941),
                     (0.298, 0.403, 0.476, 0.534, 0.631, 0.728, 0.856, 0.954),
                     (0.301, 0.408, 0.483, 0.541, 0.640, 0.738, 0.869, 0.969),
                     (0.305, 0.414, 0.490, 0.549, 0.650, 0.751, 0.885, 0.986),
                     (0.309, 0.421, 0.498, 0.559, 0.662, 0.765, 0.902, 1.007),
                     (0.314, 0.429, 0.508, 0.570, 0.676, 0.782, 0.923, 1.030),
                     (0.320, 0.438, 0.519, 0.583, 0.692, 0.802, 0.947, 1.057),
                     (0.327, 0.448, 0.532, 0.598, 0.711, 0.824, 0.974, 1.089),
                     (0.334, 0.469, 0.547, 0.615, 0.732, 0.850, 1.006, 1.125),
                     (0.342, 0.472, 0.563, 0.636, 0.757, 0.879, 1.043, 1.167))
_WEIBULL_LEVELS = (0.5, 0.75, 0.85, 0.9, 0.95, 0.975, 0.99, 0.995)
_WeibullParams = bunch("FitParams", "c loc scale")


def _anderson_weibull(x):
    """The statistic of :func:`anderson` for ``"weibull_min"``, its critical values and the fitted parameters."""
    from ... import optimize, stats

    n = x.size
    if n < 10:
        warnings.warn("Critical values of the test statistic are given for the asymptotic distribution. These may not "
                      "be accurate for samples with fewer than 10 observations. Consider using "
                      "`scipy.stats.monte_carlo_test`.", stacklevel=3)
    m, u, _ = stats.weibull_min.fit(x)
    advice = ("Maximum likelihood estimation is known to be challenging for the three-parameter Weibull distribution. "
              "Consider performing a custom goodness-of-fit test using `scipy.stats.monte_carlo_test`.")
    if _nm.allclose(u, _nm.min(x)) or m < 1:
        raise ValueError("Maximum likelihood estimation has converged to a solution in which the location is equal to "
                         "the minimum of the data, the shape parameter is less than 2, or both. The table of critical "
                         "values in [7] does not include this case. " + advice)

    def conditions(p):  # the derivatives by shape and location, with the best scale
        m, u = p
        d = x - u
        powers = d**m
        return [1 / m - (powers * _nm.log(d)).sum() / powers.sum() + _nm.log(d).sum() / n,
                (m - 1) / m * (d**-1.0).sum() - n * (d**(m - 1)).sum() / powers.sum()]

    failed = ("An error occurred while fitting the Weibull distribution to the data, so `anderson` cannot continue. "
              + advice)
    try:
        with _nm.errstate(over="raise", invalid="raise"):
            root = optimize.root(conditions, [m, u])
    except (FloatingPointError, ValueError) as error:
        raise ValueError(failed) from error
    if not root.success:
        raise ValueError(failed)
    m, u = root.x
    s = (((x - u)**m).sum() / n)**(1 / m)
    y = _nm.sort(x)
    logcdf, logsf = stats.weibull_min.logcdf(y, m, u, s), stats.weibull_min.logsf(y, m, u, s)
    statistic = -n - ((2 * _nm.arange(1, n + 1) - 1.0) / n * (logcdf + logsf[::-1])).sum()
    grid = _nm.linspace(0, 0.5, len(_WEIBULL_CRITICAL))
    critical = _nm.asarray([_nm.interp(1 / m, grid, column) for column in _nm.asarray(_WEIBULL_CRITICAL).T])
    # rounded up, so as to reject no sooner than the table does
    return statistic, _nm.round(critical + 0.0005, decimals=3), _WeibullParams(m, u, s)


def anderson(x, dist="norm", *, method=None):
    """The Anderson-Darling statistic of ``x`` against a fitted distribution: ``"norm"``, ``"expon"``, ``"logistic"``,
    ``"gumbel_r"``, ``"gumbel_l"`` (``"gumbel"``, ``"extreme1"``) or ``"weibull_min"``.

    With ``method="interpolate"`` the result has a p-value read from the critical values; without it, the critical
    values and their significance levels.
    """
    dist = dist.lower()
    if dist in ("extreme1", "gumbel"):
        dist = "gumbel_l"
    if dist not in ("norm", "expon", "gumbel_l", "gumbel_r", "logistic", "weibull_min"):
        raise ValueError("Invalid distribution; dist must be in {'norm', 'expon', 'gumbel_l', 'gumbel_r', 'logistic', "
                         "'weibull_min'}.")
    simulated = isinstance(method, MonteCarloMethod)
    if not simulated and method not in (None, "interpolate"):
        raise ValueError("`method` must be either 'interpolate' or an instance of `MonteCarloMethod`.")
    if _nm.ma.isMaskedArray(x):
        x = x.compressed()
    x = _nm.asarray(x, dtype=_nm.float64)
    if x.ndim != 1:
        raise ValueError("`x` must be one-dimensional")
    if x.size == 0:
        raise ValueError("`x` must not be empty")
    if dist == "weibull_min":
        statistic, critical, params = _anderson_weibull(x)
        levels = _nm.asarray(_WEIBULL_LEVELS)
        probabilities = 1 - levels
    else:
        statistic, loc, scale, critical, levels = _rs.anderson(x.tolist(), dist)
        critical, levels = _nm.asarray(critical), _nm.asarray(levels)
        probabilities, params = levels / 100, FitParams(loc, scale)
    statistic = _nm.float64(statistic)
    if simulated:
        return SignificanceResult(statistic, _anderson_simulated(x, dist, method))
    if method == "interpolate":
        return SignificanceResult(statistic, _nm.float64(_nm.interp(statistic, critical, probabilities)))
    warnings.warn("As of SciPy 1.17, users must choose a p-value calculation method by providing the `method` "
                  "parameter. `method='interpolate'` interpolates the p-value from pre-calculated tables; `method` "
                  "may also be an instance of `MonteCarloMethod` to approximate the p-value via Monte Carlo "
                  "simulation. When `method` is specified, the result object will include a `pvalue` attribute and not "
                  "attributes `critical_value`, `significance_level`, or `fit_result`. Beginning in 1.19.0, these "
                  "other attributes will no longer be available, and a p-value will always be computed according to "
                  "one of the available `method` options.", FutureWarning, stacklevel=2)
    return AndersonResult(statistic, critical, levels, fit_result=_AndersonFit(params))


def _anderson_simulated(x, dist, method):
    """The p-value of :func:`anderson` by :func:`goodness_of_fit`."""
    from ... import stats

    arguments = method._asdict()
    for name in ("rvs", "batch"):
        if arguments.pop(name, False):
            warnings.warn(f"The `{name}` attribute of a `MonteCarloMethod` object passed as the `method` parameter of "
                          "`scipy.stats.anderson` is ignored.", UserWarning, stacklevel=3)
    arguments["n_mc_samples"] = arguments.pop("n_resamples")
    known = {"known_params": {"loc": 0}} if dist == "expon" else {}
    return stats.goodness_of_fit(getattr(stats, dist), x, statistic="ad", **known, **arguments).pvalue


_VARIANTS = {"midrank": 0, "right": 1, "continuous": 2}
_GIVEN = object()


def anderson_ksamp(samples, midrank=_GIVEN, *, variant=_GIVEN, method=None):
    """Scholz and Stephens' k-sample Anderson-Darling test that samples come from one distribution."""
    if len(samples) < 2:
        raise ValueError("anderson_ksamp needs at least two samples")
    samples = [_nm.asarray(s, dtype=_nm.float64).reshape(-1) for s in samples]
    pooled = _nm.concatenate(samples)
    if _nm.unique(pooled).size < 2:
        raise ValueError("anderson_ksamp needs more than one distinct observation")
    if any(s.size == 0 for s in samples):
        raise ValueError("anderson_ksamp encountered sample without observations")
    legacy = variant is _GIVEN
    if legacy or midrank is not _GIVEN:
        warnings.warn("Parameter `variant` has been introduced to replace `midrank`; `midrank` will be removed in "
                      "SciPy 1.19.0. Specify `variant` to silence this warning. Note that the returned object will no "
                      "longer be unpackable as a tuple, and `critical_values` will be omitted.", UserWarning,
                      stacklevel=2)
    if legacy:
        variant = "midrank" if midrank is _GIVEN or midrank else "right"
    if variant not in _VARIANTS:
        raise ValueError("`variant` must be one of 'midrank', 'right', or 'continuous'.")
    def anderson_darling(*parts):
        out, *_ = _axis.apply("anderson_ksamp", list(parts), [_VARIANTS[variant]], axis=None)
        return _nm.float64(out[0])

    if method is not None:
        found = permutation_test(samples, anderson_darling, alternative="greater", **method._asdict())
    statistic = anderson_darling(*samples)
    m = len(samples) - 1
    b0 = _nm.array([0.675, 1.281, 1.645, 1.96, 2.326, 2.573, 3.085])
    b1 = _nm.array([-0.245, 0.25, 0.678, 1.149, 1.822, 2.364, 3.615])
    b2 = _nm.array([-0.105, -0.305, -0.362, -0.391, -0.396, -0.345, -0.154])
    critical = b0 + b1 / m**0.5 + b2 / m
    levels = _nm.array([0.25, 0.1, 0.05, 0.025, 0.01, 0.005, 0.001])
    if method is not None:
        p = found.pvalue
    elif statistic < critical.min():
        p = levels.max()
        warnings.warn(f"p-value capped: true value larger than {p}. Consider specifying `method` (e.g. "
                      "`method=stats.PermutationMethod()`.)", UserWarning, stacklevel=2)
    elif statistic > critical.max():
        p = levels.min()
        warnings.warn(f"p-value floored: true value smaller than {p}. Consider specifying `method` (e.g. "
                      "`method=stats.PermutationMethod()`.)", UserWarning, stacklevel=2)
    else:
        p = _nm.float64(_nm.exp(_nm.polyval(_nm.polyfit(critical, _nm.log(levels), 2), statistic)))
    if legacy:
        return Anderson_ksampResult(statistic, critical, p, significance_level=p)
    return SignificanceResult(statistic, p)


def epps_singleton_2samp(x, y, t=(0.4, 0.8), *, axis=0, nan_policy="propagate", keepdims=False):
    """Epps and Singleton's test that two samples have one distribution, by their characteristic functions at ``t``."""
    (x, y), dtype = samples_of((x, y))
    t = _nm.asarray(t, dtype=_nm.float64)
    if t.ndim > 1:
        raise ValueError(f"t must be 1d, but t.ndim equals {t.ndim}.")
    if _nm.any(t <= 0):
        raise ValueError("t must contain positive elements only.")
    (w, p), flags = _test("epps", [x, y], t.reshape(-1).tolist(), axis=axis, nan_policy=nan_policy, keepdims=keepdims,
                          dtype=dtype)
    if flags & _NEARLY:
        warnings.warn("Estimated covariance matrix does not have full rank. This indicates a bad choice of the input "
                      "t and the test might not be consistent.", stacklevel=2)
    return Epps_Singleton_2sampResult(w, p)
