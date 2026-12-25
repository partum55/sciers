"""The Box-Cox and Yeo-Johnson transformations, their likelihoods and best parameters.

Follows ``scipy/stats/_morestats.py``; see ``crates/sciers/THIRD_PARTY.md``.
"""

import warnings

import numers as _nm

from ... import optimize as _optimize
from ... import special as _special
from . import _axis

__all__ = ["boxcox", "boxcox_llf", "boxcox_normmax", "yeojohnson", "yeojohnson_llf", "yeojohnson_normmax"]


def _likelihood(name, lmb, data, params, axis, nan_policy, keepdims):
    data = data if _nm.ma.isMaskedArray(data) else _nm.atleast_1d(data)
    values = _axis.split_mask(data)[0]
    dtype = _axis.floating(values)
    if _nm.ndim(lmb):
        dtype = _axis.floating(values, _nm.asarray(lmb))
    if name == "yeojohnson_llf":
        info = _nm.finfo(dtype)
        params = [*params, float(info.eps), float(info.smallest_normal)]
    return _axis.reduce(name, [data], params, axis=axis, nan_policy=nan_policy, keepdims=keepdims, dtype=dtype)[0][0]


def _number(lmb):
    return float(lmb) if _nm.ndim(lmb) == 0 else float(_nm.asarray(lmb).reshape(()))


def boxcox_llf(lmb, data, *, axis=0, keepdims=False, nan_policy="propagate"):
    """The log-likelihood of the Box-Cox transformation of ``data`` with the parameter ``lmb``."""
    lmb = _number(lmb)
    return _likelihood("boxcox_llf", lmb, data, [lmb], axis, nan_policy, keepdims)


def yeojohnson_llf(lmb, data, *, axis=0, nan_policy="propagate", keepdims=False):
    """The log-likelihood of the Yeo-Johnson transformation of ``data`` with the parameter ``lmb``."""
    lmb = _number(lmb)
    return _likelihood("yeojohnson_llf", lmb, data, [lmb], axis, nan_policy, keepdims)


def _checked(x, nan_policy):
    """Whether ``x`` has NaN, after the policy 'raise'."""
    nan_policy = _axis.check_nan_policy(nan_policy)
    missing = bool(_nm.isnan(x).any())
    if missing and nan_policy == "raise":
        raise ValueError("The input contains nan values")
    return missing, nan_policy


def boxcox(x, lmbda=None, alpha=None, optimizer=None, *, nan_policy="propagate"):
    """The Box-Cox transformation of positive data. Without ``lmbda``, the parameter of the largest likelihood is
    found and returned as well, and with ``alpha`` its confidence interval.
    """
    x = _nm.asarray(x)
    if lmbda is not None:
        _checked(x, nan_policy)
        return _special.boxcox(x, lmbda)
    if x.ndim != 1:
        raise ValueError("Data must be 1-dimensional.")
    if x.size == 0:
        return x
    if (x == x[0]).all():
        raise ValueError("Data must not be constant.")
    if (x <= 0).any():
        raise ValueError("Data must be positive.")
    # The parameter is found, and then used, in double precision.
    x = x.astype(_nm.float64)
    best = boxcox_normmax(x, method="mle", optimizer=optimizer, nan_policy=nan_policy)
    y = _special.boxcox(x, best)
    if alpha is None:
        return y, best
    interval = (best, best) if _nm.isnan(best) else _interval(x[~_nm.isnan(x)], best, alpha)
    return y, best, interval


def _interval(x, best, alpha):
    """The parameters whose likelihood is within the ``1 - alpha`` quantile of chi squared of the best."""
    target = boxcox_llf(best, x) - 0.5 * float(_special.chdtri(1, alpha))

    def excess(lmbda):
        return boxcox_llf(lmbda, x) - target

    ends = []
    for side in (-1, 1):
        far = best + 0.5 * side
        for _ in _nm.arange(500).tolist():
            if not excess(far) > 0.0:
                break
            far += 0.1 * side
        else:
            raise RuntimeError("Could not find endpoint.")
        ends.append(_optimize.brentq(excess, *sorted((float(far), float(best)))))
    return tuple(ends)


def boxcox_normmax(x, brack=None, method="pearsonr", optimizer=None, *, ymax=None, nan_policy="propagate"):
    """The parameter that brings the Box-Cox transformation of ``x`` closest to a normal sample: by the correlation of
    the probability plot (``'pearsonr'``), the likelihood (``'mle'``) or both (``'all'``).
    """
    x = _nm.asarray(x)
    missing, nan_policy = _checked(x, nan_policy)
    if missing:
        if nan_policy == "propagate":
            return _nm.array([_nm.nan, _nm.nan]) if method == "all" else _nm.float64(_nm.nan)
        x = x[~_nm.isnan(x)]
    if not (_nm.isfinite(x) & (x >= 0)).all():
        raise ValueError("The `x` argument of `boxcox_normmax` must contain only positive, finite, real numbers.")
    end = "exceed specified `ymax`."
    if ymax is None:
        dtype = x.dtype if x.dtype.kind == "f" else _nm.dtype(_nm.float64)
        ymax = float(_nm.finfo(dtype).max) / 10000
        end = f"overflow in {dtype}."
    elif ymax <= 0:
        raise ValueError("`ymax` must be strictly positive")
    x = x.astype(_nm.float64)
    if optimizer is None:
        brack = (-2.0, 2.0) if brack is None else brack

        def minimize(f):
            return _optimize.brent(f, brack=brack)
    else:
        if not callable(optimizer):
            raise ValueError("`optimizer` must be a callable")
        if brack is not None:
            raise ValueError("`brack` must be None if `optimizer` is given")

        def minimize(f):
            return getattr(optimizer(f), "x", None)

    def by_correlation():
        if x.ndim != 1:
            raise ValueError("`x` and `y` must have the same length along `axis`.")
        n = len(x)
        # The medians of the order statistics of the uniform distribution.
        medians = _nm.empty(n, dtype=_nm.float64)
        medians[-1] = 0.5 ** (1.0 / n)
        medians[0] = 1 - medians[-1]
        medians[1:-1] = (_nm.arange(2, n) - 0.3175) / (n + 0.365)
        expected = _special.ndtri(medians)
        expected = expected - expected.mean()

        def distance(lmbda):
            y = _nm.sort(_special.boxcox(x, lmbda))
            y = y - y.mean()
            with _nm.errstate(divide="ignore", invalid="ignore", over="ignore"):
                y = y / _nm.abs(y).max()
                r = (expected * y).sum() / _nm.sqrt((expected * expected).sum() * (y * y).sum())
            return float(1 - _nm.clip(r, -1.0, 1.0))

        return minimize(distance)

    def by_likelihood():
        return minimize(lambda lmbda: -boxcox_llf(lmbda, x))

    methods = {"pearsonr": by_correlation, "mle": by_likelihood,
               "all": lambda: _nm.array([by_correlation(), by_likelihood()])}
    if method not in methods:
        raise ValueError(f"Method {method} not recognized.")
    best = methods[method]()
    if best is None:
        raise ValueError("The `optimizer` argument of `boxcox_normmax` must return an object containing the optimal "
                         "`lmbda` in attribute `x`.")
    if _nm.isinf(ymax):
        return best
    # Keep the largest transformed value within ``ymax``.
    largest, smallest = x.max(), x.min()
    if smallest >= 1:
        extreme = largest
    elif largest <= 1:
        extreme = smallest
    else:
        high = _special.boxcox(largest, best) > _nm.abs(_special.boxcox(smallest, best))
        if _nm.ndim(best):
            high = high[1]
        extreme = largest if high else smallest
    mask = _nm.abs(_special.boxcox(extreme, best)) > ymax
    if not _nm.any(mask):
        return best
    warnings.warn(f"The optimal lambda is {best}, but the returned lambda is the constrained optimum to ensure that "
                  "the maximum or the minimum of the transformed data does not " + end, stacklevel=2)
    bound = ymax * _nm.sign(extreme - 1)
    num = _special.lambertw(-(extreme ** (-1 / bound)) * _nm.log(extreme) / bound, k=-1)
    constrained = _nm.real(-num / _nm.log(extreme) - 1 / bound)
    if _nm.ndim(best):
        best[mask] = constrained
        return best
    return constrained


def yeojohnson(x, lmbda=None, *, nan_policy="propagate"):
    """The Yeo-Johnson transformation, which takes data of any sign. Without ``lmbda``, the parameter of the largest
    likelihood is found and returned as well.
    """
    x = _nm.asarray(x)
    if x.size == 0:
        return x
    if x.dtype.kind == "c":
        raise ValueError("Yeo-Johnson transformation is not defined for complex numbers.")
    if x.dtype.kind in "iu":
        x = x.astype(_nm.float64)
    if lmbda is None:
        best = yeojohnson_normmax(x, nan_policy=nan_policy)
        return _transform(x, best), best
    _checked(x, nan_policy)
    return _transform(x, lmbda)


def _transform(x, lmbda):
    dtype = _axis.floating(x, _nm.asarray(lmbda))
    return _axis._rs.yeojohnson(x, float(lmbda), _axis.eps(dtype)).astype(dtype)


def yeojohnson_normmax(x, brack=None, *, nan_policy="propagate"):
    """The parameter of the largest likelihood of the Yeo-Johnson transformation of ``x``."""

    def loss(lmbda):
        llf = _nm.asarray(yeojohnson_llf(lmbda, x))
        return float(_nm.where(_nm.isinf(llf), _nm.inf, -llf))

    with _nm.errstate(invalid="ignore"):
        x = _nm.asarray(x)
        missing, nan_policy = _checked(x, nan_policy)
        if missing:
            if nan_policy == "propagate":
                return _nm.float64(_nm.nan)
            x = x[~_nm.isnan(x)]
        if not _nm.isfinite(x).all():
            raise ValueError("Yeo-Johnson input must be finite.")
        if (x == 0).all():
            return 1.0
        # The range of the floats of the data, which are then taken in double precision.
        info = _nm.finfo(x.dtype if x.dtype.kind == "f" else _nm.float64)
        x = x.astype(_nm.float64)
        if brack is not None:
            return _optimize.brent(loss, brack=brack)
        # The parameters for which the transformed values are within the range of the floats.
        largest = _nm.log1p(20 * _nm.abs(x).max())
        log_eps = _nm.log(info.eps)
        low = float((_nm.log(info.tiny) - log_eps) / 2 / largest)
        high = float((_nm.log(info.max) + log_eps) / 2 / largest)
        if (x < 0).all():
            low, high = 2 - high, 2 - low
        elif (x < 0).any():
            low, high = max(2 - high, low), min(2 - low, high)
        return _optimize.fminbound(loss, low, high, xtol=1.48e-8)
