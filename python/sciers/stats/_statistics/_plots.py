"""Probability plots and the plots that choose a shape or a power transformation by them."""

import contextlib

import numers as _nm

from ... import optimize, special
from .._distributions._infrastructure import rv_generic
from ._association import linregress, pearsonr
from ._transforms import boxcox, yeojohnson

__all__ = ["boxcox_normplot", "ppcc_max", "ppcc_plot", "probplot", "yeojohnson_normplot"]


def _medians(n):
    """Filliben's medians of the order statistics of ``n`` uniform values."""
    v = _nm.empty(n, dtype=_nm.float64)
    v[-1] = 0.5 ** (1.0 / n)
    v[0] = 1 - v[-1]
    v[1:-1] = (_nm.arange(2, n) - 0.3175) / (n + 0.365)
    return v


def _quantile_function(dist, strict=True):
    """The ``ppf`` of the distribution ``dist``, given by name or itself."""
    if isinstance(dist, str):
        from ... import stats

        if dist == "tukeylambda" and not hasattr(stats, dist):
            return lambda q, shape: special.boxcox(q, shape) - special.boxcox(1 - q, shape)
        found = getattr(stats, dist, None)
        if found is None:
            raise ValueError(f"{dist} is not a valid distribution name")
        return found.ppf
    if strict and not isinstance(dist, rv_generic):
        raise ValueError("`dist` should be a stats.distributions instance or a string with the name of such a "
                         "distribution.")
    return dist.ppf


def _label(plot, xlabel, ylabel, title):
    """Labels an ``Axes`` or ``pyplot``, as far as ``plot`` can be."""
    with contextlib.suppress(Exception):  # something that only draws
        if hasattr(plot, "set_title"):
            plot.set_title(title)
            plot.set_xlabel(xlabel)
            plot.set_ylabel(ylabel)
        else:
            plot.title(title)
            plot.xlabel(xlabel)
            plot.ylabel(ylabel)


def probplot(x, sparams=(), dist="norm", fit=True, plot=None, rvalue=False):
    """The quantiles of the distribution ``dist`` against the sorted values of ``x``, and, with ``fit``, the line of
    least squares through them as ``(slope, intercept, r)``.
    """
    x = _nm.asarray(x)
    if x.size == 0:
        return ((x, x), (_nm.nan, _nm.nan, 0.0)) if fit else (x, x)
    uniform = _medians(len(x))
    ppf = _quantile_function(dist, strict=False)
    if sparams is None:
        sparams = ()
    if _nm.isscalar(sparams):
        sparams = (sparams,)
    osm = ppf(uniform, *tuple(sparams))
    osr = _nm.sort(x)
    if fit:
        slope, intercept, r, _, _ = linregress(osm, osr)
    if plot is not None:
        plot.plot(osm, osr, "bo")
        if fit:
            plot.plot(osm, slope * osm + intercept, "r-")
        _label(plot, "Theoretical quantiles", "Ordered Values", "Probability Plot")
        if fit and rvalue:
            low, high = _nm.min(osm), _nm.max(osm)
            bottom, top = _nm.min(x), _nm.max(x)
            plot.text(low + 0.70 * (high - low), bottom + 0.01 * (top - bottom), f"$R^2={r ** 2:1.4f}$")
    return ((osm, osr), (slope, intercept, r)) if fit else (osm, osr)


def ppcc_max(x, brack=(0.0, 1.0), dist="tukeylambda"):
    """The shape of ``dist`` for which the probability plot of ``x`` is most nearly straight."""
    ppf = _quantile_function(dist)
    uniform = _medians(len(x))
    osr = _nm.sort(x)

    def distance(shape):
        return 1 - pearsonr(ppf(uniform, shape), osr).statistic

    return optimize.brent(distance, brack=brack)


def ppcc_plot(x, a, b, dist="tukeylambda", plot=None, N=80):
    """The correlation of the probability plot of ``x`` for ``N`` shapes of ``dist`` from ``a`` to ``b``."""
    if b <= a:
        raise ValueError("`b` has to be larger than `a`.")
    shapes = _nm.linspace(a, b, num=N)
    ppcc = _nm.empty_like(shapes)
    for i, shape in enumerate(shapes):
        ppcc[i] = probplot(x, shape, dist=dist)[1][2]
    if plot is not None:
        plot.plot(shapes, ppcc, "x")
        _label(plot, "Shape Values", "Prob Plot Corr. Coef.", f"({dist}) PPCC Plot")
    return shapes, ppcc


def _normplot(transform, title, x, la, lb, plot, N, positive=False):
    x = _nm.asarray(x)
    if x.size == 0:
        return x
    if lb <= la:
        raise ValueError("`lb` has to be larger than `la`.")
    if positive and _nm.any(x <= 0):
        raise ValueError("Data must be positive.")
    lmbdas = _nm.linspace(la, lb, num=N)
    ppcc = lmbdas * 0.0
    for i, lmbda in enumerate(lmbdas):
        ppcc[i] = probplot(transform(x, lmbda=lmbda))[1][2]
    if plot is not None:
        plot.plot(lmbdas, ppcc, "x")
        _label(plot, "$\\lambda$", "Prob Plot Corr. Coef.", title)
    return lmbdas, ppcc


def boxcox_normplot(x, la, lb, plot=None, N=80):
    """The correlation of the normal probability plot of the Box-Cox transformation of ``x`` for ``N`` values of its
    parameter from ``la`` to ``lb``.
    """
    return _normplot(boxcox, "Box-Cox Normality Plot", x, la, lb, plot, N, positive=True)


def yeojohnson_normplot(x, la, lb, plot=None, N=80):
    """The same as :func:`boxcox_normplot` for the Yeo-Johnson transformation."""
    return _normplot(yeojohnson, "Yeo-Johnson Normality Plot", x, la, lb, plot, N)
