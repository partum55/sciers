"""Fits of distributions to data within bounds, and tests of how well a family of them fits."""

import warnings
from collections import namedtuple

import numers as _nm

from ... import optimize
from ..._rng import default_rng
from .._distributions._infrastructure import rv_continuous
from ._resampling import _random_state, monte_carlo_test

__all__ = ["fit", "goodness_of_fit"]

_UNSET = object()


def _combined(name, user, domain, integral):
    """The bounds of a parameter that the user's and the distribution's allow."""
    user = _nm.atleast_1d(user).tolist()
    if user[0] > user[1]:
        raise ValueError(f"There are no values for `{name}` on the interval {user}.")
    low, high = max(user[0], domain[0]), min(user[1], domain[1])
    if integral and _nm.ceil(low) > _nm.floor(high):
        raise ValueError(f"There are no integer values for `{name}` on the interval defined by the user-provided "
                         "bounds and the domain of the distribution.")
    if not integral and low > high:
        raise ValueError(f"There are no values for `{name}` on the interval defined by the user-provided bounds and "
                         "the domain of the distribution.")
    if not _nm.isfinite(low) or not _nm.isfinite(high):
        raise ValueError(f"The intersection of user-provided bounds for `{name}` and the domain of the distribution is "
                         f"not finite. Please provide finite bounds for shape `{name}` in `bounds`.")
    return low, high


class FitResult:
    """What :func:`fit` returns: ``params``, ``success`` and ``message``."""

    def __init__(self, dist, data, discrete, res):
        self._dist, self._data, self.discrete = dist, data, discrete
        self.pxf = getattr(dist, "pmf", None) or getattr(dist, "pdf", None)
        names = [] if dist.shapes is None else dist.shapes.split(", ")
        names += ["loc"] if discrete else ["loc", "scale"]
        self.params = namedtuple("FitParams", names)(*res.x)
        if res.success and not _nm.isfinite(self.nllf()):
            res.success = False
            res.message = "Optimization converged to parameter values that are inconsistent with the data."
        self.success = getattr(res, "success", None)
        self.message = getattr(res, "message", None)

    def __repr__(self):
        keys = ["params", "success", "message"]
        width = max(map(len, keys)) + 1
        return "\n".join(f"{key:>{width}}: {getattr(self, key)!r}" for key in keys if getattr(self, key) is not None)

    def nllf(self, params=None, data=None):
        """The negative log-likelihood of ``data`` with ``params``, by default those of the fit."""
        return self._dist.nnlf(theta=self.params if params is None else params,
                               x=self._data if data is None else data)

    def plot(self, ax=None, *, plot_type="hist"):
        """Draws the fitted distribution against the data with matplotlib: ``"hist"``, ``"qq"``, ``"pp"`` or
        ``"cdf"``.
        """
        try:
            import matplotlib.pyplot as plt
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError("matplotlib must be installed to use method `plot`.") from e
        plots = {"histogram": self._hist_plot, "qq": lambda ax, p: self._quantile_plot(ax, p, True),
                 "pp": lambda ax, p: self._quantile_plot(ax, p, False), "cdf": self._cdf_plot, "hist": self._hist_plot}
        if plot_type.lower() not in plots:
            raise ValueError(f"`plot_type` must be one of {set(plots)}")
        return plots[plot_type.lower()](plt.gca() if ax is None else ax, _nm.atleast_1d(self.params))

    def _positions(self):
        n = len(self._data)
        return (_nm.arange(1, n + 1) - 0.5) / n

    def _hist_plot(self, ax, params):
        from matplotlib.ticker import MaxNLocator

        low, high = self._dist.support(*params)
        low = low if _nm.isfinite(low) else min(self._data)
        high = high if _nm.isfinite(high) else max(self._data)
        kind = "PMF" if self.discrete else "PDF"
        if self.discrete:
            x = _nm.arange(low, high + 2)
            ax.vlines(x[:-1], 0, self.pxf(x, *params)[:-1], label="Fitted Distribution PMF", color="C0")
            options = {"density": True, "bins": x, "align": "left", "color": "C1"}
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        else:
            x = _nm.linspace(low, high, 200)
            ax.plot(x, self.pxf(x, *params), "--", label="Fitted Distribution PDF", color="C0")
            options = {"density": True, "bins": 50, "align": "mid", "color": "C1"}
        ax.set_xlabel("k" if self.discrete else "x")
        ax.set_ylabel(kind)
        if len(self._data) > 50 or self.discrete:
            ax.hist(self._data, label="Histogram of Data", **options)
        else:
            ax.plot(self._data, _nm.zeros_like(self._data), "*", label="Data", color="C1")
        ax.set_title(rf"Fitted $\tt {self._dist.name}$ {kind} and Histogram")
        ax.legend(*ax.get_legend_handles_labels())
        return ax

    def _quantile_plot(self, ax, params, quantiles):
        data, positions = _nm.sort(self._data), self._positions()
        kind, plot_type = ("Quantiles", "Q-Q") if quantiles else ("Percentiles", "P-P")
        x = self._dist.ppf(positions, *params) if quantiles else positions
        y = data if quantiles else self._dist.cdf(data, *params)
        ax.plot(x, y, ".", label=f"Fitted Distribution {plot_type}", color="C0", zorder=1)
        limits = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
        if not quantiles:
            limits = [max(limits[0], 0), min(limits[1], 1)]
        if self.discrete and quantiles:
            ideal = _nm.arange(int(limits[0]), int(limits[1] + 1))
            ax.plot(ideal, ideal, "o", label="Reference", color="k", alpha=0.25, markerfacecolor="none", clip_on=True)
        elif self.discrete:
            a, b = self._dist.support(*params)
            low = max(limits[0], 0 if _nm.isfinite(a) else 1e-3)
            high = min(limits[1], 1 if _nm.isfinite(b) else 1 - 1e-3)
            first, last = self._dist.ppf([low, high], *params)
            steps = self._dist.cdf(_nm.arange(first - 1, last + 1), *params)
            ax.step(steps, steps, "-", label="Reference", color="k", alpha=0.25, clip_on=True)
        else:
            ax.plot(limits, limits, "-", label="Reference", color="k", alpha=0.25, clip_on=True)
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_xlabel(rf"Fitted $\tt {self._dist.name}$ Theoretical {kind}")
        ax.set_ylabel(f"Data {kind}")
        ax.set_title(rf"Fitted $\tt {self._dist.name}$ {plot_type} Plot")
        ax.legend(*ax.get_legend_handles_labels())
        ax.set_aspect("equal")
        return ax

    def _cdf_plot(self, ax, params):
        data = _nm.sort(self._data)
        style = "--" if len(_nm.unique(data)) < 30 else "."
        ax.step(data, self._positions(), style, label="Empirical CDF", color="C1", zorder=0)
        limits = ax.get_xlim()
        q = _nm.linspace(*limits, 300)
        ax.plot(q, self._dist.cdf(q, *params), label="Fitted Distribution CDF", color="C0", zorder=1)
        ax.set_xlim(limits)
        ax.set_ylim(0, 1)
        ax.set_xlabel("k" if self.discrete else "x")
        ax.set_ylabel("CDF")
        ax.set_title(rf"Fitted $\tt {self._dist.name}$ and Empirical CDF")
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1])
        return ax


def fit(dist, data, bounds=None, *, guess=None, method="mle", optimizer=optimize.differential_evolution):
    """The parameters of the distribution ``dist`` that fit ``data`` best within ``bounds``, by maximum likelihood
    (``"mle"``) or maximum product of spacings (``"mse"``), found by ``optimizer``.

    ``bounds`` is a dictionary of ``(low, high)`` of the parameters by name, or a sequence of them in order; ``loc`` is
    0 and ``scale`` is 1 unless given.
    """
    if hasattr(dist, "pdf"):
        defaults, discrete = {"loc": (0, 0), "scale": (1, 1)}, False
    elif hasattr(dist, "pmf"):
        defaults, discrete = {"loc": (0, 0)}, True
    else:
        raise ValueError("`dist` must be an instance of `rv_continuous` or `rv_discrete.`")
    try:
        info = dist._param_info()
    except AttributeError as e:
        raise ValueError(f"Distribution `{dist.name}` is not yet supported by `scipy.stats.fit` because shape "
                         "information has not been defined.") from e
    data = _nm.asarray(data)
    if data.ndim != 1:
        raise ValueError("`data` must be exactly one-dimensional.")
    if not (_nm.issubdtype(data.dtype, _nm.number) and _nm.all(_nm.isfinite(data))):
        raise ValueError("All elements of `data` must be finite numbers.")

    n = len(info)
    shapes = n - (1 if discrete else 2)
    names = [p.name for p in info]
    bounds = {} if bounds is None else bounds
    if isinstance(bounds, dict):
        remaining = {**defaults, **bounds}
        table = [remaining.pop(p.name, None) for p in info]
        table = [p.domain if b is None else b for p, b in zip(info, table, strict=True)]
        if remaining:
            warnings.warn("Bounds provided for the following unrecognized parameters will be ignored: "
                          f"{set(remaining)}", RuntimeWarning, stacklevel=2)
    else:
        try:
            given = _nm.asarray(bounds, dtype=float)
            if given.size == 0:
                given = _nm.empty((0, 2))
        except (ValueError, TypeError) as e:
            raise ValueError("Each element of a `bounds` sequence must be a tuple containing two elements: the lower "
                             "and upper bound of a distribution parameter.") from e
        if given.ndim != 2 or given.shape[1] != 2:
            raise ValueError("Each element of `bounds` must be a tuple specifying the lower and upper bounds of a shape "
                             "parameter")
        if len(given) < shapes:
            raise ValueError(f"A `bounds` sequence must contain at least {shapes} elements: tuples specifying the lower "
                             f"and upper bounds of all shape parameters {', '.join(names[:shapes])}.")
        if len(given) > n:
            raise ValueError(f"A `bounds` sequence may not contain more than {n} elements: tuples specifying the lower "
                             f"and upper bounds of distribution parameters {', '.join(names)}.")
        table = [(_nm.nan, _nm.nan)] * shapes + list(defaults.values())
        table[:len(given)] = given.tolist()
    bounds = _nm.asarray([_combined(p.name, b, p.domain, p.integrality) for p, b in zip(info, table, strict=True)])
    integrality = [p.integrality for p in info]

    start = None
    if guess is not None:
        message = "Each element of `guess` must be a scalar guess for a distribution parameter."
        if isinstance(guess, dict):
            values = {p.name: _nm.mean(b) for p, b in zip(info, bounds, strict=True)}
            if unknown := set(guess) - set(values):
                warnings.warn(f"Guesses provided for the following unrecognized parameters will be ignored: {unknown}",
                              RuntimeWarning, stacklevel=2)
            values.update(guess)
            try:
                start = _nm.asarray([values[p.name] for p in info], dtype=float)
            except ValueError as e:
                raise ValueError(message) from e
        else:
            try:
                guess = _nm.asarray(guess, dtype=float)
            except (ValueError, TypeError) as e:
                raise ValueError(message) from e
            if guess.ndim != 1:
                raise ValueError(message)
            if len(guess) < shapes:
                raise ValueError(f"A `guess` sequence must contain at least {shapes} elements: scalar guesses for the "
                                 f"distribution shape parameters {', '.join(names[:shapes])}.")
            if len(guess) > n:
                raise ValueError(f"A `guess` sequence may not contain more than {n} elements: scalar guesses for the "
                                 f"distribution parameters {', '.join(names)}.")
            start = _nm.mean(bounds, axis=1)
            start[:len(guess)] = guess
        start = start.tolist()
        for i, p in enumerate(info):
            if p.integrality and start[i] != round(start[i]):
                warnings.warn(f"Guess for parameter `{p.name}` rounded from {start[i]} to {float(round(start[i]))}.",
                              RuntimeWarning, stacklevel=2)
                start[i] = float(round(start[i]))
            low, high = bounds[i].tolist()
            if not low <= start[i] <= high and start[i] == start[i]:
                clipped = min(max(start[i], low), high)
                warnings.warn(f"Guess for parameter `{p.name}` clipped from {start[i]} to {clipped}.", RuntimeWarning,
                              stacklevel=2)
                start[i] = clipped
        start = _nm.asarray(start)

    penalized = {"mle": "_penalized_nnlf", "mse": "_penalized_nlpsf"}[method.lower()]

    def objective(free, data=data):
        with _nm.errstate(invalid="ignore", divide="ignore"):
            return getattr(dist, penalized)(free, data)

    arguments = {"bounds": bounds}
    if any(integrality):
        arguments["integrality"] = integrality
    if start is not None:
        arguments["x0"] = start
    with _nm.errstate(invalid="ignore", divide="ignore"):
        res = optimizer(objective, **arguments)
    return FitResult(dist, data, discrete, res)


GoodnessOfFitResult = namedtuple("GoodnessOfFitResult", ("fit_result", "statistic", "pvalue", "null_distribution"))


def _anderson_darling(dist, data, axis):
    x = _nm.sort(data, axis=-1)
    n = data.shape[-1]
    i = _nm.arange(1, n + 1)
    return -n - _nm.sum((2 * i - 1) / n * (dist.logcdf(x) + dist.logsf(x[..., ::-1])), axis=-1)


def _kolmogorov_smirnov(dist, data, axis=-1):
    values = _nm.moveaxis(dist.cdf(_nm.sort(data, axis=axis)), axis, -1)
    n = values.shape[-1]
    above = (_nm.arange(1.0, n + 1) / n - values).max(axis=-1)
    below = (values - _nm.arange(0.0, n) / n).max(axis=-1)
    return _nm.maximum(above, below)


def _filliben(dist, data, axis):
    from ... import stats

    x = _nm.sort(data, axis=-1)
    n = data.shape[-1]
    k = _nm.arange(1, n + 1)
    quantiles = dist.ppf(stats.beta(k, n + 1 - k).median())
    a = x - x.mean(axis=-1, keepdims=True)
    b = quantiles - quantiles.mean(axis=-1, keepdims=True)
    return _nm.sum(a * b, axis=-1) / _nm.sqrt(_nm.sum(a**2, axis=-1) * _nm.sum(b**2, axis=-1))


_filliben.alternative = "less"


def _cramer_von_mises(dist, data, axis):
    values = dist.cdf(_nm.sort(data, axis=-1))
    n = data.shape[-1]
    return 1 / (12 * n) + _nm.sum(((2 * _nm.arange(1, n + 1) - 1) / (2 * n) - values) ** 2, axis=-1)


_STATISTICS = {"ad": _anderson_darling, "ks": _kolmogorov_smirnov, "cvm": _cramer_von_mises, "filliben": _filliben}


def _fitter(dist, data, guessed, fixed):
    """The parameters of ``dist`` fitted to the rows of its argument, with those of ``fixed`` given."""
    from ... import stats

    shapes = [] if dist.shapes is None else dist.shapes.split(", ")
    fixed_names = ["f" + name for name in shapes + ["loc", "scale"]]
    starts = [guessed.pop(name) for name in shapes if name in guessed]
    if not set(fixed_names) - set(fixed):
        return lambda data: [fixed[name] for name in fixed_names]

    if dist is stats.norm:
        def of_normal(data):
            loc, scale = fixed.get("floc"), fixed.get("fscale")
            if loc is None:
                loc = _nm.mean(data, axis=-1)
                if scale is None:
                    scale = _nm.std(data, ddof=1, axis=-1)
            elif scale is None:
                scale = _nm.sqrt(((data - loc) ** 2).mean(axis=-1))
            params = _nm.stack(_nm.broadcast_arrays(loc, scale))
            return params[..., None] if params.ndim > 1 else params

        return of_normal

    def of_any(data):
        params = _nm.apply_along_axis(lambda row: dist.fit(row, *starts, **guessed, **fixed), -1, data)
        return params.T[..., None] if params.ndim > 1 else params

    return of_any


def goodness_of_fit(dist, data, *, known_params=None, fit_params=None, guessed_params=None, statistic="ad",
                    n_mc_samples=9999, rng=_UNSET, random_state=_UNSET):
    """The test that ``data`` come from the family of the continuous distribution ``dist``, by Monte Carlo.

    The parameters of ``known_params`` are known, the others are fitted to the data and to each sample drawn from the
    distribution fitted to them, except that those of ``fit_params`` start the drawn samples without being fitted
    again. ``statistic`` is ``"ad"``, ``"ks"``, ``"cvm"``, ``"filliben"`` or a function ``(dist, data, axis)``.
    """
    if random_state is not _UNSET:
        if rng is not _UNSET:
            raise TypeError("goodness_of_fit() got multiple values for argument now known as `rng`. Specify one of "
                            "`rng` or `random_state`.")
        generator = _random_state(random_state)
    elif rng is not _UNSET:
        if isinstance(rng, str):
            raise TypeError("SeedSequence expects int or sequence of ints")
        generator = default_rng(rng)
    else:
        generator = _random_state(None)
    if not isinstance(dist, rv_continuous):
        raise TypeError("`dist` must be a (non-frozen) instance of `stats.rv_continuous`.")
    data = _nm.asarray(data, dtype=float)
    if data.ndim != 1:
        raise ValueError("`data` must be a one-dimensional array of numbers.")
    known_params, fit_params, guessed_params = known_params or {}, fit_params or {}, guessed_params or {}
    known = {f"f{key}": value for key, value in known_params.items()}
    fixed_start = {**known, **{f"f{key}": value for key, value in fit_params.items()}}
    guesses_start = dict(guessed_params)
    guesses_drawn = {**fit_params, **guessed_params}
    if not callable(statistic):
        statistic = statistic.lower()
        if statistic not in _STATISTICS:
            raise ValueError("`statistic` must be one of {'ad', 'ks', 'cvm', 'filliben'}.")
        statistic = _STATISTICS[statistic]
    if int(n_mc_samples) != n_mc_samples:
        raise TypeError("`n_mc_samples` must be an integer.")

    start = _fitter(dist, data, guesses_start, fixed_start)(data)
    frozen = dist(*start)
    fitter = _fitter(dist, data, guesses_drawn, known)

    def rvs(size):
        return frozen.rvs(size=size, random_state=generator)

    def of_samples(data, axis):
        data = _nm.moveaxis(data, axis, -1)
        return statistic(dist(*fitter(data)), data, axis=-1)

    result = monte_carlo_test(data, rvs, of_samples, vectorized=True, n_resamples=int(n_mc_samples), axis=-1,
                              alternative=getattr(statistic, "alternative", "greater"))
    fitted = optimize.OptimizeResult()
    fitted.success = True
    fitted.message = "The fit was performed successfully."
    fitted.x = start
    return GoodnessOfFitResult(FitResult(dist, data, False, fitted), result.statistic, result.pvalue,
                               result.null_distribution)
