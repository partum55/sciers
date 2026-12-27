"""The bootstrap, permutation and Monte Carlo tests, and the objects that ask a test for them."""

import itertools
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numers as _nm

from ... import special
from ..._rng import default_rng, is_numpy_generator
from ..._signature import signature as _signature
from . import _axis
from ._order import quantile
from ._result import ConfidenceInterval, DegenerateDataWarning

__all__ = ["BootstrapMethod", "MonteCarloMethod", "PermutationMethod", "bootstrap", "monte_carlo_test",
           "permutation_test", "power"]

_UNSET = object()


def _random_state(rng=None):
    """What draws the numbers: the global state of ``numers.random`` for ``None``, a ``RandomState`` of an integer,
    and a generator itself.
    """
    if rng is None or rng is _nm.random:
        return _nm.random
    if isinstance(rng, (int, _nm.integer)):
        return _nm.random.RandomState(rng)
    if isinstance(rng, (_nm.random.RandomState, _nm.random.Generator)):
        return rng
    if is_numpy_generator(rng):
        return default_rng(rng)
    raise ValueError(f"'{rng}' cannot be used to seed a numpy.random.RandomState instance")


def _given(function, rng, random_state):
    """The generator of the arguments ``rng`` and, its old name, ``random_state``."""
    if random_state is not _UNSET:
        if rng is not _UNSET:
            raise TypeError(f"{function}() got multiple values for argument now known as `rng`. Specify one of `rng` or "
                            "`random_state`.")
        return _random_state(random_state)
    if rng is not _UNSET:
        if isinstance(rng, str):
            raise TypeError("SeedSequence expects int or sequence of ints")
        return default_rng(rng)
    return _nm.random


def _integers(rng, low, high, size):
    if isinstance(rng, _nm.random.Generator):
        return rng.integers(low, high, size)
    return rng.randint(low, high, size)


def _has_axis(function):
    return "axis" in _signature(function).parameters


def _broadcast_arrays(arrays, axis):
    """``arrays`` broadcast with each other in every axis but ``axis``."""
    arrays = [_nm.asarray(a) for a in arrays]
    ndim = max(a.ndim for a in arrays)
    if not -ndim <= axis < ndim:
        raise _nm.exceptions.AxisError(axis, ndim)
    shapes = [(1,) * (ndim - a.ndim) + a.shape for a in arrays]
    axis %= ndim
    try:
        common = _nm.broadcast_shapes(*(s[:axis] + s[axis + 1:] for s in shapes))
    except ValueError as e:
        raise ValueError("Array shapes are incompatible for broadcasting.") from e
    return [_nm.broadcast_to(a.reshape(s), common[:axis] + (s[axis],) + common[axis:])
            for a, s in zip(arrays, shapes, strict=True)]


def _vectorize_statistic(statistic):
    """``statistic`` of 1-d samples as one of arrays along ``axis``."""

    def stat_nd(*data, axis=0):
        splits = list(itertools.accumulate(sample.shape[axis] for sample in data))[:-1]
        joined = _nm.moveaxis(_nm.concatenate(_broadcast_arrays(data, axis), axis), axis, 0)

        def stat_1d(values):
            return statistic(*_nm.split(values, splits))

        return _axis.scalar(_nm.asarray(_nm.apply_along_axis(stat_1d, 0, joined)))

    return stat_nd


def _jackknife(sample, batch):
    """The samples that each leave out one observation, ``batch`` at a time."""
    n = sample.shape[-1]
    batch = batch or n
    for start in range(0, n, batch):
        size = min(batch, n - start)
        kept = _nm.ones((size, n), dtype=bool)
        kept[_nm.arange(size), _nm.arange(start, start + size)] = False
        places = _nm.broadcast_to(_nm.arange(n), (size, n))[kept].reshape((size, n - 1))
        yield sample[..., places]


def _bca_levels(data, statistic, alpha, distribution, batch):
    """The levels of the quantiles of the bias-corrected and accelerated interval, and the acceleration."""
    observed = _nm.asarray(statistic(*data, axis=-1))[..., None]
    count = (_nm.count_nonzero(distribution < observed, axis=-1)
             + _nm.count_nonzero(distribution <= observed, axis=-1))
    z0 = special.ndtri((count / (2 * distribution.shape[-1])).astype(observed.dtype))

    numerator, denominator = 0, 0
    for j, sample in enumerate(data):
        samples = [s[..., None, :] for s in data]
        values = []
        for left_out in _jackknife(sample, batch):
            samples[j] = left_out
            values.append(statistic(*_broadcast_arrays(samples, -1), axis=-1))
        values = _nm.concatenate(values, axis=-1)
        n = float(values.shape[-1])
        influence = (n - 1) * (_nm.mean(values, axis=-1, keepdims=True) - values)
        numerator = numerator + _nm.sum(influence**3, axis=-1) / n**3
        denominator = denominator + _nm.sum(influence**2, axis=-1) / n**2
    acceleration = 1 / 6 * numerator / denominator**(3 / 2)

    z_alpha = float(special.ndtri(alpha))
    levels = []
    for z in (z0 + z_alpha, z0 - z_alpha):
        levels.append(special.ndtr(z0 + z / (1 - acceleration * z)))
    return levels[0], levels[1], acceleration


def resampled(run, samples, *, axis, nan_policy="propagate", keepdims=False, paired=False):
    """The statistic and p-value that ``run(samples, axis)`` gets by resampling, with ``axis``, ``nan_policy`` and
    ``keepdims`` as the reductions of ``scipy.stats`` take them.
    """
    nan_policy = _axis.check_nan_policy(nan_policy)
    samples = [_nm.asarray(s) for s in samples]
    ndim = max(1, *(s.ndim for s in samples))
    if axis is None:
        samples, axes, axis = [s.reshape(-1) for s in samples], None, 0
    else:
        axes = _axis.check_axis(axis, ndim)
        axis = int(axis)
    if nan_policy != "propagate":
        missing = [_nm.isnan(s) for s in samples]
        if any(m.any() for m in missing):
            if nan_policy == "raise":
                raise ValueError("The input contains nan values")
            if any(s.ndim != 1 for s in samples):
                raise NotImplementedError("nan_policy='omit' with a resampling `method` is only supported for "
                                          "one-dimensional samples")
            if paired:
                kept = ~_nm.any(_nm.stack(_nm.broadcast_arrays(*missing)), axis=0)
                samples = [s[kept] for s in samples]
            else:
                samples = [s[~m] for s, m in zip(samples, missing, strict=True)]
    if any(s.ndim and not s.shape[axis] for s in samples):
        rest = [_nm.moveaxis(_nm.atleast_1d(s), axis, -1).shape[:-1] for s in samples]
        warnings.warn("One or more sample arguments is too small; all returned values will be NaN.",
                      _axis.SmallSampleWarning, stacklevel=3)
        values = [_nm.full(_nm.broadcast_shapes(*rest), _nm.nan)[()] for _ in range(2)]
    else:
        values = run(samples, axis)
    if keepdims:
        shape = _axis.kept_shape(_nm.shape(values[0]), axes, ndim, True)
        values = [_nm.asarray(v).reshape(shape) for v in values]
    return values


@dataclass
class BootstrapResult:
    """What :func:`bootstrap` returns."""

    confidence_interval: Any
    bootstrap_distribution: Any
    standard_error: Any


def bootstrap(data, statistic, *, n_resamples=9999, batch=None, vectorized=None, paired=False, axis=0,
              confidence_level=0.95, alternative="two-sided", method="BCa", bootstrap_result=None, rng=_UNSET,
              random_state=_UNSET):
    """A confidence interval of ``statistic`` of the samples ``data`` from resamples of them with replacement.

    ``method`` is ``"percentile"``, ``"basic"`` or ``"BCa"``. With ``paired``, the samples are resampled together.
    ``bootstrap_result`` of an earlier call gives resamples to count with the new ones.
    """
    rng = _random_state(_given("bootstrap", rng, random_state))
    if vectorized not in (True, False, None):
        raise ValueError("`vectorized` must be `True`, `False`, or `None`.")
    if vectorized is None:
        vectorized = _has_axis(statistic)
    if not vectorized:
        statistic = _vectorize_statistic(statistic)
    if int(axis) != axis:
        raise ValueError("`axis` must be an integer.")
    axis = int(axis)
    try:
        n_samples = len(data)
    except TypeError:
        raise ValueError("`data` must be a sequence of samples.") from None
    if n_samples == 0:
        raise ValueError("`data` must contain at least one sample.")
    samples = []
    for sample in _broadcast_arrays(data, axis):
        if sample.shape[axis] <= 1:
            raise ValueError("each sample in `data` must contain two or more observations along `axis`.")
        samples.append(_nm.moveaxis(sample, axis, -1))
    if paired not in (True, False):
        raise ValueError("`paired` must be `True` or `False`.")
    if paired:
        n = samples[0].shape[-1]
        if any(s.shape[-1] != n for s in samples):
            raise ValueError("When `paired is True`, all samples must have the same length along `axis`")

        def statistic(i, axis=-1, paired_samples=samples, unpaired=statistic):
            return unpaired(*(s[..., i] for s in paired_samples), axis=axis)

        samples = [_nm.arange(n)]

    confidence_level = float(confidence_level)
    alternative = alternative.lower()
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("`alternative` must be one of {'two-sided', 'less', 'greater'}")
    if n_resamples != int(n_resamples) or n_resamples < 0:
        raise ValueError("`n_resamples` must be a non-negative integer.")
    n_resamples = int(n_resamples)
    if batch is not None and (batch != int(batch) or batch <= 0):
        raise ValueError("`batch` must be a positive integer or None.")
    method = method.lower()
    if method not in ("percentile", "basic", "bca"):
        raise ValueError("`method` must be in {'percentile', 'basic', 'bca'}")
    if bootstrap_result is not None and not hasattr(bootstrap_result, "bootstrap_distribution"):
        raise ValueError("`bootstrap_result` must have attribute `bootstrap_distribution'")
    if (not bootstrap_result or not _nm.size(bootstrap_result.bootstrap_distribution)) and n_resamples == 0:
        raise ValueError("Either `bootstrap_result.bootstrap_distribution.size` or `n_resamples` must be positive.")

    values = [] if bootstrap_result is None else [bootstrap_result.bootstrap_distribution]
    size = int(batch or n_resamples or 1)
    for start in range(0, n_resamples, size):
        count = min(size, n_resamples - start)
        drawn = [s[..., _integers(rng, 0, s.shape[-1], (count, s.shape[-1]))] for s in samples]
        values.append(statistic(*drawn, axis=-1))
    distribution = _nm.concatenate(values, axis=-1)

    alpha = (1 - confidence_level) / 2 if alternative == "two-sided" else 1 - confidence_level
    if method == "bca":
        levels = _bca_levels(samples, statistic, alpha, distribution, batch)[:2]
    else:
        alpha = _nm.asarray(alpha, dtype=_axis.floating(distribution))
        levels = alpha, 1 - alpha
    interval = quantile(distribution, _nm.stack(levels, axis=-1), axis=-1)
    if _nm.isnan(interval).any():
        warnings.warn(DegenerateDataWarning("The BCa confidence interval cannot be calculated. This problem is known "
                                            "to occur when the distribution is degenerate or the statistic is np.min."),
                      stacklevel=2)
    low, high = interval[..., 0], interval[..., 1]
    if method == "basic":
        observed = statistic(*samples, axis=-1)
        low, high = 2 * observed - high, 2 * observed - low
    if alternative == "less":
        low = _nm.full_like(low, -_nm.inf)
    elif alternative == "greater":
        high = _nm.full_like(high, _nm.inf)
    error = _nm.std(distribution, ddof=1, axis=-1)
    low, high, error = (_axis.scalar(_nm.asarray(v)) for v in (low, high, error))
    return BootstrapResult(ConfidenceInterval(low, high), distribution, error)


@dataclass
class MonteCarloTestResult:
    """What :func:`monte_carlo_test` returns."""

    statistic: Any
    pvalue: Any
    null_distribution: Any


def _extreme(alternative, distribution, observed, adjustment, n, dtype):
    """The p-value of ``observed`` among the statistics of ``distribution``, ties with it counted within rounding."""
    slack = _nm.abs(_nm.finfo(observed.dtype).eps * 100 * observed) if observed.dtype.kind == "f" else 0

    def fraction(chosen):
        return (_nm.count_nonzero(chosen, axis=0) + adjustment).astype(dtype) / (n + adjustment)

    if alternative == "less":
        p = fraction(distribution <= observed + slack)
    elif alternative == "greater":
        p = fraction(distribution >= observed - slack)
    else:
        p = _nm.minimum(fraction(distribution <= observed + slack), fraction(distribution >= observed - slack)) * 2
    return _nm.asarray(p, dtype=dtype)


def _check_batch(n_resamples, batch):
    if batch is not None and (batch != int(batch) or batch <= 0):
        raise ValueError("`batch` must be a positive integer or None.")


def monte_carlo_test(data=None, rvs=None, statistic=None, *, vectorized=None, n_resamples=9999, batch=None, alternative="two-sided",
                     axis=0, sample=_UNSET):
    """The p-value of ``statistic`` of ``data`` among those of samples of the same sizes drawn by ``rvs``, under the
    null hypothesis.
    """
    if sample is not _UNSET:
        data = sample
    if int(axis) != axis:
        raise ValueError("`axis` must be an integer.")
    axis = int(axis)
    if vectorized not in (True, False, None):
        raise ValueError("`vectorized` must be `True`, `False`, or `None`.")
    if not isinstance(rvs, Sequence):
        rvs, data = (rvs,), (data,)
    if not all(callable(r) for r in rvs):
        raise TypeError("`rvs` must be callable or sequence of callables.")
    if not hasattr(data, "__len__") or len(rvs) != len(data):
        raise ValueError("If `rvs` is a sequence, `len(rvs)` must equal `len(data)`.")
    if not callable(statistic):
        raise TypeError("`statistic` must be callable.")
    if vectorized is None:
        try:
            vectorized = _has_axis(statistic)
        except ValueError as e:
            raise ValueError(f"Signature inspection of {statistic=} failed; pass `vectorize` explicitly.") from e
    if not vectorized:
        statistic = _vectorize_statistic(statistic)
    samples = [_nm.asarray(d) for d in data]
    dtype = _axis.floating(*samples)
    samples = [_nm.moveaxis(_nm.atleast_1d(s), axis, -1) for s in _broadcast_arrays(samples, axis)]
    if n_resamples != int(n_resamples) or n_resamples <= 0:
        raise ValueError("`n_resamples` must be a positive integer.")
    n_resamples = int(n_resamples)
    _check_batch(n_resamples, batch)
    alternative = alternative.lower()
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError("`alternative` must be in {'two-sided', 'greater', 'less'}")

    observed = _nm.asarray(statistic(*samples, axis=-1))
    size = int(batch or n_resamples)
    values = []
    for start in range(0, n_resamples, size):
        count = min(size, n_resamples - start)
        drawn = [r(size=(count, s.shape[-1])) for r, s in zip(rvs, samples, strict=True)]
        values.append(statistic(*drawn, axis=-1))
    distribution = _nm.concatenate(values).reshape((-1,) + (1,) * observed.ndim)
    p = _nm.clip(_extreme(alternative, distribution, observed, 1, n_resamples, dtype), 0.0, 1.0)
    return MonteCarloTestResult(_axis.scalar(observed), _axis.scalar(p), distribution)


@dataclass
class PowerResult:
    """What :func:`power` returns."""

    power: Any
    pvalues: Any


def _takes(function):
    """``function`` given only those of the keywords that it has."""
    try:
        keys = set(_signature(function).parameters)
    except ValueError:
        keys = {"size"}

    def wrapped(*args, **kwargs):
        return function(*args, **{k: v for k, v in kwargs.items() if k in keys})

    return wrapped


def power(test, rvs, n_observations, *, significance=0.01, vectorized=None, n_resamples=10000, batch=None, kwargs=None):
    """The fraction of samples drawn by ``rvs`` for which ``test`` gives a p-value of at most ``significance``."""
    if vectorized not in (True, False, None):
        raise ValueError("`vectorized` must be `True`, `False`, or `None`.")
    if not isinstance(rvs, Sequence):
        rvs, n_observations = (rvs,), (n_observations,)
    if not all(callable(r) for r in rvs):
        raise TypeError("`rvs` must be callable or sequence of callables.")
    if len(rvs) != len(n_observations):
        raise ValueError("If `rvs` is a sequence, `len(rvs)` must equal `len(n_observations)`.")
    kwargs = {} if kwargs is None else kwargs
    if not isinstance(kwargs, dict):
        raise TypeError("`kwargs` must be a dictionary that maps keywords to arrays.")
    significance = _nm.asarray(significance)
    if significance.dtype.kind != "f":
        raise ValueError("`significance` must be of floating point dtype.")
    if significance.min() < 0.0 or significance.max() > 1.0:
        raise ValueError("All elements of `significance` must be between 0. and 1.")
    drawers = [_takes(r) for r in rvs]
    table = _nm.stack(_nm.broadcast_arrays(*n_observations, *kwargs.values()))
    shape = table.shape[1:]
    table = table[None] if table.ndim == 1 else table.reshape((table.shape[0], -1)).T
    counts = table[:, :len(rvs)].astype(_nm.int64).tolist()
    values = table[:, len(rvs):]
    if not callable(test):
        raise TypeError("`test` must be callable.")
    if vectorized is None:
        vectorized = _has_axis(test)
    test = _takes(test if vectorized else _vectorize_statistic(test))
    if n_resamples != int(n_resamples) or n_resamples <= 0:
        raise ValueError("`n_resamples` must be a positive integer.")
    n_resamples = int(n_resamples)
    _check_batch(n_resamples, batch)
    size = int(batch or n_resamples)

    pvalues = []
    for i, row in enumerate(counts):
        given = dict(zip(kwargs, values[i], strict=True))
        parts = []
        for start in range(0, n_resamples, size):
            count = min(size, n_resamples - start)
            drawn = [r(size=(count, n), **given) for r, n in zip(drawers, row, strict=True)]
            out = test(*drawn, **given, axis=-1)
            parts.append(_nm.asarray(getattr(out, "pvalue", out)))
        pvalues.append(_nm.concatenate(parts, axis=-1))
    # A test may give several p-values for a sample, along the leading axes.
    shape += pvalues[0].shape[:-1]
    pvalues = _nm.concatenate(pvalues, axis=0).reshape(shape + (-1,))
    if significance.ndim > 0:
        dims = tuple(range(significance.ndim, pvalues.ndim + significance.ndim))
        significance = _nm.expand_dims(significance, dims)
    powers = _nm.mean((pvalues < significance).astype(float), axis=-1)
    return PowerResult(_axis.scalar(powers), _axis.scalar(pvalues))


def _partitions(sizes):
    """Every split of ``range(sum(sizes))`` into groups of ``sizes``, each as one array of indices."""

    def split(left, sizes):
        if not sizes:
            yield [left]
            return
        for chosen in itertools.combinations(left, sizes[0]):
            chosen = set(chosen)
            for rest in split(left - chosen, sizes[1:]):
                yield [chosen, *rest]

    for groups in split(set(range(sum(sizes))), list(sizes)):
        yield [i for group in groups for i in group]


def _held(count):
    """Raises ``MemoryError`` for a null distribution that cannot be held, before it is begun."""
    if count > 2**30:
        raise MemoryError("the null distribution is too large to hold")


def _batches(items, size):
    items = iter(items)
    while chunk := list(itertools.islice(items, size)):
        yield chunk


def _null_independent(data, statistic, n_resamples, batch, rng):
    """The statistics of the observations of all samples dealt out to them again."""
    sizes = [s.shape[-1] for s in data]
    ends = list(itertools.accumulate(sizes, initial=0))
    total = ends[-1]
    most = math.prod(math.comb(n, k) for n, k in zip(ends[1:], ends[:-1], strict=True))
    exact = n_resamples >= most
    _held(min(n_resamples, most))
    if exact:
        n_resamples = most
        orders = _partitions(sizes)
    else:
        orders = (rng.permutation(total) for _ in range(n_resamples))
    batch = batch or int(n_resamples)
    joined = _nm.concatenate(data, axis=-1)
    values = []
    for chunk in _batches(orders, batch):
        indices = _nm.asarray(chunk) if exact else _nm.stack(chunk)
        dealt = _nm.moveaxis(joined[..., indices], -2, 0)
        parts = [dealt[..., i:j] for i, j in itertools.pairwise(ends)]
        values.append(statistic(*parts, axis=-1))
    return _nm.concatenate(values, axis=0), n_resamples, exact


def _null_pairings(data, statistic, n_resamples, batch, rng):
    """The statistics of the observations of each sample put in another order."""
    n_samples, n = len(data), data[0].shape[-1]
    # The number of orders, or `n_resamples + 1` if there are more than that.
    orders, most = 1, 1
    for i in range(2, n + 1):
        orders *= i
        most = orders**n_samples
        if most > n_resamples:
            break
    exact = n_resamples >= most
    _held(min(n_resamples, most))
    if exact:
        n_resamples = most
        batch = batch or int(n_resamples)
        chunks = _batches(itertools.product(*(itertools.permutations(range(n)) for _ in range(n_samples))), batch)
    else:
        batch = min(batch or int(n_resamples), n_resamples)

        def shuffled():
            tile = _nm.tile(_nm.arange(n), (batch, n_samples, 1)) if hasattr(rng, "permuted") else None
            for start in range(0, n_resamples, batch):
                count = min(batch, n_resamples - start)
                if tile is None:
                    yield _nm.argsort(rng.random(size=(count, n_samples, n)), axis=-1)
                else:
                    yield rng.permuted(tile, axis=-1)[:count]

        chunks = shuffled()
    values = []
    for chunk in chunks:
        indices = _nm.swapaxes(_nm.asarray(chunk), 0, 1)
        parts = [_nm.moveaxis(data[i][..., indices[i]], -2, 0) for i in range(n_samples)]
        values.append(statistic(*parts, axis=-1))
    return _nm.concatenate(values, axis=0), n_resamples, exact


def _null_samples(data, statistic, n_resamples, batch, rng):
    """The statistics of the values of each observation exchanged between the samples, or, for one sample, given
    random signs.
    """
    n_samples = len(data)
    if n_samples == 1:
        data = [data[0], -data[0]]
    stacked = _nm.swapaxes(_nm.stack(data, axis=0), 0, -1)

    def restored(*observations, axis):
        back = _nm.swapaxes(_nm.stack(observations, axis=0), 0, -1)
        if n_samples == 1:
            back = back[0:1, ...]
        return statistic(*(back[i] for i in range(back.shape[0])), axis=axis)

    return _null_pairings([stacked[i] for i in range(stacked.shape[0])], restored, n_resamples, batch, rng)


@dataclass
class PermutationTestResult:
    """What :func:`permutation_test` returns."""

    statistic: Any
    pvalue: Any
    null_distribution: Any


def permutation_test(data, statistic, *, permutation_type="independent", vectorized=None, n_resamples=9999,
                     batch=None, alternative="two-sided", axis=0, rng=_UNSET, random_state=_UNSET):
    """The p-value of ``statistic`` of the samples ``data`` among its values under permutations of them.

    ``permutation_type`` is ``"independent"`` (the observations are dealt out to the samples again), ``"samples"``
    (the values of each observation are exchanged between the samples) or ``"pairings"`` (the observations of each
    sample are reordered). The test is exact when ``n_resamples`` is at least the number of permutations.
    """
    rng = _given("permutation_test", rng, random_state)
    if int(axis) != axis:
        raise ValueError("`axis` must be an integer.")
    axis = int(axis)
    permutation_type = permutation_type.lower()
    if permutation_type not in ("samples", "pairings", "independent"):
        raise ValueError("`permutation_type` must be in {'samples', 'pairings', 'independent'}.")
    if vectorized not in (True, False, None):
        raise ValueError("`vectorized` must be `True`, `False`, or `None`.")
    if vectorized is None:
        vectorized = _has_axis(statistic)
    message = "`data` must be a tuple containing at least two samples"
    try:
        if len(data) < 2 and permutation_type == "independent":
            raise ValueError(message)
    except TypeError:
        raise TypeError(message) from None
    if not vectorized:
        statistic = _vectorize_statistic(statistic)
    samples = []
    for sample in _broadcast_arrays([_nm.atleast_1d(d) for d in data], axis):
        if sample.shape[axis] <= 1:
            raise ValueError("each sample in `data` must contain two or more observations along `axis`.")
        samples.append(_nm.moveaxis(sample, axis, -1))
    if not math.isinf(n_resamples) and n_resamples != int(n_resamples) or n_resamples <= 0:
        raise ValueError("`n_resamples` must be a positive integer.")
    n_resamples = n_resamples if math.isinf(n_resamples) else int(n_resamples)
    _check_batch(n_resamples, batch)
    batch = None if batch is None else int(batch)
    alternative = alternative.lower()
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError("`alternative` must be in {'two-sided', 'greater', 'less'}")
    rng = _random_state(rng)
    dtype = _axis.floating(*samples)

    observed = _nm.asarray(statistic(*samples, axis=-1))
    null = {"pairings": _null_pairings, "samples": _null_samples, "independent": _null_independent}[permutation_type]
    distribution, n_resamples, exact = null(samples, statistic, n_resamples, batch, rng)
    p = _extreme(alternative, distribution, observed, 0 if exact else 1, n_resamples, dtype)
    p = _nm.clip(_nm.where(_nm.isnan(observed), _nm.nan, p), 0.0, 1.0).astype(dtype)
    return PermutationTestResult(_axis.scalar(observed), _axis.scalar(p), distribution)


@dataclass
class ResamplingMethod:
    """How a test resamples."""

    n_resamples: int = 9999
    batch: Any = None


@dataclass
class MonteCarloMethod(ResamplingMethod):
    """Asks a test for a Monte Carlo p-value, as its ``method``: the arguments are those of
    :func:`monte_carlo_test`, and ``rng`` seeds the ``rvs`` that the test chooses if none are given.
    """

    rvs: Any = None
    rng: Any = None

    def __init__(self, n_resamples=9999, batch=None, rvs=None, rng=None):
        if rvs is not None and rng is not None:
            raise ValueError("Use of `rvs` and `rng` are mutually exclusive.")
        self.n_resamples, self.batch, self.rvs, self.rng = n_resamples, batch, rvs, rng

    def _asdict(self):
        return {"n_resamples": self.n_resamples, "batch": self.batch, "rvs": self.rvs, "rng": self.rng}


@dataclass
class PermutationMethod(ResamplingMethod):
    """Asks a test for the p-value of :func:`permutation_test`, as its ``method``, with these arguments."""

    rng: Any
    _rng: Any = field(init=False, repr=False, default=None)

    @property
    def random_state(self):
        return self._random_state

    @random_state.setter
    def random_state(self, value):
        self._random_state = value

    @property
    def rng(self):
        return self._rng

    def __init__(self, n_resamples=9999, batch=None, random_state=None, *, rng=None):
        self._rng, self._random_state = rng, random_state
        super().__init__(n_resamples=n_resamples, batch=batch)

    def _asdict(self):
        out = {"n_resamples": self.n_resamples, "batch": self.batch}
        if self.rng is not None:
            out["rng"] = self.rng
        if self.random_state is not None:
            out["random_state"] = self.random_state
        return out


@dataclass
class BootstrapMethod(ResamplingMethod):
    """Asks for the confidence interval of :func:`bootstrap`, as a ``method``, with these arguments."""

    rng: Any
    _rng: Any = field(init=False, repr=False, default=None)
    method: str = "BCa"

    @property
    def random_state(self):
        return self._random_state

    @random_state.setter
    def random_state(self, value):
        self._random_state = value

    @property
    def rng(self):
        return self._rng

    def __init__(self, n_resamples=9999, batch=None, random_state=None, method="BCa", *, rng=None):
        self._rng, self._random_state, self.method = rng, random_state, method
        super().__init__(n_resamples=n_resamples, batch=batch)

    def _asdict(self):
        out = {"n_resamples": self.n_resamples, "batch": self.batch, "method": self.method}
        if self.rng is not None:
            out["rng"] = self.rng
        if self.random_state is not None:
            out["random_state"] = self.random_state
        return out
