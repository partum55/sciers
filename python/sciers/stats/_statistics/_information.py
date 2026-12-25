"""Entropies, distances between samples, and statistics of angles and directions."""

import math
import operator
import warnings

import numers as _nm

from ... import sparse as _sparse
from ...optimize import LinearConstraint, milp
from ...spatial.distance import cdist
from . import _axis

__all__ = [
    "circmean", "circstd", "circvar", "differential_entropy", "directional_stats", "energy_distance", "entropy",
    "wasserstein_distance", "wasserstein_distance_nd",
]


def _one(name, samples, params=(), **kwargs):
    return _axis.reduce(name, samples, params, **kwargs)[0][0]


def _data(x):
    return x if x is None or _nm.ma.isMaskedArray(x) else _nm.atleast_1d(x)


def _log_base(base):
    """``base`` as the core takes it, NaN for none."""
    if base is None:
        return _nm.nan
    if base <= 0:
        raise ValueError("`base` must be a positive number or `None`.")
    return base


def entropy(pk, qk=None, base=None, axis=0, *, nan_policy="propagate", keepdims=False):
    """The Shannon entropy of the probabilities ``pk``, or their Kullback-Leibler divergence from ``qk``; both are
    scaled to add up to 1.
    """
    result = _one("entropy", [_data(pk), _data(qk)], (_log_base(base),), axis=axis, nan_policy=nan_policy,
                  keepdims=keepdims)
    return result * _nm.nan if base is not None and math.isnan(base) else result


def differential_entropy(values, *, window_length=None, base=None, axis=0, method="auto", nan_policy="propagate",
                         keepdims=False):
    """An estimate from a sample of the entropy of a continuous distribution, from the spacings of its values."""
    values = _data(values)
    if base is not None and math.isnan(base):
        result = differential_entropy(values, window_length=window_length, axis=axis, method=method,
                                      nan_policy=nan_policy, keepdims=keepdims)
        return result * _nm.nan
    base_param = _log_base(base)
    method = method.lower()
    methods = ("vasicek", "van es", "correa", "ebrahimi", "auto")
    if method not in methods:
        raise ValueError(f"`method` must be one of {set(methods)}")
    params = [base_param]
    if window_length is not None:
        window_length = operator.index(window_length)
        params.append(max(window_length, 0))
    data = _axis.split_mask(values)[0]
    # As SciPy: a single sample that is too small gives NaN with a warning, many of them an error.
    if axis is not None and data.ndim > 1 and data.size:
        axes = _axis.check_axis(axis, data.ndim)
        n = math.prod(data.shape[i] for i in axes)
        m = math.floor(math.sqrt(n) + 0.5) if window_length is None else window_length
        if not 2 <= 2 * m < n:
            raise ValueError(f"Window length ({m}) must be positive and less than half the sample size ({n}).")
    return _one("differential_entropy", [values], params, word=method, axis=axis, nan_policy=nan_policy,
                keepdims=keepdims)


# -- Distances ---------------------------------------------------------------------------------------------------------

def _distribution(values, weights):
    values = _nm.asarray(values, dtype=_nm.float64)
    if len(values) == 0:
        raise ValueError("Distribution can't be empty.")
    if weights is None:
        return values, None
    weights = _nm.asarray(weights, dtype=_nm.float64)
    if len(weights) != len(values):
        raise ValueError("Value and weight array-likes for the same empirical distribution must be of the same size.")
    if (weights < 0).any():
        raise ValueError("All weights must be non-negative.")
    if not 0 < weights.sum() < _nm.inf:
        raise ValueError("Weight array-like sum must be positive and finite. Set as None for an equal distribution of "
                         "weight.")
    return values, weights


def _cdf_distance(p, u_values, v_values, u_weights, v_weights):
    u, uw = _distribution(u_values, u_weights)
    v, vw = _distribution(v_values, v_weights)
    if u.ndim != 1 or v.ndim != 1:
        raise ValueError("The values must be one-dimensional.")
    lists = [None if x is None else x.tolist() for x in (u, v, uw, vw)]
    result = _axis._rs.cdf_distance(p, *lists)
    if math.isnan(result) and (_nm.isinf(u).any() or _nm.isinf(v).any()):
        warnings.warn("invalid value encountered in subtract", RuntimeWarning, stacklevel=3)
    return _nm.float64(result)


def wasserstein_distance(u_values, v_values, u_weights=None, v_weights=None):
    """The first Wasserstein, or earth mover's, distance between two samples of one dimension."""
    return _cdf_distance(1, u_values, v_values, u_weights, v_weights)


def energy_distance(u_values, v_values, u_weights=None, v_weights=None):
    """The energy distance between two samples of one dimension."""
    return math.sqrt(2) * _cdf_distance(2, u_values, v_values, u_weights, v_weights)


def wasserstein_distance_nd(u_values, v_values, u_weights=None, v_weights=None):
    """The first Wasserstein distance between two sets of points, the rows of ``u_values`` and ``v_values``, by the
    linear program of its dual.
    """
    m, n = len(u_values), len(v_values)
    u_values, v_values = _nm.asarray(u_values), _nm.asarray(v_values)
    if u_values.ndim > 2 or v_values.ndim > 2:
        raise ValueError("Invalid input values. The inputs must have either one or two dimensions.")
    if u_values.ndim != v_values.ndim:
        raise ValueError("Invalid input values. Dimensions of inputs must be equal.")
    if u_values.ndim == 1:
        return _cdf_distance(1, u_values, v_values, u_weights, v_weights)
    u_values, u_weights = _distribution(u_values, u_weights)
    v_values, v_weights = _distribution(v_values, v_weights)
    if u_values.shape[1] != v_values.shape[1]:
        raise ValueError("Invalid input values. If two-dimensional, `u_values` and `v_values` must have the same "
                         "number of columns.")
    infinite = _nm.isinf(u_values).any(), _nm.isinf(v_values).any()
    if any(infinite):
        return _nm.float64(_nm.nan if all(infinite) else _nm.inf)
    upper = _sparse.block_diag((_sparse.coo_array(_nm.ones((1, n))),) * m)
    lower = _sparse.hstack((_sparse.eye_array(n),) * m)
    constraint = _sparse.vstack((upper, lower))
    cost = cdist(u_values, v_values).ravel()
    p_u = _nm.full(m, 1 / m) if u_weights is None else u_weights / u_weights.sum()
    p_v = _nm.full(n, 1 / n) if v_weights is None else v_weights / v_weights.sum()
    result = milp(c=-_nm.concatenate((p_u, p_v)), constraints=LinearConstraint(A=constraint.T, ub=cost),
                  bounds=(-_nm.inf, _nm.inf))
    return -result.fun


# -- Angles and directions ---------------------------------------------------------------------------------------------

def _circular(name, samples, high, low, axis, nan_policy, keepdims, normalize=False):
    return _one(name, [_data(samples)], (low, high, normalize), axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def circmean(samples, high=2 * math.pi, low=0, axis=None, nan_policy="propagate", *, keepdims=False):
    """The mean of angles, or of anything that repeats from ``low`` to ``high``."""
    return _circular("circmean", samples, high, low, axis, nan_policy, keepdims)


def circvar(samples, high=2 * math.pi, low=0, axis=None, nan_policy="propagate", *, keepdims=False):
    """The circular variance of angles: 1 less the length of the mean of their unit vectors."""
    return _circular("circvar", samples, high, low, axis, nan_policy, keepdims)


def circstd(samples, high=2 * math.pi, low=0, axis=None, nan_policy="propagate", *, normalize=False, keepdims=False):
    """The circular standard deviation of angles, in their units, or in radians if ``normalize``."""
    return _circular("circstd", samples, high, low, axis, nan_policy, keepdims, normalize)


class DirectionalStats:
    """What :func:`directional_stats` gives."""

    def __init__(self, mean_direction, mean_resultant_length):
        self.mean_direction = mean_direction
        self.mean_resultant_length = mean_resultant_length

    def __repr__(self):
        return (f"DirectionalStats(mean_direction={self.mean_direction}, "
                f"mean_resultant_length={self.mean_resultant_length})")


def _length(vectors):
    """The Euclidean lengths along the last axis, which is kept. ``linalg.norm`` of numers 2.0 gives 0 for a vector
    of NaNs.
    """
    return _nm.sqrt((vectors * vectors).sum(axis=-1, keepdims=True))


def directional_stats(samples, *, axis=0, normalize=True):
    """The mean direction of vectors, the last axis of ``samples``, over ``axis``, and the length of the mean of their
    unit vectors.
    """
    samples = _nm.asarray(samples)
    if samples.ndim < 2:
        raise ValueError(f"samples must at least be two-dimensional. Instead samples has shape: {samples.shape!r}")
    samples = _nm.moveaxis(samples.astype(_axis.floating(samples)), axis, 0)
    if normalize:
        samples = samples / _length(samples)
    if samples.shape[0]:
        mean = samples.mean(axis=0)
    else:
        mean = _nm.full(samples.shape[1:], _nm.nan, dtype=samples.dtype)
    length = _length(mean)
    length_1 = _nm.squeeze(length, -1)
    return DirectionalStats(mean / length, _axis.scalar(length_1))
