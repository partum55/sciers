"""Multiscale graph correlation."""

import warnings

import numers as _nm

from ..._sciers import _stats_statistics as _rs
from ...spatial.distance import cdist
from ._resampling import _random_state
from ._result import bunch

__all__ = ["multiscale_graphcorr"]

MGCResult = bunch("MGCResult", "statistic pvalue mgc_dict")


def _euclidean(x):
    return cdist(x, x)


def multiscale_graphcorr(x, y, compute_distance=_euclidean, reps=1000, workers=1, is_twosamp=False, random_state=None):
    """The multiscale graph correlation of the observations in the rows of ``x`` and ``y``, and its p-value by
    ``reps`` permutations.

    ``compute_distance`` gives the matrix of distances of the rows of an array; with ``None``, ``x`` and ``y`` are such
    matrices. With ``is_twosamp``, or different numbers of rows, the test is whether two samples have one distribution.
    """
    if not isinstance(x, _nm.ndarray) or not isinstance(y, _nm.ndarray):
        raise ValueError("x and y must be ndarrays")  # noqa: TRY004 - SciPy raises this
    if x.ndim == 1:
        x = x[:, None]
    elif x.ndim != 2:
        raise ValueError(f"Expected a 2-D array `x`, found shape {x.shape}")
    if y.ndim == 1:
        y = y[:, None]
    elif y.ndim != 2:
        raise ValueError(f"Expected a 2-D array `y`, found shape {y.shape}")
    (nx, px), (ny, py) = x.shape, y.shape
    if _nm.isnan(x).any() or _nm.isnan(y).any():
        raise ValueError("The input contains nan values")
    if _nm.isinf(x).any() or _nm.isinf(y).any():
        raise ValueError("Inputs contain infinities")
    if nx != ny:
        if px != py:
            raise ValueError("Shape mismatch, x and y must have shape [n, p] and [n, q] or have shape [n, p] and "
                             "[m, p].")
        is_twosamp = True
    if nx < 5 or ny < 5:
        raise ValueError("MGC requires at least 5 samples to give reasonable results.")
    x, y = x.astype(_nm.float64), y.astype(_nm.float64)
    if not callable(compute_distance) and compute_distance is not None:
        raise ValueError("Compute_distance must be a function.")
    if not isinstance(reps, int) or reps < 0:
        raise ValueError("Number of reps must be an integer greater than 0.")
    if reps < 1000:
        warnings.warn("The number of replications is low (under 1000), and p-value calculations may be unreliable. Use "
                      "the p-value result, with caution!", RuntimeWarning, stacklevel=2)
    if is_twosamp:
        if compute_distance is None:
            raise ValueError("Cannot run if inputs are distance matrices")
        x, y = (_nm.concatenate([x, y], axis=0),
                _nm.concatenate([_nm.zeros(nx), _nm.ones(ny)]).reshape((-1, 1)))
    if compute_distance is not None:
        x, y = compute_distance(x), compute_distance(y)
    x, y = _nm.asarray(x, dtype=_nm.float64), _nm.asarray(y, dtype=_nm.float64)
    n = len(x)
    if x.shape != (n, n) or y.shape != (n, n):
        raise ValueError("the distances must be square matrices of the same size")
    if not callable(workers) and (int(workers) != workers or (workers < 1 and workers != -1)):
        raise ValueError("Number of workers specified must be -1, an int >= 1, or an object with a 'map' method")
    flat_x, flat_y = x.reshape(-1).tolist(), y.reshape(-1).tolist()
    statistic, values, rows, columns, scale = _rs.graph_correlation(flat_x, flat_y, n)
    mgc_map = _nm.asarray(values).reshape((rows, columns))
    opt_scale = rows * columns if scale is None else list(scale)

    if reps > 2**30:
        raise MemoryError("the null distribution is too large to hold")
    # A generator for every permutation, as SciPy draws them.
    seeds = _random_state(random_state)
    orders = [_nm.random.RandomState(_integers_of(seeds)).permutation(n) for _ in range(reps)]
    if callable(workers):
        null = list(workers(lambda order: _rs.graph_correlation(flat_x, y[order][:, order].reshape(-1).tolist(), n)[0],
                            orders))
    else:
        orders = _nm.concatenate(orders).tolist() if orders else []
        null = _rs.graph_correlation_null(flat_x, flat_y, n, orders)
    null = _nm.asarray(null, dtype=_nm.float64)
    pvalue = (1 + (null >= statistic).sum()) / (1 + reps)
    result = MGCResult(_nm.float64(statistic), pvalue, {"mgc_map": mgc_map, "opt_scale": opt_scale, "null_dist": null})
    result.stat = result.statistic
    return result


def _integers_of(rng):
    """Four seeds of 32 bits."""
    if isinstance(rng, _nm.random.Generator):
        return rng.integers(1 << 32, size=4, dtype=_nm.uint32)
    return rng.randint(1 << 32, size=4, dtype=_nm.uint32)
