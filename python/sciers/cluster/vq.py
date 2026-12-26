"""``scipy.cluster.vq`` on the Rust core: vector quantization and k-means.

``rng`` takes a generator of ``numers.random`` or of NumPy, or a seed for ``default_rng``; the older ``seed`` takes a
generator or a seed for ``RandomState``. Without either, the global state of ``numers.random`` is used. Its streams are
those of NumPy, so a seed gives the clusters that SciPy would give.
"""

import warnings as _warnings

import numers as _nm

from .._rng import default_rng
from .._sciers import _cluster
from ..spatial import distance as _distance

__all__ = ["ClusterError", "kmeans", "kmeans2", "py_vq", "vq", "whiten"]


class ClusterError(Exception):
    """An ``Exception`` raised during clustering."""


_UNSET = object()


def _asarray(x, check_finite):
    x = _nm.asarray(x)
    if check_finite and x.dtype.kind in "fc" and not _nm.isfinite(x).all():
        raise ValueError("array must not contain infs or NaNs")
    return x


def _generator(rng, seed):
    if rng is not _UNSET:
        if seed is not _UNSET:
            raise TypeError("got multiple values for argument now known as `rng`. Specify one of `rng` or `seed`.")
        if rng is None or hasattr(rng, "choice"):
            return _nm.random if rng is None else rng
        return default_rng(rng)
    if seed is _UNSET or seed is None:
        return _nm.random
    if hasattr(seed, "choice"):
        return seed
    return _nm.random.RandomState(seed)


def whiten(obs, check_finite=True):
    """Every feature (column) of ``obs`` divided by its standard deviation over the observations (rows)."""
    obs, constant = _cluster.whiten(_asarray(obs, check_finite))
    if constant and check_finite:
        _warnings.warn("Some columns have standard deviation zero. The values of these columns will not change.",
                       RuntimeWarning, stacklevel=2)
    return obs


def vq(obs, code_book, check_finite=True):
    """``(code, dist)``: for every observation the index of the nearest code and the distance to it."""
    obs, code_book = _asarray(obs, check_finite), _asarray(code_book, check_finite)
    dtype = _nm.result_type(obs, code_book)
    if dtype.kind == "f":
        return _cluster.quantize(obs.astype(dtype), code_book.astype(dtype))
    if obs.ndim != code_book.ndim:
        raise ValueError("Observation and code_book should have the same rank")
    code, dist = _cluster.quantize(obs, code_book)
    return code.astype(_nm.int64), dist


def _py_vq(obs, code_book, check_finite=True):
    obs, code_book = _asarray(obs, check_finite), _asarray(code_book, check_finite)
    if obs.ndim != code_book.ndim:
        raise ValueError("Observation and code_book should have the same rank")
    if obs.ndim == 1:
        obs, code_book = obs[:, None], code_book[:, None]
    dist = _distance.cdist(obs, code_book)
    return dist.argmin(axis=1), dist.min(axis=1)


def py_vq(obs, code_book, check_finite=True):
    """:func:`vq` in double precision. Deprecated, as in SciPy: use :func:`vq`."""
    _warnings.warn("`py_vq` will be removed when SciPy removes it, in 1.20. Use `vq` instead.", DeprecationWarning,
                   stacklevel=2)
    return _py_vq(obs, code_book, check_finite)


def kmeans(obs, k_or_guess, iter=20, thresh=1e-5, check_finite=True, *, rng=_UNSET, seed=_UNSET):
    """``(code_book, distortion)`` of k-means on the observations ``obs``.

    ``k_or_guess`` is a code book to start from, or the number of codes: then the best of ``iter`` runs, each from
    other observations, is returned. A run ends when the mean distance changes by ``thresh`` or less. Codes that no
    observation is nearest to are dropped.
    """
    obs = _asarray(obs, check_finite)
    guess = _asarray(k_or_guess, check_finite)
    if iter < 1:
        raise ValueError(f"iter must be at least 1, got {iter}")
    if guess.size != 1:
        if guess.size < 1:
            raise ValueError(f"Asked for 0 clusters. Initial book was {guess}")
        book, dist = _cluster.kmeans(obs, guess, thresh)
        return book, dist[()]
    k = int(guess.item())
    if k != guess.item():
        raise ValueError("If k_or_guess is a scalar, it must be an integer.")
    if k < 1:
        raise ValueError(f"Asked for {k} clusters.")
    generator = _generator(rng, seed)
    best_book, best_dist = None, _nm.inf
    for _ in range(iter):
        book, dist = _cluster.kmeans(obs, _points(obs, k, generator), thresh)
        dist = dist[()]
        if best_book is None or dist < best_dist:
            best_book, best_dist = book, dist
    return best_book, best_dist


def _points(data, k, rng):
    """``k`` different observations."""
    return data[_nm.asarray(rng.choice(data.shape[0], size=k, replace=False))]


def _random(data, k, rng):
    """``k`` samples of the Gaussian with the mean and covariance of the observations."""
    mean = data.mean(axis=0)
    if data.ndim == 1:
        x = _nm.asarray(rng.standard_normal(size=k)) * _nm.sqrt(data.var(ddof=1))
    elif data.shape[1] > data.shape[0]:
        # The covariance is singular, so the sample is made from the singular vectors.
        _, s, vh = _nm.linalg.svd(data - mean, full_matrices=False)
        x = _nm.asarray(rng.standard_normal(size=(k, s.size)))
        x = x @ (s[:, None] * vh / _nm.sqrt(data.shape[0] - 1.0))
    else:
        covariance = _nm.atleast_2d(_nm.cov(data.T))
        x = _nm.asarray(rng.standard_normal(size=(k, mean.size)))
        x = x @ _nm.linalg.cholesky(covariance).T
    return x + mean


def _plusplus(data, k, rng):
    """k-means++ (Arthur and Vassilvitskii): observations far from those chosen are likelier to be next."""
    points = data[:, None] if data.ndim == 1 else data
    chosen = _nm.empty((k, points.shape[1]))
    for i in range(k):
        if i == 0:
            draw = rng.integers if hasattr(rng, "integers") else rng.randint
            index = int(draw(points.shape[0]))
        else:
            d2 = _distance.cdist(chosen[:i], points, metric="sqeuclidean").min(axis=0)
            index = int(_nm.searchsorted((d2 / d2.sum()).cumsum(), rng.uniform()))
        chosen[i] = points[index]
    return chosen[:, 0] if data.ndim == 1 else chosen


_INIT = {"random": _random, "points": _points, "++": _plusplus}


def _warn_empty():
    _warnings.warn("One of the clusters is empty. Re-run kmeans with a different initialization.", stacklevel=3)


def _raise_empty():
    raise ClusterError("One of the clusters is empty. Re-run kmeans with a different initialization.")


_MISSING = {"warn": _warn_empty, "raise": _raise_empty}


def kmeans2(data, k, iter=10, thresh=1e-5, minit="random", missing="warn", check_finite=True, *, rng=_UNSET,
            seed=_UNSET):
    """``(centroid, label)`` after ``iter`` steps of k-means.

    ``k`` is the number of clusters, started as ``minit`` says (``"random"``, ``"points"`` or ``"++"``), or the
    centroids to start from. ``missing`` says what to do about a cluster without observations. ``thresh`` is unused,
    as in SciPy.
    """
    if int(iter) < 1:
        raise ValueError(f"Invalid iter ({iter}), must be a positive integer.")
    try:
        missed = _MISSING[missing]
    except KeyError as e:
        raise ValueError(f"Unknown missing method {missing!r}") from e
    data = _asarray(data, check_finite)
    code_book = _nm.array(k)
    if data.ndim not in (1, 2):
        raise ValueError("Input of rank > 2 is not supported.")
    if data.size < 1 or code_book.size < 1:
        raise ValueError("Empty input is not supported.")
    if minit == "matrix" or code_book.size > 1:
        if data.ndim != code_book.ndim:
            raise ValueError("k array doesn't match data rank")
        clusters = code_book.shape[0]
        if data.ndim > 1 and code_book.shape[1] != data.shape[1]:
            raise ValueError("k array doesn't match data dimension")
    else:
        number = code_book.item()
        clusters = int(number)
        if clusters < 1:
            raise ValueError(f"Cannot ask kmeans2 for {clusters} clusters (k was {code_book})")
        if clusters != number:
            _warnings.warn("k was not an integer, was converted.", stacklevel=2)
        try:
            init = _INIT[minit]
        except KeyError as e:
            raise ValueError(f"Unknown init method {minit!r}") from e
        code_book = init(data, clusters, _generator(rng, seed))
    for _ in range(int(iter)):
        label = vq(data, code_book, check_finite=check_finite)[0]
        new, count = _cluster.update_cluster_means(data, label, clusters)
        has_members = count > 0
        if not has_members.all():
            missed()
            new[~has_members] = code_book[~has_members]
        code_book = new
    return code_book, label
