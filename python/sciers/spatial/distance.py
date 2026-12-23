"""``scipy.spatial.distance`` on the Rust core.

``cdist`` and ``pdist`` compute in ``float64`` and give ``numers.Array``. Named metrics run in Rust, on several threads
for large inputs; Python functions are called for one pair of rows after the other.
"""

import warnings as _warnings

import numers as _nm

from .._sciers import _spatial
from ._pairs import (
    _validate_weights,
    braycurtis,
    canberra,
    chebyshev,
    cityblock,
    correlation,
    cosine,
    dice,
    euclidean,
    hamming,
    jaccard,
    jensenshannon,
    mahalanobis,
    minkowski,
    rogerstanimoto,
    russellrao,
    seuclidean,
    sokalsneath,
    sqeuclidean,
    yule,
)

__all__ = ["braycurtis", "canberra", "cdist", "chebyshev", "cityblock", "correlation", "cosine", "dice",
           "directed_hausdorff", "euclidean", "hamming", "is_valid_dm", "is_valid_y", "jaccard", "jensenshannon",
           "mahalanobis", "minkowski", "num_obs_dm", "num_obs_y", "pdist", "rogerstanimoto", "russellrao",
           "seuclidean", "sokalsneath", "sqeuclidean", "squareform", "yule"]

# The names of each metric that `cdist` and `pdist` take; the first one is that of the function.
_NAMES = [
    ("braycurtis",), ("canberra",), ("chebyshev", "chebychev", "cheby", "cheb", "ch"),
    ("cityblock", "cblock", "cb", "c"), ("correlation", "co"), ("cosine", "cos"), ("dice",),
    ("euclidean", "euclid", "eu", "e"), ("hamming", "matching", "hamm", "ha", "h"), ("jaccard", "jacc", "ja", "j"),
    ("jensenshannon", "js"), ("mahalanobis", "mahal", "mah"), ("minkowski", "mi", "m", "pnorm"),
    ("rogerstanimoto",), ("russellrao",), ("seuclidean", "se", "s"), ("sokalsneath",),
    ("sqeuclidean", "sqe", "sqeuclid"), ("yule",),
]
_ALIASES = {alias: names[0] for names in _NAMES for alias in names}
_BOOLEAN = ("dice", "rogerstanimoto", "russellrao", "sokalsneath", "yule")
# The keyword arguments of the metrics that do not take just `w`.
_TAKES = {"minkowski": ("w", "p"), "seuclidean": ("V",), "mahalanobis": ("VI",), "jensenshannon": ()}


def _check_size(w, n):
    if w.ndim != 1 or w.shape[0] != n:
        raise ValueError(f"Weights must have same size as input vector. {w.shape[0]} vs. {n}")
    return _validate_weights(w)


def _arguments(name, data, kwargs):
    """The keyword arguments of the metric ``name`` for the rows of ``data``, checked and with their defaults."""
    n = data[0].shape[1]
    if name == "minkowski":
        if kwargs.get("w") is not None:
            kwargs["w"] = _check_size(_nm.asarray(kwargs["w"]), n)
        else:
            kwargs.pop("w", None)
        if "p" not in kwargs:
            kwargs["p"] = 2.0
        elif kwargs["p"] <= 0:
            raise ValueError("p must be greater than 0")
    elif name == "hamming":
        w = kwargs.get("w")
        kwargs["w"] = _check_size(_nm.ones(n) if w is None else _nm.asarray(w), n)
    elif name == "seuclidean":
        V = kwargs.pop("V", None)
        if V is None:
            V = _spatial.variance(data[0] if len(data) == 1 else _nm.concatenate(data))
        V = _nm.asarray(V, order="C")
        if V.ndim != 1:
            raise ValueError("Variance vector V must be one-dimensional.")
        if V.shape[0] != n:
            raise ValueError("Variance vector V must be of the same dimension as the vectors on which the distances "
                             "are computed.")
        kwargs["V"] = V.astype(_nm.float64)
    elif name == "mahalanobis":
        VI = kwargs.pop("VI", None)
        if VI is None:
            m = sum(x.shape[0] for x in data)
            if m <= n:
                raise ValueError(f"The number of observations ({m}) is too small; the covariance matrix is singular. "
                                 f"For observations with {n} dimensions, at least {n + 1} observations are required.")
            VI = _spatial.inverse_covariance(data[0] if len(data) == 1 else _nm.concatenate(data))
        kwargs["VI"] = _nm.asarray(VI, dtype=_nm.float64)
    return kwargs


def _core_arguments(name, data, kwargs):
    """``(name, w, p, V or VI)`` for the Rust core."""
    kwargs = {k: v for k, v in kwargs.items() if v is not None or k not in ("w", "V", "VI")}
    takes = _TAKES.get(name, ("w",))
    for key in kwargs:
        if key not in takes:
            raise TypeError(f"{name}() got an unexpected keyword argument '{key}'")
    for x in data:
        if x.dtype.kind == "c":
            raise ValueError(f"Unsupported dtype {x.dtype}")
    if name != "hamming":  # the core knows its default weights
        kwargs = _arguments(name, data, kwargs)
    w = kwargs.get("w")
    if w is not None:
        w = _check_size(_nm.asarray(w), data[0].shape[1])
    return name, w, float(kwargs.get("p", 2.0)), kwargs.get("V", kwargs.get("VI"))


def _for_function(name, data, kwargs):
    """The arrays and keyword arguments with which SciPy calls a function of the name of a metric."""
    if name in _BOOLEAN or (name in ("hamming", "jaccard") and data[0].dtype == bool):
        data = [x.astype(bool) for x in data]
    else:
        data = [x.astype(_nm.float64) for x in data]
    return data, _arguments(name, data, kwargs)


def _metric(metric, data, kwargs):
    """``(function, data, kwargs)`` to call for every pair, or ``(None, data, arguments of the core)``."""
    if callable(metric):
        name = _ALIASES.get(getattr(metric, "__name__", None))
        if name:
            data, kwargs = _for_function(name, data, kwargs)
        return metric, data, kwargs
    if not isinstance(metric, str):
        raise TypeError("2nd argument metric must be a string identifier or a function.")
    name = metric.lower()
    if name in _ALIASES:
        return None, data, _core_arguments(_ALIASES[name], data, kwargs)
    if name.startswith("test_"):
        name = name[5:]
        if _ALIASES.get(name) != name:
            raise ValueError(f'Unknown "Test" Distance Metric: {name}')
        data, kwargs = _for_function(name, data, kwargs)
        return globals()[name], data, kwargs
    raise ValueError(f"Unknown Distance Metric: {name}")


def _output(result, out):
    if out is None:
        return result
    if out.shape != result.shape:
        raise ValueError("Output array has incorrect shape.")
    if not out.flags.c_contiguous:
        raise ValueError("Output array must be C-contiguous.")
    if str(out.dtype) != "float64":
        raise ValueError("Output array must be double type.")
    out[...] = result
    return out


def pdist(X, metric="euclidean", *, out=None, **kwargs):
    """The distances between all pairs of rows of ``X``, condensed: ``(0, 1)``, ``(0, 2)``, ..., ``(1, 2)``, ...

    ``metric`` is a name or a function of two vectors. ``w`` weighs the columns; ``p`` is the order of ``minkowski``,
    ``V`` the variances of ``seuclidean`` and ``VI`` the inverse covariance matrix of ``mahalanobis``.
    """
    X = _nm.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"A 2-dimensional array must be passed. (Shape was {X.shape}).")
    function, data, kwargs = _metric(metric, [X], kwargs)
    if function is None:
        return _output(_spatial.pdist(data[0], *kwargs), out)
    X = data[0]
    m = X.shape[0]
    result = _nm.empty(m * (m - 1) // 2)
    k = 0
    for i in range(m - 1):
        for j in range(i + 1, m):
            result[k] = function(X[i], X[j], **kwargs)
            k += 1
    return _output(result, out)


def cdist(XA, XB, metric="euclidean", *, out=None, **kwargs):
    """The distance between every row of ``XA`` and every row of ``XB``. ``metric`` and its arguments are as for
    ``pdist``; default ``V`` and ``VI`` come from the rows of both.
    """
    XA, XB = _nm.asarray(XA), _nm.asarray(XB)
    if XA.ndim != 2:
        raise ValueError("XA must be a 2-dimensional array.")
    if XB.ndim != 2:
        raise ValueError("XB must be a 2-dimensional array.")
    if XA.shape[1] != XB.shape[1]:
        raise ValueError("XA and XB must have the same number of columns (i.e. feature dimension.)")
    function, (XA, XB), kwargs = _metric(metric, [XA, XB], kwargs)
    if function is None:
        return _output(_spatial.cdist(XA, XB, *kwargs), out)
    result = _nm.empty((XA.shape[0], XB.shape[0]))
    for i in range(XA.shape[0]):
        for j in range(XB.shape[0]):
            result[i, j] = function(XA[i], XB[j], **kwargs)
    return _output(result, out)


def squareform(X, force="no", checks=True):
    """A condensed distance matrix as a square one, or back, by the number of axes of ``X``."""
    X = _nm.asarray(X)
    force = force.lower()
    if force == "tomatrix" and X.ndim != 1:
        raise ValueError("Forcing 'tomatrix' but input X is not a distance vector.")
    if force == "tovector" and X.ndim != 2:
        raise ValueError("Forcing 'tovector' but input X is not a distance matrix.")
    if checks and X.ndim == 2 and X.shape[0] == X.shape[1]:
        is_valid_dm(X, throw=True, name="X")
    return _spatial.squareform(X)


def is_valid_dm(D, tol=0.0, throw=False, name="D", warning=False):
    """Whether ``D`` is a square distance matrix: symmetric and zero on the diagonal, within ``tol``."""
    D = _nm.asarray(D, order="C")
    try:
        label = f"Distance matrix '{name}'" if name else "Distance matrix"
        if D.ndim != 2:
            raise ValueError(f"{label} must have shape=2 (i.e. be two-dimensional).")
        if D.shape[0] != D.shape[1]:
            raise ValueError(f"{label} must be square.")
        diagonal = _nm.arange(D.shape[0])
        if tol == 0.0:
            if not (D == D.T).all():
                raise ValueError(f"{label} must be symmetric.")
            if not (D[diagonal, diagonal] == 0).all():
                raise ValueError(f"{label} diagonal must be zero.")
        else:
            if not (D - D.T <= tol).all():
                raise ValueError(f"{label} must be symmetric within tolerance {tol:5.5f}.")
            if not (D[diagonal, diagonal] <= tol).all():
                raise ValueError(f"{label} diagonal must be close to zero within tolerance {tol:5.5f}.")
    except Exception as e:
        if throw:
            raise
        if warning:
            _warnings.warn(str(e), stacklevel=2)
        return False
    return True


def is_valid_y(y, warning=False, throw=False, name=None):
    """Whether ``y`` can be a condensed distance matrix: a vector of ``n (n - 1) / 2`` elements."""
    y = _nm.asarray(y)
    label = f"'{name}' " if name else ""
    try:
        if y.ndim != 1:
            raise ValueError(f"Condensed distance matrix {label}must have shape=1 (i.e. be one-dimensional).")
        n = y.shape[0]
        d = int(_nm.ceil(_nm.sqrt(n * 2)))
        if (d * (d - 1) / 2) != n:
            raise ValueError(f"Length n of condensed distance matrix {label}must be a binomial coefficient, i.e. "
                             "there must be a k such that (k \\choose 2)=n)!")
    except Exception as e:
        if throw:
            raise
        if warning:
            _warnings.warn(str(e), stacklevel=2)
        return False
    return True


def num_obs_dm(d):
    """The number of points of a square distance matrix."""
    d = _nm.asarray(d, order="C")
    is_valid_dm(d, tol=_nm.inf, throw=True, name="d")
    return d.shape[0]


def num_obs_y(Y):
    """The number of points of a condensed distance matrix."""
    Y = _nm.asarray(Y)
    is_valid_y(Y, throw=True, name="Y")
    k = Y.shape[0]
    if k == 0:
        raise ValueError("The number of observations cannot be determined on an empty distance matrix.")
    return int(_nm.ceil(_nm.sqrt(k * 2)))


_UNSET = object()


def directed_hausdorff(u, v, seed=_UNSET, *, rng=_UNSET):
    """``(d, i, j)``: the largest distance ``d`` from a point of ``u`` to its nearest point of ``v``, which are
    ``u[i]`` and ``v[j]``.

    The points are searched in a random order, which makes it fast and decides between equal distances. ``rng`` is a
    seed or a generator for ``default_rng``; the older ``seed`` is one for ``RandomState``, 0 by default.
    """
    u = _nm.asarray(u, dtype=_nm.float64, order="C")
    v = _nm.asarray(v, dtype=_nm.float64, order="C")
    if u.shape[1] != v.shape[1]:
        raise ValueError("u and v need to have the same number of columns")
    if rng is not _UNSET:
        if seed is not _UNSET:
            raise TypeError("directed_hausdorff() got multiple values for argument now known as `rng`.")
        generator = rng if hasattr(rng, "permutation") else _nm.random.default_rng(rng)
    else:
        seed = 0 if seed is _UNSET else seed
        generator = seed if hasattr(seed, "permutation") else _nm.random.RandomState(seed)
    rows_u = _nm.asarray(generator.permutation(u.shape[0]))
    rows_v = _nm.asarray(generator.permutation(v.shape[0]))
    d, i, j = _spatial.directed_hausdorff(u[rows_u], v[rows_v])
    return d, int(rows_u[i]), int(rows_v[j])
