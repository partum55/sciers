"""The distances between two vectors, as ``scipy.spatial.distance`` computes them: the dtypes of the arguments decide
that of the result, as far as the metric allows.
"""

import math as _math

import numers as _nm

from .. import special as _special


def _validate_vector(u, dtype=None):
    u = _nm.asarray(u, dtype=dtype, order="C")
    if u.ndim == 1:
        return u
    raise ValueError("Input vector should be 1-D.")


def _validate_weights(w):
    w = _validate_vector(w, dtype=_nm.float64)
    if _nm.any(w < 0):
        raise ValueError("Input weights should be all non-negative")
    return w


def minkowski(u, v, p=2, w=None):
    """``(sum(w * abs(u - v)**p))**(1/p)``, along the last axis."""
    u, v = _nm.asarray(u, order="C"), _nm.asarray(v, order="C")
    if p <= 0:
        raise ValueError("p must be greater than 0")
    u_v = u - v
    if w is not None:
        w = _validate_weights(w)
        if p == 1:
            root_w = w
        elif p == 2:
            root_w = _nm.sqrt(w)
        elif p == _math.inf:
            root_w = w != 0
        else:
            root_w = _nm.power(w, 1 / p)
        u_v = root_w * u_v
    if isinstance(p, (int, float)) and p not in (0, 1, 2, _math.inf) and u_v.ndim == 1 and u_v.dtype == _nm.float64:
        return (abs(u_v)**p).sum()**(1 / p)  # what `norm` computes, by the faster loop of the power
    return _nm.linalg.norm(u_v, ord=p, axis=-1)


def euclidean(u, v, w=None):
    """The Euclidean distance, along the last axis."""
    return minkowski(u, v, p=2, w=w)


def sqeuclidean(u, v, w=None):
    """The squared Euclidean distance, along the last axis. Floating dtypes are kept, others compute as ``float64``."""

    def vector(x):
        a = _nm.asarray(x, order="C")
        return a if hasattr(x, "dtype") and a.dtype.kind in "fc" else a.astype(_nm.float64)

    u_v = vector(u) - vector(v)
    weighted = u_v if w is None else _validate_weights(w) * u_v
    return _nm.vecdot(u_v, weighted)


def correlation(u, v, w=None, centered=True):
    """One minus the correlation coefficient of two vectors, or their cosine distance if not ``centered``."""
    u, v = _validate_vector(u), _validate_vector(v)
    if _nm.iscomplexobj(u) or _nm.iscomplexobj(v):
        raise TypeError("`u` and `v` must be real.")
    if w is not None:
        w = _validate_weights(w)
        w = w / w.sum()
    if centered:
        umu, vmu = (_nm.mean(u), _nm.mean(v)) if w is None else (_nm.dot(u, w), _nm.dot(v, w))
        u, v = u - umu, v - vmu
    uw, vw = (u, v) if w is None else (u * w, v * w)
    uv, uu, vv = _nm.dot(u, vw), _nm.dot(u, uw), _nm.dot(v, vw)
    return _nm.clip(1.0 - uv / _math.sqrt(uu * vv), 0.0, 2.0)[()]


def cosine(u, v, w=None):
    """One minus the cosine of the angle between two vectors."""
    return correlation(u, v, w=w, centered=False)


def hamming(u, v, w=None):
    """The share of the elements that differ."""
    u, v = _validate_vector(u), _validate_vector(v)
    if u.shape != v.shape:
        raise ValueError("The 1d arrays must have equal lengths.")
    u_ne_v = u != v
    if w is not None:
        w = _validate_weights(w)
        if w.shape != u.shape:
            raise ValueError("'w' should have the same length as 'u' and 'v'.")
        return _nm.dot(u_ne_v, w / w.sum())
    return _nm.mean(u_ne_v)


def jaccard(u, v, w=None):
    """The share of the elements that differ among those that are not zero in one of the vectors."""
    u, v = _validate_vector(u), _validate_vector(v)
    unequal = _nm.bitwise_xor(u != 0, v != 0)
    nonzero = _nm.bitwise_or(u != 0, v != 0)
    if w is not None:
        w = _validate_weights(w)
        unequal, nonzero = w * unequal, w * nonzero
    a, b = _nm.float64(unequal.sum()), _nm.float64(nonzero.sum())
    return (a / b) if b != 0 else _nm.float64(0)


def seuclidean(u, v, V):
    """The Euclidean distance with each axis divided by its variance ``V``."""
    u, v = _validate_vector(u), _validate_vector(v)
    V = _validate_vector(V, dtype=_nm.float64)
    if V.shape[0] != u.shape[0] or u.shape[0] != v.shape[0]:
        raise TypeError("V must be a 1-D array of the same dimension as u and v.")
    return euclidean(u, v, w=1 / V)


def cityblock(u, v, w=None):
    """The sum of the absolute differences."""
    u, v = _validate_vector(u), _validate_vector(v)
    diff = abs(u - v)
    if w is not None:
        diff = _validate_weights(w) * diff
    return diff.sum()


def mahalanobis(u, v, VI):
    """``sqrt((u - v) @ VI @ (u - v))``, where ``VI`` is the inverse of a covariance matrix."""
    u, v = _validate_vector(u), _validate_vector(v)
    VI = _nm.atleast_2d(VI)
    delta = u - v
    return _nm.sqrt(_nm.dot(_nm.dot(delta, VI), delta))


def _largest(x):
    """``max(x)`` as Python has it, which passes over NaNs after the first element."""
    top = x.max() if x.size else _nm.nan
    return max(x) if _nm.isnan(top) else top


def chebyshev(u, v, w=None):
    """The largest absolute difference, among the elements with a weight above zero."""
    u, v = _validate_vector(u), _validate_vector(v)
    if w is not None:
        w = _validate_weights(w)
        return _largest((w > 0) * abs(u - v))
    return _largest(abs(u - v))


def braycurtis(u, v, w=None):
    """``sum(abs(u - v)) / sum(abs(u + v))``."""
    u, v = _validate_vector(u), _validate_vector(v, dtype=_nm.float64)
    diff, total = abs(u - v), abs(u + v)
    if w is not None:
        w = _validate_weights(w)
        diff, total = w * diff, w * total
    return diff.sum() / total.sum()


def canberra(u, v, w=None):
    """``sum(abs(u - v) / (abs(u) + abs(v)))``, where 0/0 counts as 0."""
    u, v = _validate_vector(u), _validate_vector(v, dtype=_nm.float64)
    if w is not None:
        w = _validate_weights(w)
    with _nm.errstate(invalid="ignore"):
        d = abs(u - v) / (abs(u) + abs(v))
        if w is not None:
            d = w * d
        return _nm.nansum(d)


def jensenshannon(p, q, base=None, *, axis=0, keepdims=False):
    """The square root of the Jensen-Shannon divergence of two probability vectors, which are normalized."""
    p, q = _nm.asarray(p), _nm.asarray(q)
    p = p / _nm.sum(p, axis=axis, keepdims=True)
    q = q / _nm.sum(q, axis=axis, keepdims=True)
    m = (p + q) / 2.0
    left = _nm.sum(_special.rel_entr(p, m), axis=axis, keepdims=keepdims)
    right = _nm.sum(_special.rel_entr(q, m), axis=axis, keepdims=keepdims)
    js = left + right
    if base is not None:
        js /= _nm.log(base)
    return _nm.sqrt(js / 2.0)


def _nbool_correspond_all(u, v, w=None):
    """``(nff, nft, ntf, ntt)``: how often each pair of truth values occurs. Other numbers count fuzzily."""
    if u.dtype == v.dtype == bool and w is None:
        not_u, not_v = ~u, ~v
    else:
        dtype = _nm.result_type(int, u.dtype, v.dtype)
        u, v = u.astype(dtype), v.astype(dtype)
        not_u, not_v = 1.0 - u, 1.0 - v
        if w is not None:
            not_u, u = w * not_u, w * u
    return (not_u * not_v).sum(), (not_u * v).sum(), (u * not_v).sum(), (u * v).sum()


def yule(u, v, w=None):
    """``2 * ntf * nft / (ntt * nff + ntf * nft)``, 0 if ``ntf * nft`` is."""
    u, v = _validate_vector(u), _validate_vector(v)
    if w is not None:
        w = _validate_weights(w)
    nff, nft, ntf, ntt = _nbool_correspond_all(u, v, w)
    half_r = ntf * nft
    if half_r == 0:
        return 0.0
    return float(2.0 * half_r / (ntt * nff + half_r))


def dice(u, v, w=None):
    """``(ntf + nft) / (2 * ntt + ntf + nft)``."""
    u, v = _validate_vector(u), _validate_vector(v)
    if w is not None:
        w = _validate_weights(w)
    _, nft, ntf, ntt = _nbool_correspond_all(u, v, w)
    return float((ntf + nft) / _nm.array(2.0 * ntt + ntf + nft))


def rogerstanimoto(u, v, w=None):
    """``2 * (ntf + nft) / (ntt + nff + 2 * (ntf + nft))``."""
    u, v = _validate_vector(u), _validate_vector(v)
    if w is not None:
        w = _validate_weights(w)
    nff, nft, ntf, ntt = _nbool_correspond_all(u, v, w)
    return float(2.0 * (ntf + nft)) / float(ntt + nff + (2.0 * (ntf + nft)))


def russellrao(u, v, w=None):
    """``(n - ntt) / n``."""
    u, v = _validate_vector(u), _validate_vector(v)
    if u.dtype == v.dtype == bool and w is None:
        ntt, n = (u & v).sum(), float(len(u))
    elif w is None:
        ntt, n = (u * v).sum(), float(len(u))
    else:
        w = _validate_weights(w)
        ntt, n = (u * v * w).sum(), w.sum()
    return float(n - ntt) / n


def sokalsneath(u, v, w=None):
    """``2 * (ntf + nft) / (ntt + 2 * (ntf + nft))``, not defined for vectors that are all false."""
    u, v = _validate_vector(u), _validate_vector(v)
    if w is not None:
        w = _validate_weights(w)
    _, nft, ntf, ntt = _nbool_correspond_all(u, v, w)
    denom = _nm.array(ntt + 2.0 * (ntf + nft))
    if not denom.any():
        raise ValueError("Sokal-Sneath dissimilarity is not defined for vectors that are entirely false.")
    return float(2.0 * (ntf + nft)) / denom
