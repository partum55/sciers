"""Factorials of several kinds, and the numbers of Stirling, Bernoulli and Euler."""

import math as _math

import numers as _nm

from .._sciers import _special
from ._base import _call, gammaln

__all__ = ["bernoulli", "euler", "factorial2", "factorialk", "multigammaln", "stirling2"]


def _numbers(n, euler):
    if not _nm.isscalar(n) or n < 0:
        raise ValueError("n must be a non-negative integer.")
    return _special.numbers(int(n), euler)


def bernoulli(n):
    """The Bernoulli numbers ``B(0)`` to ``B(n)``."""
    return _numbers(n, False)


def euler(n):
    """The Euler numbers ``E(0)`` to ``E(n)``."""
    return _numbers(n, True)


def stirling2(N, K, *, exact=False):
    """The number of ways to part ``N`` things into ``K`` groups that are not empty.

    ``exact`` gives integers: an int of any size for scalars, ``int64`` arrays otherwise. Without it, the values beyond
    ``N = 50`` are those of the approximation of Temme.
    """
    scalar = _nm.isscalar(N) and _nm.isscalar(K)
    N, K = _nm.asarray(N), _nm.asarray(K)
    for name, value in (("N", N), ("K", K)):
        if value.dtype.kind not in "iu":
            raise TypeError(f"Argument `{name}` must contain only integers")
    if not exact:
        return _call("stirling2", N.astype(_nm.float64), K.astype(_nm.float64))
    N, K = _nm.broadcast_arrays(N, K)
    pairs = list(zip(N.ravel().tolist(), K.ravel().tolist(), strict=True))
    wanted = {pair for pair in pairs if 0 < pair[1] <= pair[0]}
    values, row, n = {(0, 0): 1}, [1], 0
    for pair in sorted(wanted):
        while n < pair[0]:
            n += 1
            row = [0, *(j * row[j] + row[j - 1] for j in range(1, n)), 1]
        values[pair] = row[pair[1]]
    found = [values.get(pair, 0) for pair in pairs]
    if scalar:
        return found[0]
    if any(v > 2**63 - 1 for v in found):
        raise NotImplementedError("exact Stirling numbers of arrays are only implemented up to those of int64")
    return _nm.asarray(found, dtype=_nm.int64).reshape(N.shape)


def _product(n, k):
    """``n * (n - k) * (n - 2 * k) * ...`` over the positive factors."""
    return _math.prod(range(n, 1, -k))


def _multifactorial(name, n, k, exact, extend):
    """``factorial2`` and ``factorialk``."""
    if extend not in ("zero", "complex"):
        raise ValueError(f"argument `extend` must be either 'zero' or 'complex', received: {extend}")
    if exact and extend == "complex":
        raise ValueError("Incompatible options: `exact=True` and `extend='complex'`")
    needs_complex = ("In order to use non-integer arguments, you must opt into this by passing `extend='complex'`. "
                     "Note that this changes the result for all negative arguments (which by default return 0).")
    if name == "factorial2":
        needs_complex += (" Additionally, it will rescale the values of the double factorial at even integers by a "
                          "factor of sqrt(2/pi).")
    else:
        needs_complex += " Additionally, it will perturb the values of the multifactorial at most positive integers `n`."
        kind = _nm.asarray(k).dtype.kind
        if kind not in "iufc":
            raise ValueError(f"Unsupported data type for `k` in factorialk: {type(k)}\n")
        if kind in "fc" and extend != "complex":
            raise ValueError(needs_complex)
        if extend == "zero" and k < 1:
            raise ValueError(f"For `extend='zero'`, k must be a positive integer, received: {k}")
        if k == 0:
            raise ValueError("Parameter k cannot be zero!")
    scalar = _nm.isscalar(n) or n is None
    try:
        value = _nm.asarray(_nm.nan if n is None else n)
        kind = value.dtype.kind
    except TypeError:
        kind = "O"
    if kind not in "iufc":
        raise ValueError(f"Unsupported data type for `n` in {name}: {type(n)}\n")
    if kind in "fc" and extend != "complex" and n is not None:
        raise ValueError(needs_complex)
    if extend == "complex":
        raise NotImplementedError("extend='complex' is not implemented")
    if scalar:
        if kind in "fc":
            return _nm.float64(_nm.nan)
        n = int(value)
        if n < 0:
            return 0 if exact else _nm.float64(0)
        if exact or n < 2:
            return _product(n, k) if exact else _nm.float64(1)
    if value.size == 0:
        return value
    if exact:
        values = [_product(v, k) if v >= 0 else 0 for v in value.ravel().tolist()]
        if any(v > 2**63 - 1 for v in values):
            raise NotImplementedError(f"exact {name} of arrays is only implemented up to the values of int64")
        return _nm.asarray(values, dtype=_nm.int64).reshape(value.shape)
    # n = q k + r: the product is k**q * gamma(n / k + 1) / gamma(r / k + 1), times r if r > 0.
    n = value.astype(_nm.float64)
    r = _nm.maximum(n, 0) % k
    power = _nm.asarray(float(k)) ** ((n - r) / k)
    ratio = _call("gamma", n / k + 1) / _call("gamma", r / k + 1)
    result = _nm.where(n >= 0, power * ratio * _nm.maximum(r, 1), 0.0)
    # An array for an array, of no dimensions too, and a scalar for a scalar.
    return result[()] if scalar else _nm.asarray(result)


def factorial2(n, exact=False, extend="zero"):
    """The double factorial ``n!!`` of every element, 0 for negative ones.

    ``exact`` gives an int of any size for a scalar, and an ``int64`` array for an array.
    """
    return _multifactorial("factorial2", n, 2, exact, extend)


def factorialk(n, k, exact=False, extend="zero"):
    """The multifactorial ``n * (n - k) * (n - 2 * k) * ...`` of every element, 0 for negative ones.

    ``exact`` gives an int of any size for a scalar, and an ``int64`` array for an array.
    """
    return _multifactorial("factorialk", n, k, exact, extend)


def multigammaln(a, d):
    """The logarithm of the multivariate gamma function of dimension ``d``."""
    a = _nm.asarray(a)
    d = _nm.asarray(d)[()]
    if not _nm.isscalar(d) or _nm.floor(d) != d:
        raise ValueError("d should be a positive integer (dimension)")
    if _nm.any(a <= 0.5 * (d - 1)):
        raise ValueError(f"condition a ({a}) > 0.5 * (d-1) ({0.5 * (d - 1)}) not met")
    res = (d * (d - 1) * 0.25) * _nm.log(_nm.pi)
    return res + sum(gammaln(a - (j - 1.0) / 2) for j in range(1, int(d) + 1))
