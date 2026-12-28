"""``scipy.special`` on the Rust core.

Most functions work on every element of their arguments, which are broadcast together. They compute in double
precision, and give ``float32`` if the arguments are ``float32`` together, else ``float64``: integers count as
``float64``, and Python numbers do not count next to an array. Most of those of SciPy that take complex numbers do so
here too.
"""

import inspect as _inspect
import math as _math

import numers as _nm

from .._sciers import _special
from . import _errors

__all__ = ["bdtr", "bdtrc", "bdtri", "beta", "betainc", "betaincc", "betainccinv", "betaincinv", "betaln", "binom",
           "boxcox", "chdtr", "chdtrc", "chdtri", "comb", "dawsn", "digamma", "ellipe", "ellipk", "ellipkm1", "entr",
           "erf", "erfc", "erfcinv", "erfcx", "erfi", "erfinv", "eval_chebyc", "eval_chebys", "eval_chebyt",
           "eval_chebyu", "eval_gegenbauer", "eval_genlaguerre", "eval_hermite", "eval_hermitenorm", "eval_jacobi",
           "eval_laguerre", "eval_legendre", "eval_sh_chebyt", "eval_sh_chebyu", "eval_sh_jacobi",
           "eval_sh_legendre", "exp1", "expi", "expit", "expn", "exprel", "factorial", "fdtr", "fdtrc", "fdtri",
           "gamma", "gammainc", "gammaincc", "gammainccinv", "gammaincinv", "gammaln", "gammasgn", "gdtr", "gdtrc",
           "huber", "i0", "i0e", "i1", "i1e", "inv_boxcox", "iv", "ive", "j0", "j1", "jv", "k0", "k0e", "k1", "k1e",
           "kl_div", "kv", "kve", "lambertw", "log_expit", "log_ndtr", "log_softmax", "loggamma", "logit",
           "logsumexp", "nbdtr", "nbdtrc", "nbdtri", "ndtr", "ndtri", "ndtri_exp", "pdtr", "pdtrc", "pdtri", "perm",
           "poch", "polygamma", "psi", "rel_entr", "rgamma", "roots_chebyc", "roots_chebys", "roots_chebyt",
           "roots_chebyu", "roots_gegenbauer", "roots_genlaguerre", "roots_hermite", "roots_hermitenorm",
           "roots_jacobi", "roots_laguerre", "roots_legendre", "roots_sh_chebyt", "roots_sh_chebyu",
           "roots_sh_jacobi", "roots_sh_legendre", "sici", "softmax", "stdtr", "stdtrit", "xlog1py", "xlogy", "y0",
           "y1", "yv", "zeta", "zetac"]


def _asarray(a):
    out = _nm.asarray(a)
    # numers 2.0 makes a list of empty arrays float64, whatever their dtypes are.
    if out.size == 0 and isinstance(a, (list, tuple)):
        out = out.astype(_nm.result_type(out, *[x.dtype for x in a if hasattr(x, "dtype")]))
    return out


def _arrays(name, args, has_complex=False, takes_complex=False):
    """The arguments as arrays of the dtype of the result. ``has_complex`` says that SciPy's function takes complex
    numbers, ``takes_complex`` that ours does too.
    """
    args = [a if isinstance(a, (bool, int, float, complex)) else _asarray(a) for a in args]
    dtype = _nm.result_type(*args)
    if dtype.kind == "c":
        if takes_complex:
            dtype = _nm.complex64 if dtype == _nm.complex64 else _nm.complex128
            return [_nm.asarray(a, dtype=dtype) for a in args]
        if has_complex:
            raise NotImplementedError(f"{name} is not implemented for complex numbers")
        raise TypeError(f"{name} is not defined for complex numbers")
    if dtype.kind not in "biuf":
        raise TypeError(f"{name} is not defined for dtype {dtype}")
    dtype = _nm.float32 if dtype in (_nm.float16, _nm.float32) else _nm.float64
    return [_nm.asarray(a, dtype=dtype) for a in args]


def _hidden(args, result):
    """``result``, which hides what a masked array among ``args`` hides, as with the ufuncs of NumPy."""
    masks = [a.mask for a in args if isinstance(a, _nm.ma.MaskedArray)]
    if not masks:
        return result
    mask = _nm.False_
    for m in masks:
        mask = mask | m
    return _nm.ma.masked_array(result, _nm.broadcast_to(mask, result.shape).copy())


def _into(result, out):
    if out is None:
        return result[()]
    if isinstance(out, tuple):
        out = out[0]
    out[...] = result
    return out


_quick = {}


def _call(name, *args, has_complex=False, takes_complex=False, out=None):
    """The function of the core of that name. With several results, ``out`` is a tuple of arrays."""
    if out is None and not _errors.state.active:
        quick = _quick.get((name, takes_complex))
        if quick is None:
            quick = _quick[name, takes_complex] = _special.Quick(name, takes_complex, 0).call
        result = quick(args)
        if result is not None:
            return result
    return _slow_call(name, args, has_complex, takes_complex, out)


def _slow_call(name, args, has_complex, takes_complex, out):
    arrays = _arrays(name, args, has_complex, takes_complex)
    result = _special.call(name, arrays)
    if _errors.state.active:
        _errors.check(name, arrays, result[0] if isinstance(result, tuple) else result)
    if isinstance(result, tuple):
        out = (None,) * len(result) if out is None else out
        return tuple(_into(_hidden(args, r), o) for r, o in zip(result, out, strict=True))
    return _into(_hidden(args, result), out)


def _elementwise(name, args, doc, has_complex=False, takes_complex=False, results=1, order=False):
    """A function of every element, with positional arguments and ``out``. With several ``results``, ``out`` is a tuple
    of arrays. ``order`` says how many of the first are real.
    """
    args = args.split()
    # Plain arrays and numbers go straight to the core, which gives None for all else.
    quick, state = _special.Quick(name, takes_complex, int(order)).call, _errors.state

    def f(*values, out=None):
        if out is None and not state.active:
            result = quick(values)
            if result is not None:
                return result
        if results == 1 and len(values) == len(args) + 1 and out is None:
            *values, out = values
        if len(values) != len(args):
            raise TypeError(f"{name}() takes {len(args)} positional arguments but {len(values)} were given")
        if order and any(_nm.asarray(v).dtype.kind == "c" for v in values[:int(order)]):
            raise TypeError(f"{name}() takes a real order")
        return _slow_call(name, values, has_complex, takes_complex, out)

    kind = _inspect.Parameter
    f.__signature__ = _inspect.Signature([*(kind(a, kind.POSITIONAL_ONLY) for a in args),
                                          kind("out", kind.KEYWORD_ONLY, default=None)])
    f.__name__ = f.__qualname__ = name
    f.__doc__ = doc
    return f


gamma = _elementwise("gamma", "z", "The gamma function, ``(z - 1)!`` for integers.", True, takes_complex=True)
gammaln = _elementwise("gammaln", "x", "The logarithm of the magnitude of the gamma function.")
gammasgn = _elementwise("gammasgn", "x", "The sign of the gamma function.")
loggamma = _elementwise("loggamma", "z", "The principal logarithm of the gamma function, NaN for ``z < 0``.", True, takes_complex=True)
rgamma = _elementwise("rgamma", "z", "The reciprocal of the gamma function.", True, takes_complex=True)
digamma = _elementwise("digamma", "z", "The digamma function, the derivative of ``gammaln``.", True, takes_complex=True)
psi = _elementwise("psi", "z", "The digamma function, the derivative of ``gammaln``.", True, takes_complex=True)
zetac = _elementwise("zetac", "x", "The zeta function of Riemann minus 1.")
beta = _elementwise("beta", "a b", "The beta function, ``gamma(a) * gamma(b) / gamma(a + b)``.")
betaln = _elementwise("betaln", "a b", "The logarithm of the magnitude of the beta function.")
binom = _elementwise("binom", "x y", "The binomial coefficient, for real numbers too.")
poch = _elementwise("poch", "z m", "The rising factorial, ``gamma(z + m) / gamma(z)``.")

gammainc = _elementwise("gammainc", "a x", "The regularized lower incomplete gamma function.")
gammaincc = _elementwise("gammaincc", "a x", "The regularized upper incomplete gamma function.")
gammaincinv = _elementwise("gammaincinv", "a y", "The ``x`` with ``gammainc(a, x) = y``.")
gammainccinv = _elementwise("gammainccinv", "a y", "The ``x`` with ``gammaincc(a, x) = y``.")
betainc = _elementwise("betainc", "a b x", "The regularized incomplete beta function.")
betaincc = _elementwise("betaincc", "a b x", "``1 - betainc(a, b, x)``, exact where that is small.")
betaincinv = _elementwise("betaincinv", "a b y", "The ``x`` with ``betainc(a, b, x) = y``.")
betainccinv = _elementwise("betainccinv", "a b y", "The ``x`` with ``betaincc(a, b, x) = y``.")

erf = _elementwise("erf", "z", "The error function.", True, takes_complex=True)
erfc = _elementwise("erfc", "x", "``1 - erf(x)``, exact where that is small.", True, takes_complex=True)
erfcx = _elementwise("erfcx", "x", "``exp(x**2) * erfc(x)``.", True, takes_complex=True)
erfi = _elementwise("erfi", "z", "The imaginary error function, ``-i * erf(i * z)``.", True, takes_complex=True)
erfinv = _elementwise("erfinv", "y", "The inverse of ``erf``.")
erfcinv = _elementwise("erfcinv", "y", "The inverse of ``erfc``.")
dawsn = _elementwise("dawsn", "x", "The integral of Dawson, ``sqrt(pi) / 2 * exp(-x**2) * erfi(x)``.", True, takes_complex=True)
ndtr = _elementwise("ndtr", "x", "The distribution function of the normal distribution.", True, takes_complex=True)
log_ndtr = _elementwise("log_ndtr", "x", "The logarithm of ``ndtr``.", True, takes_complex=True)
ndtri = _elementwise("ndtri", "y", "The inverse of ``ndtr``.")
ndtri_exp = _elementwise("ndtri_exp", "y", "The inverse of ``log_ndtr``.")

expit = _elementwise("expit", "x", "The logistic function, ``1 / (1 + exp(-x))``.")
logit = _elementwise("logit", "x", "The inverse of ``expit``, ``log(x / (1 - x))``.")
log_expit = _elementwise("log_expit", "x", "The logarithm of ``expit``.")
xlogy = _elementwise("xlogy", "x y", "``x * log(y)``, and 0 where ``x`` is 0.", True, takes_complex=True)
xlog1py = _elementwise("xlog1py", "x y", "``x * log1p(y)``, and 0 where ``x`` is 0.", True, takes_complex=True)
entr = _elementwise("entr", "x", "The entropy ``-x * log(x)``.")
rel_entr = _elementwise("rel_entr", "x y", "The relative entropy ``x * log(x / y)``.")
kl_div = _elementwise("kl_div", "x y", "The divergence of Kullback and Leibler, ``x * log(x / y) - x + y``.")
exprel = _elementwise("exprel", "x", "``(exp(x) - 1) / x``, and 1 at 0.")
huber = _elementwise("huber", "delta r", "The loss of Huber: ``r**2 / 2`` up to ``delta``, linear beyond.")
boxcox = _elementwise("boxcox", "x lmbda", "The transformation of Box and Cox, ``(x**lmbda - 1) / lmbda``.")
inv_boxcox = _elementwise("inv_boxcox", "y lmbda", "The inverse of ``boxcox``.")

stdtr = _elementwise("stdtr", "df t", "The distribution function of Student's t distribution.")
stdtrit = _elementwise("stdtrit", "df p", "The ``t`` with ``stdtr(df, t) = p``.")
chdtr = _elementwise("chdtr", "v x", "The distribution function of the chi-square distribution.")
chdtrc = _elementwise("chdtrc", "v x", "``1 - chdtr(v, x)``, exact where that is small.")
chdtri = _elementwise("chdtri", "v p", "The ``x`` with ``chdtrc(v, x) = p``.")
gdtr = _elementwise("gdtr", "a b x", "The distribution function of the gamma distribution of rate ``a``, shape ``b``.")
gdtrc = _elementwise("gdtrc", "a b x", "``1 - gdtr(a, b, x)``, exact where that is small.")
fdtr = _elementwise("fdtr", "dfn dfd x", "The distribution function of the F distribution.")
fdtrc = _elementwise("fdtrc", "dfn dfd x", "``1 - fdtr(dfn, dfd, x)``, exact where that is small.")
fdtri = _elementwise("fdtri", "dfn dfd p", "The ``x`` with ``fdtr(dfn, dfd, x) = p``.")
bdtr = _elementwise("bdtr", "k n p", "The distribution function of the binomial distribution.")
bdtrc = _elementwise("bdtrc", "k n p", "``1 - bdtr(k, n, p)``, exact where that is small.")
bdtri = _elementwise("bdtri", "k n y", "The ``p`` with ``bdtr(k, n, p) = y``.")
pdtr = _elementwise("pdtr", "k m", "The distribution function of the Poisson distribution of mean ``m``.")
pdtrc = _elementwise("pdtrc", "k m", "``1 - pdtr(k, m)``, exact where that is small.")
pdtri = _elementwise("pdtri", "k y", "The ``m`` with ``pdtr(k, m) = y``.")
nbdtr = _elementwise("nbdtr", "k n p", "The distribution function of the negative binomial distribution.")
nbdtrc = _elementwise("nbdtrc", "k n p", "``1 - nbdtr(k, n, p)``, exact where that is small.")
nbdtri = _elementwise("nbdtri", "k n y", "The ``p`` with ``nbdtr(k, n, p) = y``.")

j0 = _elementwise("j0", "x", "The Bessel function of the first kind of order 0.")
j1 = _elementwise("j1", "x", "The Bessel function of the first kind of order 1.")
y0 = _elementwise("y0", "x", "The Bessel function of the second kind of order 0.")
y1 = _elementwise("y1", "x", "The Bessel function of the second kind of order 1.")
i0 = _elementwise("i0", "x", "The modified Bessel function of the first kind of order 0.")
i0e = _elementwise("i0e", "x", "``exp(-abs(x)) * i0(x)``.")
i1 = _elementwise("i1", "x", "The modified Bessel function of the first kind of order 1.")
i1e = _elementwise("i1e", "x", "``exp(-abs(x)) * i1(x)``.")
k0 = _elementwise("k0", "x", "The modified Bessel function of the second kind of order 0.")
k0e = _elementwise("k0e", "x", "``exp(x) * k0(x)``.")
k1 = _elementwise("k1", "x", "The modified Bessel function of the second kind of order 1.")
k1e = _elementwise("k1e", "x", "``exp(x) * k1(x)``.")
jv = _elementwise("jv", "v z", "The Bessel function of the first kind of real order.", True, takes_complex=True, order=True)
yv = _elementwise("yv", "v z", "The Bessel function of the second kind of real order.", True, takes_complex=True, order=True)
iv = _elementwise("iv", "v z", "The modified Bessel function of the first kind of real order.", True, takes_complex=True, order=True)
ive = _elementwise("ive", "v z", "``exp(-abs(z)) * iv(v, z)``.", True, takes_complex=True, order=True)
kv = _elementwise("kv", "v z", "The modified Bessel function of the second kind of real order.", True, takes_complex=True, order=True)
kve = _elementwise("kve", "v z", "``exp(z) * kv(v, z)``.", True, takes_complex=True, order=True)

ellipk = _elementwise("ellipk", "m", "The complete elliptic integral of the first kind, of ``m = k**2``.")
ellipkm1 = _elementwise("ellipkm1", "p", "``ellipk(1 - p)``, exact for small ``p``.")
ellipe = _elementwise("ellipe", "m", "The complete elliptic integral of the second kind, of ``m = k**2``.")
expn = _elementwise("expn", "n x", "The generalized exponential integral of integer order ``n``.")
exp1 = _elementwise("exp1", "z", "The exponential integral of the first kind.", True, takes_complex=True)
expi = _elementwise("expi", "x", "The exponential integral.", True, takes_complex=True)

eval_legendre = _elementwise("eval_legendre", "n x", "The polynomial of Legendre.", True, takes_complex=True)
eval_chebyt = _elementwise("eval_chebyt", "n x", "The polynomial of Chebyshev of the first kind.", True, takes_complex=True)
eval_chebyu = _elementwise("eval_chebyu", "n x", "The polynomial of Chebyshev of the second kind.", True, takes_complex=True)
eval_chebyc = _elementwise("eval_chebyc", "n x", "``2 * eval_chebyt(n, x / 2)``.", True, takes_complex=True)
eval_chebys = _elementwise("eval_chebys", "n x", "``eval_chebyu(n, x / 2)``.", True, takes_complex=True)
eval_sh_legendre = _elementwise("eval_sh_legendre", "n x", "``eval_legendre(n, 2 * x - 1)``.", True, takes_complex=True)
eval_sh_chebyt = _elementwise("eval_sh_chebyt", "n x", "``eval_chebyt(n, 2 * x - 1)``.", True, takes_complex=True)
eval_sh_chebyu = _elementwise("eval_sh_chebyu", "n x", "``eval_chebyu(n, 2 * x - 1)``.", True, takes_complex=True)
eval_hermite = _elementwise("eval_hermite", "n x", "The polynomial of Hermite for ``exp(-x**2)``.")
eval_hermitenorm = _elementwise("eval_hermitenorm", "n x", "The polynomial of Hermite for ``exp(-x**2 / 2)``.")
eval_laguerre = _elementwise("eval_laguerre", "n x", "The polynomial of Laguerre.", True, takes_complex=True)
eval_genlaguerre = _elementwise("eval_genlaguerre", "n alpha x", "The generalized polynomial of Laguerre.", True, takes_complex=True)
eval_gegenbauer = _elementwise("eval_gegenbauer", "n alpha x", "The polynomial of Gegenbauer.", True, takes_complex=True)
eval_jacobi = _elementwise("eval_jacobi", "n alpha beta x", "The polynomial of Jacobi.", True, takes_complex=True)
eval_sh_jacobi = _elementwise("eval_sh_jacobi", "n p q x", "The polynomial of Jacobi on ``[0, 1]``, monic.", True, takes_complex=True)


def zeta(x, q=None, out=None):
    """The zeta function of Riemann, or for a ``q`` that of Hurwitz, the sum of ``(k + q)**-x`` over ``k >= 0``."""
    if q is None:
        return _call("riemann_zeta", x, has_complex=True, out=out)
    return _call("zeta", x, q, out=out)


def polygamma(n, x):
    """The derivative of order ``n`` of ``digamma``, for integers ``n >= 0``."""
    return _call("polygamma", n, x)


def sici(x, out=None):
    """The sine integral and the cosine integral of every element."""
    return _call("sici", x, takes_complex=True, out=out)


def lambertw(z, k=0, tol=1e-8):
    """The branch ``k`` of the function of Lambert, the ``w`` with ``w * exp(w) = z``, always complex.

    ``tol`` is accepted and changes nothing: the result has the precision of its dtype.
    """
    k = _nm.asarray(k, dtype=_nm.int64)
    result = _special.lambertw(z, k)[()]
    if _errors.state.active and ((_nm.asarray(z) == 0) & (k != 0)).any():
        _errors.emit("lambertw", "singular", "singularity")
    return result


def _axes(axis):
    if axis is None:
        return None
    return list(axis) if isinstance(axis, tuple) else [axis]


def logsumexp(a, axis=None, b=None, keepdims=False, return_sign=False):
    """``log(sum(b * exp(a)))`` over an axis, a tuple of them or all, without overflow on the way.

    With ``return_sign``, the logarithm of the magnitude of the sum and its sign; without, a negative sum gives NaN,
    and a complex one has its phase, in ``(-pi, pi]``, as the imaginary part.
    """
    arrays = _arrays("logsumexp", [a] if b is None else [a, b], True, True)
    y, sign = _special.logsumexp(arrays[0], _axes(axis), None if b is None else arrays[1])
    if keepdims:
        shape = _nm.broadcast_shapes(*(x.shape for x in arrays))
        gone = range(len(shape)) if axis is None else [i % len(shape) for i in _axes(axis)]
        shape = tuple(1 if i in gone else n for i, n in enumerate(shape))
        y, sign = y.reshape(shape), sign.reshape(shape)
    complex_sum = sign.dtype.kind == "c"
    if return_sign:
        if complex_sum:
            # SciPy gives no phase to an infinite sum.
            y = y.real
            sign = _nm.where(y == _nm.inf, _nm.asarray(complex(_nm.nan, _nm.nan), dtype=sign.dtype), sign)
        return y[()], sign[()]
    if complex_sum:
        return (y + 1j * _nm.angle(sign).astype(y.real.dtype))[()]
    return _nm.where(sign < 0, _nm.asarray(_nm.nan, dtype=y.dtype), y)[()]


def softmax(x, axis=None):
    """``exp(x) / sum(exp(x))`` over an axis, a tuple of them or all."""
    return _special.softmax(*_arrays("softmax", [x], True), _axes(axis), False)[()]


def log_softmax(x, axis=None):
    """The logarithm of ``softmax``."""
    return _special.softmax(*_arrays("log_softmax", [x], True), _axes(axis), True)[()]


def _whole(N, k):
    N, k = (_nm.squeeze(_nm.asarray(v)) for v in (N, k))
    if N.ndim or k.ndim:
        raise ValueError("`N` and `k` must be scalar integers with `exact=True`.")
    N, k = N.item(), k.item()
    if int(N) != N or int(k) != k:
        raise ValueError("Non-integer `N` and `k` with `exact=True` is not supported.")
    return int(N), int(k)


def comb(N, k, *, exact=False, repetition=False):
    """The number of ways to choose ``k`` of ``N`` things, with ``repetition`` or without.

    ``exact`` gives an int of any size for scalars.
    """
    if exact:
        N, k = _whole(N, k)
        if repetition:
            if k == 0 and N >= 0:
                return 1
            N += k - 1
        return _math.comb(N, k) if 0 <= k <= N else 0
    N, k = _arrays("comb", [N, k])
    if repetition:
        return _nm.where((k == 0) & (N >= 0), _nm.ones_like(N), _call("binom", N + k - 1, k))[()]
    return _nm.where((k <= N) & (N >= 0) & (k >= 0), _call("binom", N, k), _nm.zeros_like(N))[()]


def perm(N, k, exact=False):
    """The number of ordered choices of ``k`` of ``N`` things. ``exact`` gives an int of any size for scalars."""
    if exact:
        N, k = _whole(N, k)
        return _math.perm(N, k) if 0 <= k <= N else 0
    N, k = _arrays("perm", [N, k])
    return _nm.where((k <= N) & (N >= 0) & (k >= 0), _call("poch", N - k + 1, k), _nm.zeros_like(N))[()]


def factorial(n, exact=False, extend="zero"):
    """``n!`` of every element, 0 for negative ones; for fractions ``gamma(n + 1)``.

    ``exact`` gives an int of any size for a scalar, and an ``int64`` array for an array of integers up to 20.
    """
    if extend not in ("zero", "complex"):
        raise ValueError(f"argument `extend` must be either 'zero' or 'complex', received: {extend}")
    if extend == "complex":
        if exact:
            raise ValueError("Incompatible options: `exact=True` and `extend='complex'`")
        raise NotImplementedError("extend='complex' is not implemented")
    if n is None:
        return _nm.float64(_nm.nan)
    scalar = _nm.isscalar(n)
    try:
        n = _nm.asarray(n)
    except TypeError:  # objects, such as None
        raise ValueError("Unsupported data type for `n` in factorial: object") from None
    if n.dtype.kind == "c":
        raise ValueError("In order to use non-integer arguments, you must opt into this by passing "
                         "`extend='complex'`.")
    if n.dtype.kind not in "iuf":
        raise ValueError(f"Unsupported data type for `n` in factorial: {n.dtype}")
    if exact and n.dtype.kind == "f":
        if scalar and _nm.isnan(n):
            return _nm.float64(_nm.nan)
        raise ValueError(f"`exact=True` only supports integers, cannot use data type {n.dtype}")
    if n.size == 0:
        return n
    if not exact:
        result = _call("factorial", n)
        return result if scalar else _nm.asarray(result)
    if scalar:
        return _math.factorial(n.item()) if n >= 0 else 0
    if n.size and n.max() > 20:
        raise NotImplementedError("exact factorials of arrays are only implemented up to 20!, as int64")
    values = [_math.factorial(v) if v >= 0 else 0 for v in n.ravel().tolist()]
    return _nm.asarray(values, dtype=_nm.int64).reshape(n.shape)


def _roots(family, n, mu, a=0.0, b=0.0, half=False, scale=1.0):
    """The points and weights of a family, moved to ``[0, 1]`` if ``half``, else stretched."""
    m = int(n)
    if m < 1 or m != n:
        raise ValueError("n must be a positive integer.")
    _nm.empty(m)  # raises MemoryError, where the core would end the process
    x, w, total = _special.gauss_points(family, m, a, b)
    if half:
        # The weight function in the new variable has the factors 2**a and 2**b less.
        factor = 0.5 ** (a + b + 1)
        x, w, total = (x + 1) / 2, w * factor, total * factor
    elif scale != 1:
        x, w, total = x * scale, w * scale, total * scale
    return (x, w, total) if mu else (x, w)


def roots_legendre(n, mu=False):
    """The points and weights of Gauss's quadrature on ``[-1, 1]``, exact for polynomials of degree ``2 * n - 1``.

    With ``mu``, also the sum of the weights.
    """
    return _roots("legendre", n, mu)


def roots_sh_legendre(n, mu=False):
    """As ``roots_legendre``, on ``[0, 1]``."""
    return _roots("legendre", n, mu, half=True)


def roots_chebyt(n, mu=False):
    """As ``roots_legendre``, for the weight ``1 / sqrt(1 - x**2)``."""
    return _roots("chebyt", n, mu)


def roots_chebyu(n, mu=False):
    """As ``roots_legendre``, for the weight ``sqrt(1 - x**2)``."""
    return _roots("chebyu", n, mu)


def roots_chebyc(n, mu=False):
    """As ``roots_legendre``, on ``[-2, 2]`` for the weight ``1 / sqrt(1 - (x / 2)**2)``."""
    return _roots("chebyt", n, mu, scale=2)


def roots_chebys(n, mu=False):
    """As ``roots_legendre``, on ``[-2, 2]`` for the weight ``sqrt(1 - (x / 2)**2)``."""
    return _roots("chebyu", n, mu, scale=2)


def roots_sh_chebyt(n, mu=False):
    """As ``roots_legendre``, on ``[0, 1]`` for the weight ``1 / sqrt(x - x**2)``."""
    return _roots("chebyt", n, mu, -0.5, -0.5, half=True)


def roots_sh_chebyu(n, mu=False):
    """As ``roots_legendre``, on ``[0, 1]`` for the weight ``sqrt(x - x**2)``."""
    return _roots("chebyu", n, mu, 0.5, 0.5, half=True)


def roots_jacobi(n, alpha, beta, mu=False):
    """As ``roots_legendre``, for the weight ``(1 - x)**alpha * (1 + x)**beta``."""
    return _roots("jacobi", n, mu, float(alpha), float(beta))


def roots_sh_jacobi(n, p1, q1, mu=False):
    """As ``roots_legendre``, on ``[0, 1]`` for the weight ``(1 - x)**(p1 - q1) * x**(q1 - 1)``."""
    if p1 - q1 <= -1 or q1 <= 0:
        raise ValueError("(p - q) must be greater than -1, and q must be greater than 0.")
    return _roots("jacobi", n, mu, float(p1 - q1), float(q1 - 1), half=True)


def roots_gegenbauer(n, alpha, mu=False):
    """As ``roots_legendre``, for the weight ``(1 - x**2)**(alpha - 1/2)``."""
    if alpha < -0.5:
        raise ValueError("alpha must be greater than -0.5.")
    if alpha == 0:
        return roots_chebyt(n, mu)
    return _roots("jacobi", n, mu, alpha - 0.5, alpha - 0.5)


def roots_genlaguerre(n, alpha, mu=False):
    """As ``roots_legendre``, from 0 on for the weight ``x**alpha * exp(-x)``."""
    return _roots("laguerre", n, mu, float(alpha))


def roots_laguerre(n, mu=False):
    """As ``roots_legendre``, from 0 on for the weight ``exp(-x)``."""
    return _roots("laguerre", n, mu)


def roots_hermite(n, mu=False):
    """As ``roots_legendre``, on all numbers for the weight ``exp(-x**2)``."""
    return _roots("hermite", n, mu)


def roots_hermitenorm(n, mu=False):
    """As ``roots_legendre``, on all numbers for the weight ``exp(-x**2 / 2)``."""
    return _roots("hermitenorm", n, mu)
