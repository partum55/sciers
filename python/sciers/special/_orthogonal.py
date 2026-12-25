"""The orthogonal polynomials as objects, after ``scipy/special/_orthogonal.py``."""

import numers as _nm

from . import _base
from ._base import binom, gamma as _gam
from ._bessel import _room

__all__ = ["assoc_laguerre", "c_roots", "cg_roots", "chebyc", "chebys", "chebyt", "chebyu", "gegenbauer",
           "genlaguerre", "h_roots", "he_roots", "hermite", "hermitenorm", "j_roots", "jacobi", "js_roots",
           "l_roots", "la_roots", "laguerre", "legendre", "p_roots", "ps_roots", "s_roots", "sh_chebyt",
           "sh_chebyu", "sh_jacobi", "sh_legendre", "t_roots", "ts_roots", "u_roots", "us_roots"]

p_roots = _base.roots_legendre
t_roots = _base.roots_chebyt
u_roots = _base.roots_chebyu
c_roots = _base.roots_chebyc
s_roots = _base.roots_chebys
j_roots = _base.roots_jacobi
l_roots = _base.roots_laguerre
la_roots = _base.roots_genlaguerre
h_roots = _base.roots_hermite
he_roots = _base.roots_hermitenorm
cg_roots = _base.roots_gegenbauer
ps_roots = _base.roots_sh_legendre
ts_roots = _base.roots_sh_chebyt
us_roots = _base.roots_sh_chebyu
js_roots = _base.roots_sh_jacobi


def assoc_laguerre(x, n, k=0.0):
    """The generalized Laguerre polynomial of degree ``n`` at ``x``, ``eval_genlaguerre(n, k, x)``."""
    return _base.eval_genlaguerre(n, k, x)


class orthopoly1d(_nm.poly1d):
    """A ``poly1d`` with the points and weights of Gauss's quadrature on its family."""

    def __init__(self, roots, weights=None, hn=1.0, kn=1.0, wfunc=None, limits=None, monic=False, eval_func=None):
        equiv_weights = [weights[k] / wfunc(roots[k]) for k in range(len(roots))]
        mu = _nm.sqrt(hn)
        if monic:
            evf = eval_func
            if evf:
                knn = kn

                def eval_func(x):
                    return evf(x) / knn

            mu = mu / abs(kn)
            kn = 1.0
        # The coefficients from the roots, then scaled.
        super().__init__(_nm.poly1d(roots, r=True).coeffs * float(kn))
        self.weights = _nm.asarray(list(zip(roots, weights, equiv_weights)))
        self.weight_func = wfunc
        self.limits = limits
        self.normcoef = mu
        self._eval_func = eval_func  # discarded by arithmetic

    def __call__(self, v):
        if self._eval_func and not isinstance(v, _nm.poly1d):
            return self._eval_func(v)
        return super().__call__(v)

    def _scale(self, p):
        if p == 1.0:
            return
        self.coeffs *= float(p)
        evf = self._eval_func
        if evf:
            self._eval_func = lambda x: evf(x) * p
        self.normcoef *= p


def _degree(n):
    if n < 0:
        raise ValueError("n must be nonnegative.")


def _points(roots, n, *args):
    """The points and weights for the degree ``n``: none for 0."""
    if n == 0:
        return [], []
    _room(int(n))
    return roots(n, *args)


def jacobi(n, alpha, beta, monic=False):
    """The polynomial of Jacobi, orthogonal on ``[-1, 1]`` for ``(1 - x)**alpha * (1 + x)**beta``."""
    _degree(n)

    def wfunc(x):
        return (1 - x) ** alpha * (1 + x) ** beta

    if n == 0:
        return orthopoly1d([], [], 1.0, 1.0, wfunc, (-1, 1), monic, _nm.ones_like)
    x, w = _points(_base.roots_jacobi, n, alpha, beta)
    ab1 = alpha + beta + 1.0
    hn = 2 ** ab1 / (2 * n + ab1) * _gam(n + alpha + 1)
    hn *= _gam(n + beta + 1.0) / _gam(n + 1) / _gam(n + ab1)
    kn = _gam(2 * n + ab1) / 2.0 ** n / _gam(n + 1) / _gam(n + ab1)
    return orthopoly1d(x, w, hn, kn, wfunc, (-1, 1), monic, lambda x: _base.eval_jacobi(n, alpha, beta, x))


def sh_jacobi(n, p, q, monic=False):
    """The polynomial of Jacobi on ``[0, 1]`` for ``(1 - x)**(p - q) * x**(q - 1)``."""
    _degree(n)

    def wfunc(x):
        return (1.0 - x) ** (p - q) * x ** (q - 1.0)

    if n == 0:
        return orthopoly1d([], [], 1.0, 1.0, wfunc, (-1, 1), monic, _nm.ones_like)
    x, w = _points(_base.roots_sh_jacobi, n, p, q)
    hn = _gam(n + 1) * _gam(n + q) * _gam(n + p) * _gam(n + p - q + 1)
    hn /= (2 * n + p) * _gam(2 * n + p) ** 2
    return orthopoly1d(x, w, hn, 1.0, wfunc, (0, 1), monic, lambda x: _base.eval_sh_jacobi(n, p, q, x))


def genlaguerre(n, alpha, monic=False):
    """The generalized polynomial of Laguerre, orthogonal from 0 on for ``x**alpha * exp(-x)``."""
    if alpha <= -1:
        raise ValueError("alpha must be > -1")
    _degree(n)
    x, w = _points(_base.roots_genlaguerre, n, alpha)

    def wfunc(x):
        return _nm.exp(-x) * x ** alpha

    hn = _gam(n + alpha + 1) / _gam(n + 1)
    kn = (-1) ** n / _gam(n + 1)
    return orthopoly1d(x, w, hn, kn, wfunc, (0, _nm.inf), monic, lambda x: _base.eval_genlaguerre(n, alpha, x))


def laguerre(n, monic=False):
    """The polynomial of Laguerre, orthogonal from 0 on for ``exp(-x)``."""
    _degree(n)
    x, w = _points(_base.roots_laguerre, n)
    kn = (-1) ** n / _gam(n + 1)
    return orthopoly1d(x, w, 1.0, kn, lambda x: _nm.exp(-x), (0, _nm.inf), monic,
                       lambda x: _base.eval_laguerre(n, x))


def hermite(n, monic=False):
    """The polynomial of Hermite, orthogonal for ``exp(-x**2)``."""
    _degree(n)
    x, w = _points(_base.roots_hermite, n)
    hn = 2 ** n * _gam(n + 1) * _nm.sqrt(_nm.pi)
    return orthopoly1d(x, w, hn, 2 ** n, lambda x: _nm.exp(-x * x), (-_nm.inf, _nm.inf), monic,
                       lambda x: _base.eval_hermite(n, x))


def hermitenorm(n, monic=False):
    """The polynomial of Hermite, orthogonal for ``exp(-x**2 / 2)``."""
    _degree(n)
    x, w = _points(_base.roots_hermitenorm, n)
    hn = _nm.sqrt(2 * _nm.pi) * _gam(n + 1)
    return orthopoly1d(x, w, hn, 1.0, lambda x: _nm.exp(-x * x / 2.0), (-_nm.inf, _nm.inf), monic,
                       lambda x: _base.eval_hermitenorm(n, x))


def gegenbauer(n, alpha, monic=False):
    """The polynomial of Gegenbauer, orthogonal on ``[-1, 1]`` for ``(1 - x**2)**(alpha - 1/2)``."""
    if not _nm.isfinite(alpha) or alpha <= -0.5:
        raise ValueError("`alpha` must be a finite number greater than -1/2")
    base = jacobi(n, alpha - 0.5, alpha - 0.5, monic=monic)
    if monic or n == 0:
        return base
    base._scale(_gam(2 * alpha + n) * _gam(alpha + 0.5) / _gam(2 * alpha) / _gam(alpha + 0.5 + n))
    base._eval_func = lambda x: _base.eval_gegenbauer(float(n), alpha, x)
    return base


def chebyt(n, monic=False):
    """The polynomial of Chebyshev of the first kind."""
    _degree(n)

    def wfunc(x):
        return 1.0 / _nm.sqrt(1 - x * x)

    def evaluate(x):
        return _base.eval_chebyt(n, x)

    if n == 0:
        return orthopoly1d([], [], _nm.pi, 1.0, wfunc, (-1, 1), monic, evaluate)
    x, w = _points(_base.roots_chebyt, n)
    return orthopoly1d(x, w, _nm.pi / 2, 2 ** (n - 1), wfunc, (-1, 1), monic, evaluate)


def chebyu(n, monic=False):
    """The polynomial of Chebyshev of the second kind."""
    base = jacobi(n, 0.5, 0.5, monic=monic)
    if monic:
        return base
    base._scale(_nm.sqrt(_nm.pi) / 2.0 * _gam(n + 2) / _gam(n + 1.5))
    return base


def chebyc(n, monic=False):
    """The polynomial of Chebyshev of the first kind on ``[-2, 2]``."""
    _degree(n)
    x, w = _points(_base.roots_chebyc, n)
    hn = 4 * _nm.pi * ((n == 0) + 1)
    p = orthopoly1d(x, w, hn, 1.0, lambda x: 1.0 / _nm.sqrt(1 - x * x / 4.0), (-2, 2), monic)
    if not monic:
        p._scale(2.0 / p(2))
        p._eval_func = lambda x: _base.eval_chebyc(n, x)
    return p


def chebys(n, monic=False):
    """The polynomial of Chebyshev of the second kind on ``[-2, 2]``."""
    _degree(n)
    x, w = _points(_base.roots_chebys, n)
    p = orthopoly1d(x, w, _nm.pi, 1.0, lambda x: _nm.sqrt(1 - x * x / 4.0), (-2, 2), monic)
    if not monic:
        p._scale((n + 1.0) / p(2))
        p._eval_func = lambda x: _base.eval_chebys(n, x)
    return p


def sh_chebyt(n, monic=False):
    """The polynomial of Chebyshev of the first kind on ``[0, 1]``."""
    base = sh_jacobi(n, 0.0, 0.5, monic=monic)
    if not monic:
        base._scale(4 ** n / 2.0 if n > 0 else 1.0)
    return base


def sh_chebyu(n, monic=False):
    """The polynomial of Chebyshev of the second kind on ``[0, 1]``."""
    base = sh_jacobi(n, 2.0, 1.5, monic=monic)
    if not monic:
        base._scale(4 ** n)
    return base


def legendre(n, monic=False):
    """The polynomial of Legendre."""
    _degree(n)
    x, w = _points(_base.roots_legendre, n)
    kn = _gam(2 * n + 1) / _gam(n + 1) ** 2 / 2.0 ** n
    return orthopoly1d(x, w, 2.0 / (2 * n + 1), kn, lambda x: 1.0, (-1, 1), monic,
                       lambda x: _base.eval_legendre(n, x))


def sh_legendre(n, monic=False):
    """The polynomial of Legendre on ``[0, 1]``."""
    _degree(n)

    def wfunc(x):
        return 0.0 * x + 1.0

    def evaluate(x):
        return _base.eval_sh_legendre(n, x)

    if n == 0:
        return orthopoly1d([], [], 1.0, 1.0, wfunc, (0, 1), monic, evaluate)
    x, w = _points(_base.roots_sh_legendre, n)
    kn = _gam(2 * n + 1) / _gam(n + 1) ** 2
    return orthopoly1d(x, w, 1.0 / (2 * n + 1.0), kn, wfunc, (0, 1), monic, evaluate)
