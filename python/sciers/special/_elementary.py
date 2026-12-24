"""Elementary functions that are exact where plain formulas are not, and elliptic integrals."""

import numers as _nm

from ._base import _elementwise

__all__ = ["agm", "boxcox1p", "cbrt", "cosdg", "cosm1", "cotdg", "diric", "ellipeinc", "ellipj", "ellipkinc", "elliprc",
           "elliprd", "elliprf", "elliprg", "elliprj", "exp10", "exp2", "expm1", "inv_boxcox1p", "log1p", "powm1",
           "pseudo_huber", "radian", "round", "sinc", "sindg", "softplus", "tandg"]

exp2 = _elementwise("exp2", "x", "``2**x``.", True, takes_complex=True)
exp10 = _elementwise("exp10", "x", "``10**x``.", True, takes_complex=True)
expm1 = _elementwise("expm1", "x", "``exp(x) - 1``, exact for small ``x``.", True, takes_complex=True)
log1p = _elementwise("log1p", "x", "``log(1 + x)``, exact for small ``x``.", True, takes_complex=True)
cbrt = _elementwise("cbrt", "x", "The cube root, negative for negative ``x``.")
cosm1 = _elementwise("cosm1", "x", "``cos(x) - 1``, exact for small ``x``.")
sindg = _elementwise("sindg", "x", "The sine of an angle in degrees.")
cosdg = _elementwise("cosdg", "x", "The cosine of an angle in degrees.")
tandg = _elementwise("tandg", "x", "The tangent of an angle in degrees.")
cotdg = _elementwise("cotdg", "x", "The cotangent of an angle in degrees.")
radian = _elementwise("radian", "d m s", "The angle of ``d`` degrees, ``m`` minutes and ``s`` seconds, in radians.")
round = _elementwise("round", "x", "The nearest integer, the even one of two that are as near.")
diric = _elementwise("diric", "x n", "Dirichlet's periodic sinc, ``sin(n * x / 2) / (n * sin(x / 2))``.")
boxcox1p = _elementwise("boxcox1p", "x lmbda", "``boxcox(1 + x, lmbda)``, exact for small ``x``.")
inv_boxcox1p = _elementwise("inv_boxcox1p", "y lmbda", "The inverse of ``boxcox1p``.")
pseudo_huber = _elementwise("pseudo_huber", "delta r", "``delta**2 * (sqrt(1 + (r / delta)**2) - 1)``.")
powm1 = _elementwise("powm1", "x y", "``x**y - 1``, exact where that is small.")
agm = _elementwise("agm", "a b", "The arithmetic-geometric mean.")

ellipj = _elementwise("ellipj", "u m", "The functions of Jacobi ``sn``, ``cn``, ``dn`` and the amplitude ``ph``.",
                      results=4)
ellipkinc = _elementwise("ellipkinc", "phi m", "The incomplete elliptic integral of the first kind.")
ellipeinc = _elementwise("ellipeinc", "phi m", "The incomplete elliptic integral of the second kind.")
elliprc = _elementwise("elliprc", "x y", "Carlson's degenerate symmetric elliptic integral.", True, takes_complex=True)
elliprd = _elementwise("elliprd", "x y z", "Carlson's symmetric elliptic integral of the second kind.", True,
                       takes_complex=True)
elliprf = _elementwise("elliprf", "x y z", "Carlson's symmetric elliptic integral of the first kind.", True,
                       takes_complex=True)
elliprg = _elementwise("elliprg", "x y z", "Carlson's completely symmetric elliptic integral of the second kind.",
                       True, takes_complex=True)
elliprj = _elementwise("elliprj", "x y z p", "Carlson's symmetric elliptic integral of the third kind.", True,
                       takes_complex=True)


def sinc(x):
    """``sin(pi * x) / (pi * x)``, and 1 at 0."""
    return _nm.sinc(x)


def softplus(x, **kwargs):
    """``log(1 + exp(x))``."""
    return _nm.logaddexp(0, x, **kwargs)
