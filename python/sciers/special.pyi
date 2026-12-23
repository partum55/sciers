from typing import Any, Literal, Protocol, SupportsIndex, overload

from numers import Array

type _ArrayLike = Any
type _Axis = SupportsIndex | tuple[SupportsIndex, ...] | None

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

# Scalars give scalars, anything with an array gives an array.
class _One(Protocol):
    def __call__(self, x: _ArrayLike, /, *, out: Array | None = None) -> Any: ...

class _Two(Protocol):
    def __call__(self, a: _ArrayLike, x: _ArrayLike, /, *, out: Array | None = None) -> Any: ...

class _Three(Protocol):
    def __call__(self, a: _ArrayLike, b: _ArrayLike, x: _ArrayLike, /, *, out: Array | None = None) -> Any: ...

class _Four(Protocol):
    def __call__(self, n: _ArrayLike, a: _ArrayLike, b: _ArrayLike, x: _ArrayLike, /, *,
                 out: Array | None = None) -> Any: ...

gamma: _One
gammaln: _One
gammasgn: _One
loggamma: _One
rgamma: _One
digamma: _One
psi: _One
zetac: _One
beta: _Two
betaln: _Two
binom: _Two
poch: _Two

gammainc: _Two
gammaincc: _Two
gammaincinv: _Two
gammainccinv: _Two
betainc: _Three
betaincc: _Three
betaincinv: _Three
betainccinv: _Three

erf: _One
erfc: _One
erfcx: _One
erfi: _One
erfinv: _One
erfcinv: _One
dawsn: _One
ndtr: _One
log_ndtr: _One
ndtri: _One
ndtri_exp: _One

expit: _One
logit: _One
log_expit: _One
xlogy: _Two
xlog1py: _Two
entr: _One
rel_entr: _Two
kl_div: _Two
exprel: _One
huber: _Two
boxcox: _Two
inv_boxcox: _Two

stdtr: _Two
stdtrit: _Two
chdtr: _Two
chdtrc: _Two
chdtri: _Two
gdtr: _Three
gdtrc: _Three
fdtr: _Three
fdtrc: _Three
fdtri: _Three
bdtr: _Three
bdtrc: _Three
bdtri: _Three
pdtr: _Two
pdtrc: _Two
pdtri: _Two
nbdtr: _Three
nbdtrc: _Three
nbdtri: _Three

j0: _One
j1: _One
y0: _One
y1: _One
i0: _One
i0e: _One
i1: _One
i1e: _One
k0: _One
k0e: _One
k1: _One
k1e: _One
jv: _Two
yv: _Two
iv: _Two
ive: _Two
kv: _Two
kve: _Two

ellipk: _One
ellipkm1: _One
ellipe: _One
expn: _Two
exp1: _One
expi: _One

eval_legendre: _Two
eval_chebyt: _Two
eval_chebyu: _Two
eval_chebyc: _Two
eval_chebys: _Two
eval_sh_legendre: _Two
eval_sh_chebyt: _Two
eval_sh_chebyu: _Two
eval_hermite: _Two
eval_hermitenorm: _Two
eval_laguerre: _Two
eval_genlaguerre: _Three
eval_gegenbauer: _Three
eval_jacobi: _Four
eval_sh_jacobi: _Four

def zeta(x: _ArrayLike, q: _ArrayLike | None = None, out: Array | None = None) -> Any: ...
def polygamma(n: _ArrayLike, x: _ArrayLike) -> Any: ...
def sici(x: _ArrayLike, out: tuple[Array, Array] | None = None) -> tuple[Any, Any]: ...
def lambertw(z: _ArrayLike, k: _ArrayLike = 0, tol: float = 1e-8) -> Any: ...
@overload
def logsumexp(a: _ArrayLike, axis: _Axis = None, b: _ArrayLike | None = None, keepdims: bool = False,
              return_sign: Literal[False] = False) -> Any: ...
@overload
def logsumexp(a: _ArrayLike, axis: _Axis = None, b: _ArrayLike | None = None, keepdims: bool = False, *,
              return_sign: Literal[True]) -> tuple[Any, Any]: ...
def softmax(x: _ArrayLike, axis: _Axis = None) -> Any: ...
def log_softmax(x: _ArrayLike, axis: _Axis = None) -> Any: ...
def comb(N: _ArrayLike, k: _ArrayLike, *, exact: bool = False, repetition: bool = False) -> Any: ...
def perm(N: _ArrayLike, k: _ArrayLike, exact: bool = False) -> Any: ...
def factorial(n: _ArrayLike, exact: bool = False, extend: Literal["zero"] = "zero") -> Any: ...

type _Rule = tuple[Array, Array] | tuple[Array, Array, float]

def roots_legendre(n: int, mu: bool = False) -> _Rule: ...
def roots_sh_legendre(n: int, mu: bool = False) -> _Rule: ...
def roots_chebyt(n: int, mu: bool = False) -> _Rule: ...
def roots_chebyu(n: int, mu: bool = False) -> _Rule: ...
def roots_chebyc(n: int, mu: bool = False) -> _Rule: ...
def roots_chebys(n: int, mu: bool = False) -> _Rule: ...
def roots_sh_chebyt(n: int, mu: bool = False) -> _Rule: ...
def roots_sh_chebyu(n: int, mu: bool = False) -> _Rule: ...
def roots_jacobi(n: int, alpha: float, beta: float, mu: bool = False) -> _Rule: ...
def roots_sh_jacobi(n: int, p1: float, q1: float, mu: bool = False) -> _Rule: ...
def roots_gegenbauer(n: int, alpha: float, mu: bool = False) -> _Rule: ...
def roots_genlaguerre(n: int, alpha: float, mu: bool = False) -> _Rule: ...
def roots_laguerre(n: int, mu: bool = False) -> _Rule: ...
def roots_hermite(n: int, mu: bool = False) -> _Rule: ...
def roots_hermitenorm(n: int, mu: bool = False) -> _Rule: ...
