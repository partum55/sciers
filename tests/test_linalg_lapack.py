"""``sciers.linalg.lapack`` against ``scipy.linalg.lapack``: every function of every family on random input.

``CASES`` has the arguments for each family. What LAPACK fixes is compared as it is: storage, pivots, signs of ``R`` and
``info``. Vectors that are only fixed up to a sign or a phase are compared by magnitude, and the rest has tests of what
defines it.
"""

import contextlib
import copy
import inspect
import warnings

import numpy as np
import pytest
import sciers.linalg.lapack as ours
import scipy.linalg.lapack as theirs
from sciers.linalg import get_lapack_funcs
from scipy.linalg import _flapack

warnings.filterwarnings("ignore", category=RuntimeWarning)

DTYPES = {"s": np.float32, "d": np.float64, "c": np.complex64, "z": np.complex128}
REFUSED = ValueError, TypeError, OverflowError, _flapack.__flapack_error, ours.error
NAMES = {(name[1:], name[0]): name for name in ours._ROUTINES[False]}
SIZES = [1, 1, 2, 3, 4, 5, 7, 20, 40, 70]


class Draw:
    """Random arguments."""

    def __init__(self, code, seed, sizes=SIZES):
        self.rng = np.random.default_rng([ord(code), seed])
        self.code, self.dtype, self.sizes = code, DTYPES[code], sizes
        self.is_real = code in "sd"
        self.real = np.float32 if code in "sc" else np.float64
        self.adjoint = "T" if self.is_real else "C"
        self.n, self.m, self.k = (int(self.rng.choice(sizes)) for _ in range(3))
        self.lower = self.flag()

    def flag(self, top=1):
        return int(self.rng.integers(0, top + 1))

    def one(self, *options):
        return options[self.flag(len(options) - 1)]

    def array(self, *shape):
        a = self.rng.normal(size=shape)
        if not self.is_real:
            a = a + 1j * self.rng.normal(size=shape)
        return np.array(a, dtype=self.dtype, order=self.one("C", "F"))

    def reals(self, *shape):
        return self.rng.normal(size=shape).astype(self.real)

    def rhs(self, n=None):
        n = self.n if n is None else n
        return self.array(n) if self.flag(3) == 0 else self.array(n, self.one(1, 2, 5))

    def square(self, n=None):
        n = self.n if n is None else n
        return self.array(n, n) + 2 * np.eye(n, dtype=self.dtype)

    def hermitian(self, n=None):
        a = self.square(n)
        return a + a.conj().T

    def symmetric(self, n=None):
        a = self.square(n)
        return a + a.T

    def definite(self, n=None):
        a = self.array(*(2 * (self.n if n is None else n,)))
        return a @ a.conj().T + np.eye(len(a), dtype=self.dtype)

    def tall(self):
        m, n = max(self.m, self.n), min(self.m, self.n)
        return self.array(m, n)

    def their(self, family):
        return getattr(theirs, self.code + family)


def use(f, *args):
    return f(*args)


def norm1(a, letter="1"):
    return float(np.abs(a).sum(0 if letter in "1Oo" else 1).max())


def packed(a, lower):
    return np.concatenate([a[j:, j] if lower else a[:j + 1, j] for j in range(len(a))])


def band(d, kl, ku, extra=0, a=None):
    """A band matrix in LAPACK's storage under ``extra`` rows, and the matrix."""
    a = d.square() if a is None else a
    n = len(a)
    a = np.triu(np.tril(a, ku), -kl)
    ab = np.zeros((extra + kl + ku + 1, n), dtype=a.dtype, order="F")
    for j in range(n):
        for i in range(max(0, j - ku), min(n, j + kl + 1)):
            ab[extra + ku + i - j, j] = a[i, j]
    return ab, a


def _gb(d):
    kl, ku = min(d.flag(3), d.n - 1), min(d.flag(3), d.n - 1)
    return kl, ku, *band(d, kl, ku, kl)


def _gbtrs(d):
    kl, ku, ab, _ = _gb(d)
    lu, piv, _ = d.their("gbtrf")(ab, kl, ku)
    return (lu, kl, ku, d.rhs(), piv), {"trans": d.flag(2)}


def _gbcon(d):
    kl, ku, ab, a = _gb(d)
    lu, piv, _ = d.their("gbtrf")(ab, kl, ku)
    norm = d.one("1", "I")
    return (kl, ku, lu, piv, norm1(a, norm)), {"norm": norm}


def _gecon(d):
    a, norm = d.square(), d.one("1", "I", "O")
    return (d.their("getrf")(a)[0], norm1(a, norm)), {"norm": norm}


def _gesvx(d):
    a = d.square() * (10.0 ** d.rng.uniform(-3, 3, d.n)).astype(d.real)
    fact = d.one("E", "N", "F")
    named = {"fact": fact, "trans": d.one("N", "T", d.adjoint)}
    if fact == "F":
        lu, piv, _ = d.their("getrf")(a)
        named.update(af=lu, ipiv=piv + 1, equed="N")
    return (a, d.rhs()), named


def _gt(d):
    n = d.n
    return d.array(max(n - 1, 1)), d.array(n), d.array(max(n - 1, 1))


def _gttrf(d):
    d.n = max(d.n, 4)
    return _gt(d), {}


def _gttrs(d):
    d.n = max(d.n, 4)
    return (*d.their("gttrf")(*_gt(d))[:5], d.rhs()), {"trans": d.one("N", "T", d.adjoint)}


def _gtcon(d):
    d.n = max(d.n, 4)
    dl, e, du = _gt(d)
    norm = d.one("1", "I")
    a = np.diag(dl, -1) + np.diag(e) + np.diag(du, 1)
    return (*d.their("gttrf")(dl, e, du)[:5], norm1(a, norm)), {"norm": norm}


def _gtsvx(d):
    d.n = max(d.n, 4)
    t = _gt(d)
    named = {"trans": d.one("N", "T", d.adjoint)}
    if d.flag():
        named.update(zip(("fact", "dlf", "df", "duf", "du2", "ipiv"), ("F", *d.their("gttrf")(*t)[:5]), strict=True))
    return (*t, d.rhs()), named


def _pt(d):
    n = d.n
    return np.abs(d.reals(n)) + 4, d.array(max(n - 1, 1))


def _ptsvx(d):
    t = _pt(d)
    named = {}
    if d.flag():
        named.update(zip(("fact", "df", "ef"), ("F", *d.their("pttrf")(*t)[:2]), strict=True))
    return (*t, d.rhs()), named


def _pttrs(d):
    named = {} if d.is_real else {"lower": d.lower}
    return (*d.their("pttrf")(*_pt(d))[:2], d.rhs()), named


def _posvx(d):
    a = d.definite() * np.multiply.outer(*[(10.0 ** d.rng.uniform(-3, 3, d.n)).astype(d.real)] * 2)
    fact = d.one("E", "N", "F")
    named = {"fact": fact, "lower": d.lower}
    if fact == "F":
        named.update(af=d.their("potrf")(a, lower=d.lower)[0], equed="N")
    return (a, d.rhs()), named


def _pb(d):
    k = min(d.flag(4), d.n - 1)
    a = d.hermitian() + 10 * np.eye(d.n, dtype=d.dtype) * (k + 1)
    return band(d, k * d.lower, k * (1 - d.lower), a=a)[0]


def _bunch(d, family):
    a = d.hermitian() if family.startswith("he") else d.symmetric()
    f, piv, _ = d.their(family)(a, lower=d.lower)
    return a, f, piv


def _svx(d, family):
    a, f, piv = _bunch(d, family)
    named = {"lower": d.lower}
    if d.flag():
        named.update(factored=1, af=f, ipiv=piv)
    return (a, d.rhs()), named


def _rfp(d, a=None):
    """The order and a triangle in rectangular full packed storage, and its place."""
    where = {"transr": d.one("N", d.adjoint), "uplo": "UL"[d.lower]}
    return (d.n, d.their("trttf")(d.definite() if a is None else a, **where)[0]), where


def _factored_rfp(d):
    (n, a), where = _rfp(d)
    return (n, d.their("pftrf")(n, a, **where)[0]), where


def _rank_k(d):
    (n, c), where = _rfp(d)
    trans = d.one("N", d.adjoint)
    a = d.array(n, d.k) if trans == "N" else d.array(d.k, n)
    return (n, d.k, 0.7, a, -0.4, c), {**where, "trans": trans}


def _tfsm(d):
    side = d.one("L", "R")
    (_, a), where = _rfp(d, d.square())
    b = d.array(*((d.n, d.k) if side == "L" else (d.k, d.n)))
    return (1.5, a, b), {**where, "side": side, "trans": d.one("N", d.adjoint), "diag": "N"}


def _reflectors(d, family="geqrf"):
    a = d.tall() if family == "geqrf" else d.tall().T
    return d.their(family)(a)[:2]


def _multiply(d):
    qr, tau = _reflectors(d)
    side = d.one("L", "R")
    c = d.array(*((len(qr), d.k) if side == "L" else (d.k, len(qr))))
    return (side, d.one("N", d.adjoint), qr, tau, c, 64 * max(c.shape[1], c.shape[0], qr.shape[1])), {}


def _multiply_rz(d):
    rz, tau, _ = d.their("tzrzf")(np.triu(d.tall().T))
    side, order = d.one("L", "R"), rz.shape[1]
    return (rz, tau, d.array(*((order, d.k) if side == "L" else (d.k, order)))), {
        "side": side, "trans": d.one("N", d.adjoint)}


def _gemqrt(d):
    a = d.tall()
    v, t, _ = d.their("geqrt")(1 + d.flag(a.shape[1] - 1), a)
    side = d.one("L", "R")
    return (v, t, d.array(*((len(a), d.k) if side == "L" else (d.k, len(a))))), {
        "side": side, "trans": d.one("N", d.adjoint)}


def _tpqrt(d):
    n = d.n
    return (d.flag(min(d.m, n)), 1 + d.flag(n - 1), np.triu(d.square()), d.array(d.m, n)), {}


def _tpmqrt(d):
    args = _tpqrt(d)[0]
    _, v, t, _ = d.their("tpqrt")(*args)
    side = d.one("L", "R")
    a, b = ((d.n, d.k), (d.m, d.k)) if side == "L" else ((d.k, d.n), (d.k, d.m))
    return (args[0], v, t, d.array(*a), d.array(*b)), {"side": side, "trans": d.one("N", d.adjoint)}


def _least_squares(d):
    a = d.array(d.m, d.n)
    if d.flag() and min(a.shape) > 2:  # of lower rank
        r = min(a.shape) // 2
        a = d.array(d.m, r) @ d.array(r, d.n)
    b = d.rhs(max(d.m, d.n))
    return a, b


def _gelsd(d):
    a, b = _least_squares(d)
    nrhs = 1 if b.ndim == 1 else b.shape[1]
    sizes = d.their("gelsd_lwork")(*a.shape, nrhs, -1)[:-1]
    return (a, b, *(max(int(np.real(s)), 1) for s in sizes)), {"cond": 1e-4}


def _gelsy(d):
    a, b = _least_squares(d)
    first = 0.2 if d.n <= 40 else 0  # with columns that go first, SciPy's writes past the end of an array at order 500
    return (a, b, (d.rng.random(d.n) < first).astype(np.int32), 1e-4, 5000), {}


def _gglse(d):
    n = d.n
    p = d.flag(n)
    m = n - p + d.flag(6)
    if p == 0 or m == 0:
        p, m = n, max(m, 1)
    return (d.array(m, n), d.array(p, n), d.array(m), d.array(p)), {}


def _larf(d):
    side, step = d.one("L", "R"), d.one(1, 2, -1)
    c = d.array(d.m, d.n)
    n = c.shape[side == "R"]
    return (d.array(1 + (n - 1) * abs(step)), 0.5, c, np.zeros(c.shape[side == "L"])), {"side": side, "incv": step}


def _larfg(d):
    n, step = d.n + 1, d.one(1, 2)
    return (n, d.array(1)[0], d.array(1 + (n - 2) * step)), {"incx": step}


def _laswp(d):
    d.n = max(d.n, 4)
    piv = d.rng.integers(0, d.n, d.n)
    k1 = d.flag(1)
    return (d.array(d.n, d.k), piv), {"k1": k1, "k2": k1 + d.flag(2), "off": 0, "inc": 1}


def _range(d, names=("range", "vl", "vu", "il", "iu"), kinds="AVI"):
    kind, il = d.flag(2), 1 + d.flag(d.n - 1)
    return dict(zip(names, (kinds[kind], -1.5, 2.5, il, il + d.flag(d.n - il)), strict=True))


def _eigen(d, expert):
    named = {"compute_v": d.flag(), "lower": d.lower}
    return (d.hermitian(),), {**named, **(_range(d) if expert else {})}


def _general_eigen(d, expert):
    named = {"itype": 1 + d.flag(2), "jobz": d.one("N", "V"), "uplo": "UL"[d.lower]}
    return (d.hermitian(), d.definite()), {**named, **(_range(d) if expert else {})}


def _band_eigen(d, expert):
    named = {"compute_v": d.flag(), "lower": d.lower}
    if not expert:
        return (_pb(d),), named
    r = _range(d, kinds=(0, 1, 2))
    return (_pb(d), r["vl"], r["vu"], r["il"], r["iu"]), {**named, "range": r["range"]}


def _stebz(d):
    r = _range(d, kinds=(0, 1, 2))
    e = d.reals(max(d.n - 1, 1))
    e[d.rng.random(len(e)) < 0.2] = 0
    return (d.reals(d.n), e, *r.values(), 0.0, d.one("B", "E")), {}


def _stein(d):
    e = d.reals(max(d.n - 1, 1))
    e[d.rng.random(len(e)) < 0.2] = 0
    t = d.reals(d.n), e
    m, w, blocks, splits, _ = d.their("stebz")(*t, 0, 0, 1, 1, d.n, 0.0, "B")
    return (*t, w[:m], blocks[:m], splits), {}


def _lasd4(d):
    n = d.n + 1
    x = np.sort(np.abs(d.reals(n)))
    x[0] = 0
    return (d.flag(n - 1), x, d.reals(n)), {"rho": 0.5}


def _getc2(d):
    d.n = min(d.n, 8)
    return d.square()


def _svd(d):
    return (d.array(d.m, d.n),), {"compute_uv": d.flag(), "full_matrices": 0}


def _stemr(d):
    r = _range(d, kinds=(0, 1, 2))
    return (d.reals(d.n), d.reals(d.n), *r.values()), {}


CASES = {
    "gbcon": _gbcon,
    "gbsv": lambda d: ((*_gb(d)[:3], d.rhs()), {}),
    "gbtrf": lambda d: use(lambda kl, ku, ab, _: ((ab, kl, ku), {"m": max(d.n - d.flag(2), 1)}), *_gb(d)),
    "gbtrs": _gbtrs,
    "gecon": _gecon,
    "geequ": lambda d: ((d.array(d.m, d.n) * 10.0 ** d.flag(3),), {}),
    "geequb": lambda d: ((d.array(d.m, d.n) * 10.0 ** d.flag(3),), {}),
    "gels": lambda d: ((d.array(d.m, d.n), d.rhs(max(d.m, d.n))), {"trans": d.one("N", d.adjoint)}),
    "gelsd": _gelsd,
    "gelss": lambda d: (_least_squares(d), {"cond": 1e-4}),
    "gelsy": _gelsy,
    "gemqrt": _gemqrt,
    "geqp3": lambda d: ((d.array(d.m, d.n),), {}),
    "geqrf": lambda d: ((d.array(d.m, d.n),), {}),
    "geqrfp": lambda d: ((d.array(d.m, d.n),), {}),
    "geqrt": lambda d: ((1 + d.flag(min(d.m, d.n) - 1), d.array(d.m, d.n)), {}),
    "gerqf": lambda d: ((d.array(d.m, d.n),), {}),
    "gesc2": lambda d: use(lambda f: ((f[0], d.array(len(f[0])), *f[1:3]), {}), d.their("getc2")(_getc2(d))),
    "gesdd": _svd,
    "gesv": lambda d: ((d.square(), d.rhs()), {}),
    "gesvd": _svd,
    "gesvx": _gesvx,
    "getc2": lambda d: ((_getc2(d),), {}),
    "getrf": lambda d: ((d.array(d.m, d.n),), {}),
    "getri": lambda d: (d.their("getrf")(d.square())[:2], {}),
    "getrs": lambda d: ((*d.their("getrf")(d.square())[:2], d.rhs()), {"trans": d.flag(2)}),
    "gglse": _gglse,
    "gtcon": _gtcon,
    "gtsv": lambda d: ((*_gt(d), d.rhs()), {}),
    "gtsvx": _gtsvx,
    "gttrf": _gttrf,
    "gttrs": _gttrs,
    "langb": lambda d: use(lambda kl, ku, ab, _: ((d.one(*"M1OIFE"), kl, ku, ab[kl:]), {}), *_gb(d)),
    "lange": lambda d: ((d.one(*"M1OIFE"), d.array(d.m, d.n)), {}),
    "lantr": lambda d: ((d.one(*"M1OIFE"), use(lambda a: a if d.lower else a.T, d.tall())),
                        {"uplo": "UL"[d.lower], "diag": d.one("N", "U")}),
    "larf": _larf,
    "larfg": _larfg,
    "lartg": lambda d: ((d.array(1)[0] * d.flag(3), d.array(1)[0] * d.flag(3)), {}),
    "lasd4": _lasd4,
    "laswp": _laswp,
    "lauum": lambda d: ((d.their("potrf")(d.definite(), lower=d.lower)[0],), {"lower": d.lower}),
    "orgqr": lambda d: (_reflectors(d), {}),
    "orgrq": lambda d: (_reflectors(d, "gerqf"), {}),
    "ormqr": _multiply,
    "ormrz": _multiply_rz,
    "pbsv": lambda d: ((_pb(d), d.rhs()), {"lower": d.lower}),
    "pbtrf": lambda d: ((_pb(d),), {"lower": d.lower}),
    "pbtrs": lambda d: ((d.their("pbtrf")(_pb(d), lower=d.lower)[0], d.rhs()), {"lower": d.lower}),
    "pftrf": _rfp,
    "pftri": _factored_rfp,
    "pftrs": lambda d: use(lambda a, where: ((*a, d.rhs()), where), *_factored_rfp(d)),
    "pocon": lambda d: use(
        lambda a: ((d.their("potrf")(a, lower=d.lower)[0], norm1(a)), {"uplo": "UL"[d.lower]}), d.definite()),
    "posv": lambda d: ((d.definite(), d.rhs()), {"lower": d.lower}),
    "posvx": _posvx,
    "potrf": lambda d: ((d.definite(),), {"lower": d.lower, "clean": d.flag()}),
    "potri": lambda d: ((d.their("potrf")(d.definite(), lower=d.lower)[0],), {"lower": d.lower}),
    "potrs": lambda d: ((d.their("potrf")(d.definite(), lower=d.lower)[0], d.rhs()), {"lower": d.lower}),
    "ppcon": lambda d: use(
        lambda a: ((d.n, d.their("pptrf")(d.n, packed(a, d.lower), lower=d.lower)[0], norm1(a)), {"lower": d.lower}),
        d.definite()),
    "ppsv": lambda d: ((d.n, packed(d.definite(), d.lower), d.rhs()), {"lower": d.lower}),
    "pptrf": lambda d: ((d.n, packed(d.definite(), d.lower)), {"lower": d.lower}),
    "pptri": lambda d: ((d.n, d.their("pptrf")(d.n, packed(d.definite(), d.lower), lower=d.lower)[0]),
                        {"lower": d.lower}),
    "pptrs": lambda d: ((d.n, d.their("pptrf")(d.n, packed(d.definite(), d.lower), lower=d.lower)[0], d.rhs()),
                        {"lower": d.lower}),
    "pstf2": lambda d: ((d.definite(),), {"lower": d.lower}),
    "pstrf": lambda d: ((d.definite(),), {"lower": d.lower}),
    "pteqr": lambda d: ((*(np.asarray(x, dtype=d.real) for x in (np.abs(d.reals(d.n)) + 4, d.reals(max(d.n - 1, 1)))),
                         np.eye(d.n, dtype=d.dtype)), {"compute_z": d.flag(2)}),
    "ptsv": lambda d: ((*_pt(d), d.rhs()), {}),
    "ptsvx": _ptsvx,
    "pttrf": lambda d: (_pt(d), {}),
    "pttrs": _pttrs,
    "sfrk": _rank_k,
    "sbev": lambda d: _band_eigen(d, False),
    "sbevd": lambda d: _band_eigen(d, False),
    "sbevx": lambda d: _band_eigen(d, True),
    "stebz": _stebz,
    "stein": _stein,
    "stemr": _stemr,
    "sterf": lambda d: ((d.reals(d.n), d.reals(max(d.n - 1, 1))), {}),
    "stev": lambda d: ((d.reals(d.n), d.reals(max(d.n - 1, 1))), {"compute_v": d.flag()}),
    "stevd": lambda d: ((d.reals(d.n), d.reals(max(d.n - 1, 1))), {"compute_v": d.flag()}),
    "syconv": lambda d: (_bunch(d, "sytrf")[1:], {"lower": d.lower, "way": d.flag()}),
    "syequb": lambda d: ((d.symmetric(),), {"lower": d.lower}),
    "syev": lambda d: _eigen(d, False),
    "syevd": lambda d: _eigen(d, False),
    "syevr": lambda d: _eigen(d, True),
    "syevx": lambda d: _eigen(d, True),
    "sygst": lambda d: ((d.hermitian(), d.their("potrf")(d.definite(), lower=d.lower)[0]),
                        {"itype": 1 + d.flag(2), "lower": d.lower}),
    "sygv": lambda d: _general_eigen(d, False),
    "sygvd": lambda d: _general_eigen(d, False),
    "sygvx": lambda d: _general_eigen(d, True),
    "sytf2": lambda d: ((d.symmetric(),), {"lower": d.lower}),
    "sytrd": lambda d: ((d.hermitian(),), {"lower": d.lower}),
    "tbtrs": lambda d: use(
        lambda k: ((band(d, k * d.lower, k * (1 - d.lower))[0], d.rhs()),
                   {"uplo": "UL"[d.lower], "trans": d.one("N", "T", d.adjoint), "diag": d.one("N", "U")}),
        min(d.flag(3), d.n - 1)),
    "tfsm": _tfsm,
    "tfttp": _rfp,
    "tfttr": _rfp,
    "tpmqrt": _tpmqrt,
    "tpqrt": _tpqrt,
    "tpttf": lambda d: ((d.n, packed(d.square(), 0)), {"transr": d.one("N", d.adjoint), "uplo": "UL"[d.lower]}),
    "tpttr": lambda d: ((d.n, packed(d.square(), 0)), {"uplo": "UL"[d.lower]}),
    "trcon": lambda d: ((d.square() + 3 * np.eye(d.n, dtype=d.dtype),),
                        {"norm": d.one("1", "I"), "uplo": "UL"[d.lower], "diag": "N"}),
    "trtri": lambda d: ((np.tril(d.square()) if d.lower else np.triu(d.square()),),
                        {"lower": d.lower, "unitdiag": d.flag() if d.n < 20 else 0}),
    "trtrs": lambda d: ((d.array(d.n, d.n) / d.n + np.eye(d.n, dtype=d.dtype), d.rhs()),
                        {"lower": d.lower, "trans": d.flag(2), "unitdiag": d.flag()}),
    "trttf": lambda d: ((d.square(),), {"transr": d.one("N", d.adjoint), "uplo": "UL"[d.lower]}),
    "trttp": lambda d: ((d.square(),), {"uplo": "UL"[d.lower]}),
    "tzrzf": lambda d: ((d.tall().T,), {}),
}
for _pair in ("sy", "he"):
    CASES[f"{_pair}con"] = lambda d, p=_pair: use(
        lambda a, f, piv: ((f, piv, norm1(a)), {"lower": d.lower}), *_bunch(d, f"{p}trf"))
    CASES[f"{_pair}sv"] = lambda d, p=_pair: (
        ((d.symmetric() if p == "sy" else d.hermitian()), d.rhs()), {"lower": d.lower})
    CASES[f"{_pair}svx"] = lambda d, p=_pair: _svx(d, f"{p}trf")
    CASES[f"{_pair}trf"] = lambda d, p=_pair: (
        ((d.symmetric() if p == "sy" else d.hermitian()),), {"lower": d.lower})
    CASES[f"{_pair}tri"] = lambda d, p=_pair: (_bunch(d, f"{p}trf")[1:], {"lower": d.lower})
    CASES[f"{_pair}trs"] = lambda d, p=_pair: ((*_bunch(d, f"{p}trf")[1:], d.rhs()), {"lower": d.lower})
# The functions for Hermitian and unitary matrices take what those for symmetric and orthogonal ones do.
for _name in ("equb", "ev", "evd", "evr", "evx", "gst", "gv", "gvd", "gvx", "trd"):
    CASES[f"he{_name}"] = CASES[f"sy{_name}"]
for _name in ("gqr", "grq", "mqr", "mrz"):
    CASES[f"un{_name}"] = CASES[f"or{_name}"]
CASES |= {"hbevd": CASES["sbevd"], "hbevx": CASES["sbevx"], "hfrk": CASES["sfrk"]}


def _schur(d, n=None):
    t, _, *_, q, _, _ = d.their("gees")(lambda *_: False, d.array(*[d.n if n is None else n] * 2))
    return t, q


def _generalized_schur(d):
    a, b, _, *_, q, z, _, _ = d.their("gges")(lambda *_: False, d.square(), d.square())
    return a, b, q, z


CASES["gebal"] = lambda d: ((np.where(d.rng.random((d.n, d.n)) < 0.3, d.square(), 0)
                             * (10.0 ** d.rng.uniform(-4, 4, d.n)).astype(d.real),),
                            {"scale": d.flag(), "permute": d.flag()})


def _gehrd(d):
    lo = d.flag(d.n - 1)
    return (d.square(),), {"lo": lo, "hi": lo + d.flag(d.n - 1 - lo)}


def _orghr(d):
    (a,), named = _gehrd(d)
    d.n = max(d.n, 2)
    return (*d.their("gehrd")(d.square() if len(a) < 2 else a, **named)[:2],), named


def _trsyl(d):
    return ((_schur(d)[0], _schur(d, d.k)[0], d.array(d.n, d.k)),
            {"trana": d.one("N", d.adjoint), "tranb": d.one("N", d.adjoint), "isgn": d.one(1, -1)})


CASES |= {"gehrd": _gehrd, "orghr": _orghr, "unghr": _orghr, "trsyl": _trsyl}
CASES["rot"] = lambda d: ((d.array(d.n), d.array(d.n), 0.6, 0.8), {"incx": -1})

# What is fixed up to a sign or phase, by the place among the results.
MAGNITUDES = {"gesdd": (0, 2), "gesvd": (0, 2), "stein": (0,), "stemr": (2,), "pteqr": (2,),
              **dict.fromkeys(("syev", "syevd", "syevr", "syevx", "sygv", "sygvd", "sygvx", "sbev", "sbevd", "sbevx",
                               "stev", "stevd", "heev", "heevd", "heevr", "heevx", "hegv", "hegvd", "hegvx", "hbevd",
                               "hbevx"), (1,))}
# What is work space, or left open: the rest of a matrix that LAPACK destroys, sizes of work arrays.
OPEN = {"gelss": (0, 4), "geqrf": (2,), "gerqf": (2,), "geqp3": (3,), "orgqr": (1,), "ungqr": (1,), "orgrq": (1,),
        "ungrq": (1,), "ormqr": (1,), "unmqr": (1,), "gelsy": (0,), "pteqr": (1,), "syevr": (3,), "heevr": (3,)}
FIRST = {("gelss", 1), ("gelsd", 0), ("gelsy", 1)}
# Bounds and estimates, which rounding changes.
ROUGH = {"gesvx": (9, 10), "posvx": (7, 8), "sysvx": (6, 7), "hesvx": (4, 5), "gtsvx": (7, 8), "ptsvx": (4, 5)}


def compare(name, args, named, tol=None):
    family = name[1:]
    want = getattr(theirs, name)(*copy.deepcopy(args), **copy.deepcopy(named))  # SciPy changes some of them in place
    got = getattr(ours, name)(*args, **named)
    want, got = (x if isinstance(x, tuple) else (x,) for x in (want, got))
    assert len(got) == len(want)
    eps = np.finfo(DTYPES[name[0]]).eps
    tol = (2000 if tol is None else tol) * eps
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        where = f"result {i} of {name}"
        if isinstance(w, bytes):
            assert g == w, where
            continue
        g, w = np.asarray(g), np.asarray(w)
        assert g.shape == w.shape, where
        assert g.dtype == w.dtype, where
        if i in OPEN.get(family, ()):
            continue
        if (family, i) in FIRST:  # the other rows are what is left of the right-hand sides
            g, w = g[:len(args[0].T)], w[:len(args[0].T)]
        if i == 1 and family.endswith(("evr", "evx", "gvx")):  # the columns of the eigenvalues found
            g, w = g[:, :want[2]], w[:, :want[2]]
        if family == "gelsy" and i == 2:  # rounding errors choose the others
            g, w = g[:want[3]], w[:want[3]]
        if w.dtype.kind == "i":
            np.testing.assert_array_equal(g, w, err_msg=where)
            continue
        if i in ROUGH.get(family, ()):
            assert np.all(g <= 30 * w + 1e3 * eps), where
            assert np.all(w <= 30 * g + 1e3 * eps), where
            continue
        if i in MAGNITUDES.get(family, ()):
            if family.endswith(("ev", "evd")) and not named.get("compute_v", 1) or named.get("jobz") == "N":
                continue
            g, w = np.abs(g), np.abs(w)
        # Vectors and condition numbers are as sensitive as the problem is.
        loose = i in MAGNITUDES.get(family, ()) or family.endswith("vx") and w.ndim == 0
        size = np.max(np.abs(w), initial=0) * (100 if loose else 1)
        np.testing.assert_allclose(g, w, rtol=tol, atol=tol * max(size, 1e-30) * 10, err_msg=where)


FAMILIES = sorted({name[1:] for name in ours._ROUTINES[False] if "lwork" not in name and name[1:] in CASES})


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("code", "sdcz")
def test_against_scipy(family, code):
    if (family, code) not in NAMES:
        return
    for seed in range(40):
        d = Draw(code, seed)
        args, named = CASES[family](d)
        try:
            compare(NAMES[family, code], args, named)
        except Exception as e:
            e.add_note(f"seed {seed}, n {d.n}, m {d.m}, k {d.k}, {named}")
            raise


# What defines the results that LAPACK does not fix.


def near(a, b, code, size=None):
    a, b = np.asarray(a), np.asarray(b)
    size = max(1.0, float(np.abs(b).max(initial=0)) if size is None else size)
    np.testing.assert_allclose(a, b, rtol=0, atol=2000 * np.finfo(DTYPES[code]).eps * size)


def draws(code, count=25, sizes=SIZES):
    return (Draw(code, seed, sizes) for seed in range(count))


def pairs_of(w, v, is_real):
    """The complex eigenvectors from ``geev`` and ``ggev``."""
    v = v.astype(complex)
    if is_real:
        for j in np.flatnonzero(w.imag > 0):
            v[:, j], v[:, j + 1] = v[:, j] + 1j * v[:, j + 1], v[:, j] - 1j * v[:, j + 1]
    return v


def joined(w, code):
    """``wr`` and ``wi``, or ``w``, in front of the rest."""
    return (w[0] + 1j * w[1], *w[2:]) if code in "sd" else w


def same_values(a, b, code, size=None):
    """The same eigenvalues in any order."""
    a, b = list(a), list(b)
    for x in a:
        i = int(np.argmin([abs(x - y) for y in b]))
        near(x, b.pop(i), code, size)


@pytest.mark.parametrize("code", "sdcz")
def test_geev(code):
    for d in draws(code):
        a = d.square()
        w, vl, vr, info = joined(getattr(ours, code + "geev")(a), code)
        want = joined(d.their("geev")(a), code)
        assert info == 0
        same_values(w, want[0], code, 100)
        vl, vr = pairs_of(w, vl, d.is_real), pairs_of(w, vr, d.is_real)
        near(a @ vr, vr * w, code, 10)
        near(vl.conj().T @ a, w[:, None] * vl.conj().T, code, 10)
        near(np.linalg.norm(vr, axis=0), np.ones(d.n), code)
        near(np.linalg.norm(vl, axis=0), np.ones(d.n), code)
        big = np.abs(vr).argmax(0)
        near(vr[big, np.arange(d.n)].imag, np.zeros(d.n), code)
        alone = getattr(ours, code + "geev")(a, compute_vl=0, compute_vr=0)
        assert [np.shape(x) for x in alone] == [np.shape(x) for x in d.their("geev")(a, compute_vl=0, compute_vr=0)]


@pytest.mark.parametrize("code", "sdcz")
def test_ggev(code):
    for d in draws(code):
        a, b = d.square(), d.square()
        out = getattr(ours, code + "ggev")(a, b)
        want = d.their("ggev")(a, b)
        assert [np.shape(x) for x in out] == [np.shape(x) for x in want]
        assert [np.asarray(x).dtype for x in out] == [np.asarray(x).dtype for x in want]
        alpha, beta, vl, vr, _, info = joined(out, code)
        assert info == 0
        vl, vr = pairs_of(alpha, vl, d.is_real), pairs_of(alpha, vr, d.is_real)
        near(a @ vr * beta, b @ vr * alpha, code, 50)
        near((vl.conj().T @ a) * beta[:, None], (vl.conj().T @ b) * alpha[:, None], code, 50)
        near((np.abs(vr.real) + np.abs(vr.imag)).max(0), np.ones(d.n), code)


def is_schur(t, is_real, triangular=False):
    assert np.all(np.tril(t, -2 if is_real and not triangular else -1) == 0)
    if is_real:
        below = np.diag(t, -1) != 0
        assert not np.any(below[1:] & below[:-1])


@pytest.mark.parametrize("code", "sdcz")
@pytest.mark.parametrize("sort", [0, 1])
def test_gees(code, sort):
    for d in draws(code):
        a = d.array(d.n, d.n)

        def select(re, im=0):
            return re.real > 0

        t, sdim, *w, vs, _, info = getattr(ours, code + "gees")(select, a, sort_t=sort)
        want = d.their("gees")(select, a, sort_t=sort)
        w, wanted = (joined((*x, 0), code)[0] for x in (w, want[2:-3]))
        assert info == 0
        assert sdim == want[1] == (np.sum(w.real > 0) if sort else 0)
        assert np.all(w[:sdim].real > 0)
        is_schur(t, d.is_real)
        near(vs @ t @ vs.conj().T, a, code, 30)
        near(vs.conj().T @ vs, np.eye(d.n), code)
        same_values(w, wanted, code, 300)
        # SciPy takes it for the form that LAPACK makes.
        back = d.their("trexc")(t, vs, 1, d.n)
        near(back[1] @ back[0] @ back[1].conj().T, a, code, 30)


@pytest.mark.parametrize("code", "sdcz")
@pytest.mark.parametrize("sort", [0, 1])
def test_gges(code, sort):
    for d in draws(code, 20):
        a, b = d.square(), d.square()

        def of_pair(alpha, beta):
            return abs(alpha) < abs(beta)

        def of_real_pair(re, im, beta):
            return np.hypot(re, im) < abs(beta)

        select = of_real_pair if d.is_real else of_pair

        out = getattr(ours, code + "gges")(select, a, b, sort_t=sort)
        want = d.their("gges")(select, a, b, sort_t=sort)
        assert [np.shape(x) for x in out] == [np.shape(x) for x in want]
        s, t, sdim, *w, q, z, _, info = out
        assert info == 0
        assert sdim == want[2]
        is_schur(s, d.is_real)
        is_schur(t, d.is_real, triangular=True)
        near(q @ s @ z.conj().T, a, code, 30)
        near(q @ t @ z.conj().T, b, code, 30)
        alpha, beta = joined(w, code)
        assert np.all(np.abs(alpha[:sdim]) < np.abs(beta[:sdim]))


@pytest.mark.parametrize("code", "sdcz")
def test_moved_eigenvalues(code):
    for d in draws(code):
        t, q = _schur(d)
        a = q @ t @ q.conj().T
        i, j = 1 + d.flag(d.n - 1), 1 + d.flag(d.n - 1)
        s, p, info = getattr(ours, code + "trexc")(t, q, i, j)
        want = d.their("trexc")(t, q, i, j)
        assert info == want[2]
        near(np.diag(s), np.diag(want[0]), code, 100)
        near(p @ s @ p.conj().T, a, code, 30)
        select = d.rng.integers(0, 2, d.n)
        room = {"lwork": 5000, "liwork": 5000} if d.is_real else {"lwork": 5000}
        s, p, *w, m, cond, sep, info = getattr(ours, code + "trsen")(select, t, q, **room)
        want = d.their("trsen")(select, t, q, **room)
        assert (m, info) == (want[-4], want[-1])
        near(p @ s @ p.conj().T, a, code, 30)
        near(joined(w, code)[0] if not d.is_real else joined((*w, 0), code)[0],
             want[2] if not d.is_real else want[2] + 1j * want[3], code, 100)
        assert cond == pytest.approx(want[-3], rel=1e-2 if code in "sc" else 1e-6)
        assert 0.2 * want[-2] <= sep <= 5 * want[-2]


@pytest.mark.parametrize("code", "sdcz")
def test_moved_eigenvalues_of_a_pencil(code):
    for d in draws(code, 20):
        s, t, q, z = _generalized_schur(d)
        a, b = q @ s @ z.conj().T, q @ t @ z.conj().T
        i, j = 1 + d.flag(d.n - 1), 1 + d.flag(d.n - 1)
        out = getattr(ours, code + "tgexc")(s, t, q, z, i, j)
        want = d.their("tgexc")(s, t, q, z, i, j)
        assert [np.shape(x) for x in out] == [np.shape(x) for x in want]
        near(out[2] @ out[0] @ out[3].conj().T, a, code, 50)
        near(out[2] @ out[1] @ out[3].conj().T, b, code, 50)
        select = d.rng.integers(0, 2, d.n)
        named = {"ijob": d.flag(5), "lwork": 20000, "liwork": 20000}
        *_, q1, z1, m, pl, pr, dif, info = out = getattr(ours, code + "tgsen")(select, s, t, q, z, **named)
        want = d.their("tgsen")(select, s, t, q, z, **named)
        assert [np.shape(x) for x in out] == [np.shape(x) for x in want]
        assert (m, info) == (want[-5], want[-1])
        near(q1 @ out[0] @ z1.conj().T, a, code, 50)
        near(q1 @ out[1] @ z1.conj().T, b, code, 50)
        if named["ijob"] in (1, 4, 5):
            assert (pl, pr) == pytest.approx(want[-4:-2], rel=1e-2 if code in "sc" else 1e-6)
        if named["ijob"] in (3, 5):  # from 1-norms, as in LAPACK
            fixed = slice(None if d.is_real else 1)  # ``ztgsen`` mixes up two matrices for the second
            assert np.all(dif[fixed] <= 5 * want[-2][fixed])
            assert np.all(want[-2][fixed] <= 5 * dif[fixed])
        elif named["ijob"] in (2, 4):  # LAPACK's are larger than the smallest singular value too
            assert np.all(dif <= 1.1 * want[-2])


@pytest.mark.parametrize("code", "sd")
def test_tgsyl(code):
    for d in draws(code):
        (a, e), m = _generalized_schur(d)[:2], d.n
        d.n = d.k
        b, f = _generalized_schur(d)[:2]
        c, g = d.array(m, d.k), d.array(m, d.k)
        for trans in "NT":
            r, l, scale, _, info = getattr(ours, code + "tgsyl")(a, b, c, e, f, g, trans=trans)
            assert (scale, info) == (1, 0)
            size = 10 * max(np.abs(r).max(), np.abs(l).max(), 1)
            if trans == "N":
                near(a @ r - l @ b, c, code, size)
                near(e @ r - l @ f, g, code, size)
            else:
                near(a.T @ r + e.T @ l, c, code, size)
                near(r @ b.T + l @ f.T, -g, code, size)
        dif = getattr(ours, code + "tgsyl")(a, b, c, e, f, g, ijob=1)[3]
        assert dif <= 1.1 * d.their("tgsyl")(a, b, c, e, f, g, ijob=1)[3]
        if m * d.k < 100:
            system = np.block([[np.kron(np.eye(d.k), x), -np.kron(y.T, np.eye(m))] for x, y in ((a, b), (e, f))])
            assert dif == pytest.approx(np.linalg.svd(system)[1][-1], rel=0.1)


@pytest.mark.parametrize("code", "sd")
def test_gejsv(code):
    for d in draws(code):
        a = d.tall()
        named = {"joba": d.flag(5), "jobu": d.flag(3), "jobv": d.flag(3)}
        try:
            want = d.their("gejsv")(a, **named)
        except REFUSED:
            with pytest.raises(ours.error):
                getattr(ours, code + "gejsv")(a, **named)
            continue
        out = getattr(ours, code + "gejsv")(a, **named)
        assert [np.shape(x) for x in out] == [np.shape(x) for x in want]
        s, u, v, _, _, info = out
        assert info == want[-1]
        if info < 0:
            continue
        near(s, want[0] * want[3][0] / want[3][1], code, 20)
        n = a.shape[1]
        if named["jobu"] < 2 and named["jobv"] < 2:
            near(u[:, :n] * s @ v.T, a, code, 20)


@pytest.mark.parametrize("name", ["sorcsd", "dorcsd", "cuncsd", "zuncsd"])
def test_csd(name):
    code = name[0]
    for d in draws(code, 15):
        m = d.n + 1
        p, q = 1 + d.flag(m - 2), 1 + d.flag(m - 2)
        x = np.linalg.qr(d.array(m, m))[0]
        blocks = x[:p, :q], x[:p, q:], x[p:, :q], x[p:, q:]
        sizes = d.their(name[1:] + "_lwork")(m, p, q)[:-1]
        keys = ("lwork",) if d.is_real else ("lwork", "lrwork")
        named = {k: int(np.real(s)) for k, s in zip(keys, sizes, strict=True)}
        named["signs"] = d.flag()
        out = getattr(ours, name)(*blocks, **named)
        want = getattr(theirs, name)(*blocks, **named)
        assert [np.shape(o) for o in out] == [np.shape(o) for o in want]
        *_, theta, _, _, _, _, info = out
        assert info == 0
        near(theta, want[-6], code, 10)
        # The middle factor is the same in both, so that the outer ones of each give it.
        middle = [np.block([[a[-5], np.zeros((p, m - p))], [np.zeros((m - p, p)), a[-4]]]).conj().T @ x
                  @ np.block([[a[-3], np.zeros((q, m - q))], [np.zeros((m - q, q)), a[-2]]]).conj().T for a in (out, want)]
        near(*middle, code, 10)


def test_names():
    mine = {x for x in dir(ours) if not x.startswith("_")}
    assert {x for x in dir(theirs) if not x.startswith("_") and callable(getattr(theirs, x))} <= mine | {"find_best_lapack_type", "routine"}
    assert len(ours._ROUTINES[False]) == 622  # and ilaver


@pytest.mark.parametrize("name", sorted(n for n in ours._ROUTINES[False] if "lwork" not in n and n[1:] in CASES))
def test_order_nan_and_shape(name):
    """What SciPy may crash on: order 0 gives a result or an exception, and of NaNs something tells, ``info`` or a NaN.
    For orders 1 and 5, the shapes are those of SciPy, and it raises where SciPy does."""
    function = getattr(ours, name)
    with contextlib.suppress(*REFUSED, IndexError):  # some are made with SciPy
        args, named = CASES[name[1:]](Draw(name[0], 7, [0]))
        function(*args, **named)
    for size in (1, 5):
        args, named = CASES[name[1:]](Draw(name[0], 7, [size]))
        try:
            want = getattr(theirs, name)(*copy.deepcopy(args), **copy.deepcopy(named))
        except REFUSED:
            with pytest.raises(REFUSED):
                function(*args, **named)
            continue
        got = function(*args, **named)
        got, want = (x if isinstance(x, tuple) else (x,) for x in (got, want))
        assert [np.shape(x) for x in got] == [np.shape(x) for x in want]
        nans = [np.full_like(a, np.nan) if np.ndim(a) and a.dtype.kind in "fc" else a for a in args]
        got = function(*nans, **named)
        got = got if isinstance(got, tuple) else (got,)
        assert [np.shape(x) for x in got] == [np.shape(x) for x in want]
        if name[1:] not in ("orghr", "unghr"):  # which may be the identity
            singular = name.endswith("con") and got[0] == 0
            assert singular or np.any(got[-1] != 0) or any(np.isnan(x).any() for x in got if not isinstance(x, bytes))


def test_get_lapack_funcs():
    a = np.eye(3, dtype=np.float32)
    for got, want in [(get_lapack_funcs("gesv", (a,)), "sgesv"), (get_lapack_funcs("orgqr", (a,)), "sorgqr"),
                      (get_lapack_funcs("orgqr", dtype=complex), "zungqr")]:
        assert got.__name__ == want
        assert got(*([a, a] if want == "sgesv" else [a.astype(got.dtype), np.zeros(3, got.dtype)]))[-1] == 0
    with pytest.raises(ValueError, match="nothing"):
        get_lapack_funcs("nothing", (a,))


def test_every_function_has_scipys_signature():
    for name in ours._ROUTINES[False]:
        doc = getattr(theirs, name).__doc__.split("\n")[0]
        want = doc[doc.index("(") + 1:doc.rindex(")")].replace("[", "").replace("]", "")
        got = [p for p in inspect.signature(getattr(ours, name)).parameters]
        want = [x.strip() for x in want.split(",") if x.strip()]
        assert got == ["select" + x.partition("select")[2] if "select" in x else x for x in want], name


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("which", [0, 1])
def test_pencils_that_are_not_finite(bad, which):
    """They are not reordered, and come back as they were."""
    pair = [np.triu(np.random.default_rng(i).normal(size=(4, 4))) * 1e9 for i in (0, 1)]
    pair[which][0, 2] = bad
    for code in "dz":
        a, b, *rest = getattr(ours, code + "tgsen")([0, 1, 0, 1], *pair, np.eye(4), np.eye(4))
        np.testing.assert_allclose(np.asarray(a), pair[0], rtol=1e-14)
        np.testing.assert_allclose(np.asarray(b), pair[1], rtol=1e-14)
        assert rest[-1] == 1


@pytest.mark.parametrize("lower", [0, 1])
def test_pivots_that_are_no_blocks(lower):
    for ipiv in ([-1, 2, 3], [1, 2, -3], [1, -2, 3], [-1, -1, -1], [0, 1, 2], [1, 2, 9]):
        with pytest.raises((ValueError, ours.error)):
            ours.dsytrs(np.eye(3), ipiv, np.ones(3), lower=lower)
        with pytest.raises((ValueError, ours.error)):
            ours.zhetri(np.eye(3), ipiv, lower=lower)


def test_order_0_of_ptsvx_with_a_factor():
    """``df`` may have an element that is not used."""
    x = ours.dptsvx([], [], np.ones((0, 2)), fact="F", df=[1.0], ef=[1.0])[2]
    assert np.shape(x) == (0, 2)


@pytest.mark.parametrize("name", ["ssy", "dsy", "csy", "zsy", "che", "zhe"])
@pytest.mark.parametrize("lower", [0, 1])
def test_symmetric_systems_by_blocks(name, lower):
    """With 16 right sides or more, `sytrs` solves by blocks. Zeros on the diagonal ask for pivots of order 2."""
    dtype = np.dtype({"s": "f4", "d": "f8", "c": "c8", "z": "c16"}[name[0]])
    rng = np.random.default_rng(3)
    for n in [15, 16, 17, 70]:
        a = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if dtype.kind == "c" else 0)
        a[np.arange(n), np.arange(n)] *= rng.random(n) < 0.5
        a = (a + (a.conj().T if name[1:] == "he" else a.T)).astype(dtype)
        ld, piv, info = getattr(theirs, name + "trf")(a, lower=lower)
        assert info == 0
        assert (piv < 0).any()
        b = rng.standard_normal((n, 20)).astype(dtype)
        size = np.finfo(dtype).eps * np.linalg.cond(a) * n
        x = np.asarray(getattr(ours, name + "trs")(ld, piv, b, lower=lower)[0])
        want = np.linalg.solve(a, b)
        np.testing.assert_allclose(x, want, rtol=0, atol=size * abs(want).max())
        x = np.asarray(getattr(ours, name + "tri")(ld, piv, lower=lower)[0])
        mine, other = (np.tril, np.triu) if lower else (np.triu, np.tril)
        want = np.linalg.inv(a)
        np.testing.assert_allclose(mine(x), mine(want), rtol=0, atol=size * abs(want).max())
        k = 1 if lower else -1
        np.testing.assert_array_equal(other(x, k), other(ld, k))


def test_large_complex_schur_form():
    """So many rotations that they are applied in several parts."""
    n = 200
    rng = np.random.default_rng(5)
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    t, _, _, z, _, info = (np.asarray(x) for x in ours.zgees(lambda x: None, a))
    assert info == 0
    np.testing.assert_array_equal(np.tril(t, -1), 0)
    np.testing.assert_allclose(z @ t @ z.conj().T, a, rtol=0, atol=1e-12)
    np.testing.assert_allclose(z.conj().T @ z, np.eye(n), rtol=0, atol=1e-13)
