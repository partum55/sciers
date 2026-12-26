"""``sciers.linalg.lapack`` against ``scipy.linalg.lapack``: every function of every family on random input.

``CASES`` has the arguments for each family. What LAPACK fixes is compared as it is: storage, pivots, signs of ``R`` and
``info``. Vectors that are only fixed up to a sign or a phase are compared by magnitude, and the rest has tests of what
defines it.
"""

import inspect
import warnings

import numpy as np
import pytest
import scipy.linalg.lapack as theirs

import sciers
import sciers.linalg.lapack as ours
from sciers.linalg import get_lapack_funcs

warnings.filterwarnings("ignore", category=RuntimeWarning)

DTYPES = {"s": np.float32, "d": np.float64, "c": np.complex64, "z": np.complex128}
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
    return d.array(n - 1), d.array(n), d.array(n - 1)


def _gttrs(d):
    d.n = max(d.n, 3)
    return (*d.their("gttrf")(*_gt(d))[:5], d.rhs()), {"trans": d.one("N", "T", d.adjoint)}


def _gtcon(d):
    d.n = max(d.n, 3)
    dl, e, du = _gt(d)
    norm = d.one("1", "I")
    a = np.diag(dl, -1) + np.diag(e) + np.diag(du, 1)
    return (*d.their("gttrf")(dl, e, du)[:5], norm1(a, norm)), {"norm": norm}


def _gtsvx(d):
    d.n = max(d.n, 3)
    t = _gt(d)
    named = {"trans": d.one("N", "T", d.adjoint)}
    if d.flag():
        named.update(zip(("fact", "dlf", "df", "duf", "du2", "ipiv"), ("F", *d.their("gttrf")(*t)[:5]), strict=True))
    return (*t, d.rhs()), named


def _pt(d):
    n = d.n
    return np.abs(d.reals(n)) + 4, d.array(max(n - 1, 0))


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
    return (a, b, (d.rng.random(d.n) < 0.2).astype(np.int32), 1e-4, 5000), {}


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
    n, step = d.n + 1, d.one(1, 2, -1)
    return (n, d.array(1)[0], d.array(1 + (n - 2) * abs(step))), {"incx": step}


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
    e = d.reals(d.n - 1)
    e[d.rng.random(d.n - 1) < 0.2] = 0
    return (d.reals(d.n), e, *r.values(), 0.0, d.one("B", "E")), {}


def _stein(d):
    e = d.reals(d.n - 1)
    e[d.rng.random(d.n - 1) < 0.2] = 0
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
    return (d.reals(d.n), np.append(d.reals(d.n - 1), 0).astype(d.real), *r.values()), {}


CASES = {
    "gbcon": _gbcon,
    "gbsv": lambda d: ((*_gb(d)[:3], d.rhs()), {}),
    "gbtrf": lambda d: ((lambda kl, ku, ab, _: ((ab, kl, ku), {"m": max(d.n - d.flag(2), 1)}))(*_gb(d))),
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
    "gesc2": lambda d: ((lambda f: ((f[0], d.array(len(f[0])), *f[1:3]), {}))(d.their("getc2")(_getc2(d)))),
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
    "gttrf": lambda d: (_gt(d), {}),
    "gttrs": _gttrs,
    "langb": lambda d: ((lambda kl, ku, ab, _: ((d.one(*"M1OIFE"), kl, ku, ab[kl:]), {}))(*_gb(d))),
    "lange": lambda d: ((d.one(*"M1OIFE"), d.array(d.m, d.n)), {}),
    "lantr": lambda d: ((d.one(*"M1OIFE"), (lambda a: a if d.lower else a.T)(d.tall())),
                        {"uplo": "UL"[d.lower], "diag": d.one("N", "U")}),
    "larf": _larf,
    "larfg": _larfg,
    "lartg": lambda d: ((d.array(1)[0] * d.flag(3), d.array(1)[0] * d.flag(3)), {}),
    "lasd4": _lasd4,
    "laswp": _laswp,
    "lauum": lambda d: ((d.square(),), {"lower": d.lower}),
    "orgqr": lambda d: (_reflectors(d), {}),
    "orgrq": lambda d: (_reflectors(d, "gerqf"), {}),
    "ormqr": _multiply,
    "ormrz": _multiply_rz,
    "pbsv": lambda d: ((_pb(d), d.rhs()), {"lower": d.lower}),
    "pbtrf": lambda d: ((_pb(d),), {"lower": d.lower}),
    "pbtrs": lambda d: ((d.their("pbtrf")(_pb(d), lower=d.lower)[0], d.rhs()), {"lower": d.lower}),
    "pftrf": _rfp,
    "pftri": _factored_rfp,
    "pftrs": lambda d: ((lambda a, where: ((*a, d.rhs()), where))(*_factored_rfp(d))),
    "pocon": lambda d: ((lambda a: ((d.their("potrf")(a, lower=d.lower)[0], norm1(a)), {"uplo": "UL"[d.lower]}))(
        d.definite())),
    "posv": lambda d: ((d.definite(), d.rhs()), {"lower": d.lower}),
    "posvx": _posvx,
    "potrf": lambda d: ((d.definite(),), {"lower": d.lower, "clean": d.flag()}),
    "potri": lambda d: ((d.their("potrf")(d.definite(), lower=d.lower)[0],), {"lower": d.lower}),
    "potrs": lambda d: ((d.their("potrf")(d.definite(), lower=d.lower)[0], d.rhs()), {"lower": d.lower}),
    "ppcon": lambda d: ((lambda a: ((d.n, d.their("pptrf")(d.n, packed(a, d.lower), lower=d.lower)[0], norm1(a)),
                                    {"lower": d.lower}))(d.definite())),
    "ppsv": lambda d: ((d.n, packed(d.definite(), d.lower), d.rhs()), {"lower": d.lower}),
    "pptrf": lambda d: ((d.n, packed(d.definite(), d.lower)), {"lower": d.lower}),
    "pptri": lambda d: ((d.n, d.their("pptrf")(d.n, packed(d.definite(), d.lower), lower=d.lower)[0]),
                        {"lower": d.lower}),
    "pptrs": lambda d: ((d.n, d.their("pptrf")(d.n, packed(d.definite(), d.lower), lower=d.lower)[0], d.rhs()),
                        {"lower": d.lower}),
    "pstf2": lambda d: ((d.definite(),), {"lower": d.lower}),
    "pstrf": lambda d: ((d.definite(),), {"lower": d.lower}),
    "pteqr": lambda d: ((*(np.asarray(x, dtype=d.real) for x in (np.abs(d.reals(d.n)) + 4, d.reals(d.n - 1))),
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
    "sterf": lambda d: ((d.reals(d.n), d.reals(d.n - 1)), {}),
    "stev": lambda d: ((d.reals(d.n), d.reals(d.n - 1)), {"compute_v": d.flag()}),
    "stevd": lambda d: ((d.reals(d.n), d.reals(d.n - 1)), {"compute_v": d.flag()}),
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
    "tbtrs": lambda d: ((lambda k: ((band(d, k * d.lower, k * (1 - d.lower))[0], d.rhs()),
                                    {"uplo": "UL"[d.lower], "trans": d.one("N", "T", d.adjoint),
                                     "diag": d.one("N", "U")}))(min(d.flag(3), d.n - 1))),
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
    CASES[f"{_pair}con"] = lambda d, p=_pair: (
        (lambda a, f, piv: ((f, piv, norm1(a)), {"lower": d.lower}))(*_bunch(d, f"{p}trf")))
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
CASES["rot"] = lambda d: ((d.array(d.n), d.array(d.n), 0.6, 0.8), {"incx": -1})

# What is fixed up to a sign or phase, by the place among the results.
MAGNITUDES = {"gesdd": (0, 2), "gesvd": (0, 2), "stein": (0,), "stemr": (2,), "pteqr": (2,),
              **dict.fromkeys(("syev", "syevd", "syevr", "syevx", "sygv", "sygvd", "sygvx", "sbev", "sbevd", "sbevx",
                               "stev", "stevd", "heev", "heevd", "heevr", "heevx", "hegv", "hegvd", "hegvx", "hbevd",
                               "hbevx"), (1,))}
# What is work space, or left open: the rest of a matrix that LAPACK destroys, sizes of work arrays.
OPEN = {"gelss": (0, 4), "geqrf": (2,), "gerqf": (2,), "geqp3": (3,), "orgqr": (1,), "ungqr": (1,), "orgrq": (1,),
        "ungrq": (1,), "ormqr": (1,), "unmqr": (1,), "gelsy": (0,)}
# Bounds and estimates, which rounding changes.
ROUGH = {"gesvx": (9, 10), "posvx": (7, 8), "sysvx": (6, 7), "hesvx": (4, 5), "gtsvx": (7, 8), "ptsvx": (4, 5)}


def compare(name, args, named, tol=None):
    family = name[1:]
    want = getattr(theirs, name)(*args, **named)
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
        size = np.max(np.abs(w), initial=0)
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
