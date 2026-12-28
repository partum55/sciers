"""``linalg.blas`` against SciPy: every function with random arguments, offsets, increments and memory orders."""

import inspect

import numpy as np
import pytest
import sciers.linalg
import sciers.linalg.blas as ours
import scipy.linalg.blas as theirs
from sciers._sciers import _blas
from scipy.linalg import _fblas

NAMES = list(_blas.names())
SIZES = 1, 2, 3, 7, 40


class Draw:
    """Random arguments of one function."""

    def __init__(self, name, code, seed):
        self.rng = np.random.default_rng([seed, *name.encode()])
        self.dtype = np.dtype({"s": "f4", "d": "f8", "c": "c8", "z": "c16"}[code])
        self.complex = code in "cz"

    def array(self, *shape):
        a = self.rng.uniform(-1, 1, shape)
        if self.complex:
            a = a + 1j * self.rng.uniform(-1, 1, shape)
        # Also of another type and in another order, which have to be converted.
        a = a.astype(self.dtype if self.rng.random() < 0.8 else np.complex128 if self.complex else np.float64)
        a = np.array(a, order=self.rng.choice(["C", "F"]))
        return a[::-1] if self.rng.random() < 0.2 else a

    def number(self, real=False):
        x = float(self.rng.choice([0.0, 1.0, -0.7, 2.5], p=[0.1, 0.2, 0.4, 0.3]))
        return x if real or not self.complex or self.rng.random() < 0.3 else complex(x, self.rng.uniform(-1, 1))

    def flag(self, top=1):
        return int(self.rng.integers(top + 1))

    def size(self):
        return int(self.rng.choice(SIZES))

    def maybe(self, value):
        return value if self.rng.random() < 0.6 else None

    def vector(self, name, n):
        """A vector for ``n`` elements with its offset and increment."""
        step = int(self.rng.choice([1, 1, 2, -1, -3]))
        offset = int(self.rng.choice([0, 0, 1, 4]))
        spare = int(self.rng.integers(3))
        x = self.array(offset + (n - 1) * abs(step) + 1 + spare)
        return x, {f"off{name}": offset, f"inc{name}": step}

    def triangular(self, n):
        """A matrix that is good to solve with, in both of its triangles."""
        return self.array(n, n) / n + 2 * np.eye(n, dtype=self.dtype)

    def band(self, k, n):
        a = self.array(k + 1 + self.flag(), n) / (k + 1)
        a[0] += 2
        a[k] += 2
        return a


def packed(a, lower):
    n = len(a)
    return np.concatenate([a[j:, j] if lower else a[:j + 1, j] for j in range(n)])


def arguments(name, family, code, seed):
    """Positional and named arguments for ``name``."""
    d = Draw(name, code, seed)
    n, m = d.size(), d.size()
    x, at_x = d.vector("x", n)
    y, at_y = d.vector("y", n)
    if family == "rotg":
        return (d.number(), d.number()), {}
    if family == "rotmg":
        return tuple(d.rng.choice([-1, 1, 1, 1], 4) * 10 ** d.rng.uniform(-6, 6, 4)), {}
    if family in ("rot", "rotm", "swap", "copy", "axpy", "dot", "dotc"):
        extra = {"rot": (0.6, 0.8), "rotm": (np.array([d.rng.integers(-2, 2), 0.3, -0.4, 0.5, 0.6]),)}.get(family, ())
        named = {"a": d.number()} if family == "axpy" else {}
        return (x, y, *extra), {"n": n, **at_x, **at_y, **named}
    if family in ("nrm2", "asum", "iamax", "scal", "scal_real"):
        if family == "nrm2":
            at_x["incx"] = abs(at_x["incx"])
        first = (d.number(family == "scal_real"),) if family.startswith("scal") else ()
        return (*first, x), {"n": n, **at_x}
    alpha, beta, lower = d.number(), d.number(), d.flag()
    if family in ("gemv", "gbmv"):
        trans = d.flag(2)
        if family == "gbmv":
            kl, ku = d.flag(2), d.flag(2)
            m = max(m, kl + ku + 1)
        rows, cols = (n, m) if trans else (m, n)
        (x, at_x), (y, at_y) = d.vector("x", cols), d.vector("y", rows)
        named = {"beta": beta, "y": d.maybe(y), "trans": trans, **at_x, **at_y}
        if family == "gemv":
            return (alpha, d.array(m, n), x), named
        return (m, n, kl, ku, alpha, d.array(kl + ku + 1 + d.flag(), n), x), named
    if family in ("symv", "hemv", "sbmv", "hbmv", "spmv", "hpmv"):
        named = {"beta": beta, "y": d.maybe(y), "lower": lower, **at_x, **at_y}
        if family[1:] == "bmv":
            k = d.flag(3)
            return (k, alpha, d.array(k + 1 + d.flag(), n), x), named
        if family[1:] == "pmv":
            return (n, alpha, d.array(n * (n + 1) // 2 + d.flag()), x), named
        return (alpha, d.array(n, n), x), named
    if family in ("trmv", "tbmv", "tpmv", "trsv", "tbsv", "tpsv"):
        named = {"lower": lower, "trans": d.flag(2), "diag": d.flag(), **at_x}
        if family[1] == "b":
            k = d.flag(3)
            return (k, d.band(k, n), x), named
        a = d.triangular(n)
        return ((n, packed(a, lower), x) if family[1] == "p" else (a, x)), named
    if family in ("ger", "gerc"):
        steps = d.rng.choice([1, -1], 2).tolist()
        return (alpha, d.array(m), d.array(n)), {"incx": steps[0], "incy": steps[1], "a": d.maybe(d.array(m, n))}
    if family in ("syr", "her", "syr2", "her2"):
        two = family[-1] == "2"
        named = {"lower": lower, "n": n, "a": d.maybe(d.array(n, n)), **at_x, **(at_y if two else {})}
        return ((alpha, x, y) if two else (alpha, x)), named
    if family in ("spr", "hpr", "spr2", "hpr2"):
        two = family[-1] == "2"
        ap = d.array(n * (n + 1) // 2 + d.flag())
        if name in ("cspr", "zspr"):  # with a negative increment, OpenBLAS reads what is not the vector's
            at_x["incx"] = abs(at_x["incx"])
        return ((n, alpha, x, y, ap) if two else (n, alpha, x, ap)), {"lower": lower, **at_x, **(at_y if two else {})}
    k = d.size()
    if family == "gemm":
        ta, tb = d.flag(2), d.flag(2)
        a, b = d.array(*((k, m) if ta else (m, k))), d.array(*((n, k) if tb else (k, n)))
        return (alpha, a, b), {"beta": beta, "c": d.maybe(d.array(m, n)), "trans_a": ta, "trans_b": tb}
    side = d.flag()
    order = n if side else m
    if family in ("symm", "hemm"):
        named = {"beta": beta, "c": d.maybe(d.array(m, n)), "side": side, "lower": lower}
        return (alpha, d.array(order, order), d.array(m, n)), named
    if family in ("syrk", "herk", "syr2k", "her2k"):
        trans = d.flag() * (2 if family[0] == "h" else 1)
        shape = (k, n) if trans else (n, k)
        named = {"beta": beta, "c": d.maybe(d.array(n, n)), "trans": trans, "lower": lower}
        return (alpha, d.array(*shape), *([d.array(*shape)] if family[-2] == "2" else [])), named
    assert family in ("trmm", "trsm")
    named = {"side": side, "lower": lower, "trans_a": d.flag(2), "diag": d.flag()}
    return (alpha, d.triangular(order), d.array(m, n)), named


def same(got, want, rtol):
    if isinstance(want, tuple):
        assert isinstance(got, tuple) and len(got) == len(want)
        for g, w in zip(got, want, strict=True):
            same(g, w, rtol)
    elif isinstance(want, np.ndarray):
        got = np.asarray(got)
        assert got.dtype == want.dtype and got.shape == want.shape
        assert got.flags.f_contiguous
        np.testing.assert_allclose(got, want, rtol=rtol, atol=rtol * max(1, np.abs(want).max(initial=0)))
    else:
        assert type(got) is type(want)
        np.testing.assert_allclose(got, want, rtol=rtol, atol=rtol)


@pytest.mark.parametrize("name, family, code", NAMES, ids=[n for n, _, _ in NAMES])
def test_random(name, family, code):
    rtol = 2e-4 if code in "sc" else 1e-12
    for seed in range(60):
        args, named = arguments(name, family, code, seed)
        kept = [np.array(a) for a in args]
        got = getattr(ours, name)(*args, **named)
        assert all(np.array_equal(a, b) for a, b in zip(args, kept, strict=True))
        # SciPy's ``copy``, ``swap``, ``scal`` and ``axpy`` write to their arguments.
        copies = [np.array(a, order="K") if isinstance(a, np.ndarray) else a for a in args]
        want = getattr(_fblas, name)(*copies, **{k: np.array(v, order="K") if isinstance(v, np.ndarray) else v
                                                 for k, v in named.items()})
        if name in ("crotg", "zrotg"):
            want = (complex(want[0].real), want[1])  # SciPy never sets the imaginary part
        same(got, want, rtol)


def test_names_and_signatures():
    assert {n for n, _, _ in NAMES} == {n for n in dir(_fblas) if not n.startswith("_")}
    assert len(NAMES) == 150
    for name, _, _ in NAMES:
        # "c = dgemm(alpha,a,b,[beta,c,...])"
        line = getattr(_fblas, name).__doc__.splitlines()[0]
        inside = line[line.index("(") + 1:line.rindex(")")]
        required, _, optional = inside.partition("[")
        parameters = inspect.signature(getattr(ours, name)).parameters.values()
        empty = inspect.Parameter.empty
        assert [p.name for p in parameters if p.default is empty] == [a for a in required.split(",") if a]
        assert [p.name for p in parameters if p.default is not empty] == [a for a in optional.rstrip("]").split(",") if a]


def outcome(function, args, named):
    try:
        return function(*args, **named)
    except Exception as e:  # noqa: BLE001
        return type(e).__name__ if type(e).__name__ in ("error", "TypeError", "ValueError") else e


def test_checks():
    """The same calls are refused."""
    a, v, w = np.arange(9.0).reshape(3, 3) + 5, [1.0, 2, 3], [4.0, 5]
    cases = [
        ("ddot", (v, w), {}), ("ddot", (v, v), {"n": 4}), ("ddot", (v, v), {"incx": 0}), ("ddot", (v, v), {"offx": 3}),
        ("ddot", (v, v), {"offy": -1}), ("ddot", (v, v), {"n": 0}), ("ddot", (v, v), {"n": -3}), ("ddot", ([], []), {}),
        ("dnrm2", (v,), {"incx": -1}), ("idamax", (v,), {"n": 0}), ("dscal", (2, v), {"incx": -1}),
        ("dasum", (v,), {"incx": -1}), ("idamax", (v,), {"incx": -1}),
        ("dgemv", (1, a, w), {}), ("dgemv", (1, a, v), {"y": w}), ("dgemv", (1, a, v), {"trans": 3}),
        ("dgemv", (1, a, v), {"offy": -1}), ("dgemv", (1, np.zeros((0, 3)), v), {}),
        ("dgemv", (1, np.zeros((3, 0)), v), {}), ("dgemv", (1, np.zeros((3, 0)), v), {"y": v, "beta": 2}),
        ("dgemv", (1, a[None], v), {}), ("dgemv", (1, a), {}), ("dgemv", (1, a, v), {"q": 1}),
        ("dgbmv", (2, 3, 1, 1, 1, a, v), {}), ("dgbmv", (3, 2, 1, 1, 1, a, v), {}), ("dgbmv", (3, 3, -1, 1, 1, a, v), {}),
        ("dsymv", (1, a[:2], v), {}), ("dsymv", (1, a, v), {"lower": 2}), ("dsbmv", (3, 1, a, v), {}),
        ("dspmv", (2, 1, [1, 2], v), {}), ("dspmv", (-1, 1, v, v), {}), ("dspr", (0, 1, v, v), {}),
        ("dtrmv", (a, v), {"trans": 3}), ("dtrsv", (a, v), {"trans": 3}), ("dtrsv", (a, v), {"diag": 2}),
        ("dtbsv", (1, a, v), {}), ("dtbsv", (-1, a, v), {}), ("dger", (1, v, w), {"incx": 2}),
        ("dger", (1, v, w), {"a": a}), ("dsyr", (1, v), {"n": 4}), ("dsyr", (1, v), {"n": 0}),
        ("dsyr", (1, []), {}), ("dsyr2", (1, v, w), {}), ("dsyr2", (1, v, w), {"n": 3}),
        ("dgemm", (1, a, a[:2]), {}), ("dgemm", (1, a, a[:2]), {"trans_b": 1}), ("dgemm", (1, a, a), {"c": a[:2]}),
        ("dgemm", (1, np.zeros((2, 0)), np.zeros((0, 3))), {}), ("dgemm", (1, np.zeros((0, 2)), np.zeros((2, 3))), {}),
        ("dgemm", (1, np.zeros((2, 0)), np.zeros((0, 3))), {"beta": 2, "c": a[:2]}), ("dgemm", (1, 3, 4), {}),
        ("dsymm", (1, a, a[:2]), {}), ("dsymm", (1, a, a[:2]), {"side": 1}), ("dsyrk", (1, np.zeros((0, 3))), {}),
        ("dsyrk", (1, np.zeros((3, 0))), {}), ("dsyr2k", (1, a, a[:, :2]), {}), ("dtrmm", (1, a, a[:2]), {}),
        ("dtrmm", (1, a[:2], a[:2]), {}), ("dtrmm", (1, a[:, :2], a[:2]), {}), ("dtrsm", (1, a, a[:2]), {}),
        ("dtrsm", (1, a, a[:2]), {"side": 1}), ("dtrsm", (1, np.zeros((0, 0)), np.zeros((0, 2))), {}),
        ("drotm", (v, v, v), {}), ("dgemm", (None, a, a), {}), ("dgemm", ("x", a, a), {}), ("dgemm", ([2], a, a), {}),
        ("dgemm", (1, a, a), {"trans_a": "x"}), ("dgemm", (1, a, a), {"trans_a": 1.5}), ("dgemm", (1, a, a), {"beta": None}),
    ]
    for name, args, named in cases:
        copies = [np.array(x) if isinstance(x, (list, np.ndarray)) else x for x in args]
        want = outcome(getattr(_fblas, name), copies, named)
        got = outcome(getattr(ours, name), args, named)
        if isinstance(want, str) or isinstance(got, str):
            assert got == want, (name, args, named)
        else:
            same(got, want, 1e-13)
    with pytest.raises(ours.error, match=r"failed for 1st keyword n: ddot:n=4"):
        ours.ddot(v, v, n=4)
    with pytest.raises(ours.error, match="failed for 3rd argument x"):
        ours.dgemv(1, a, w)
    assert ours.dger(1, [], v).shape == (0, 3)  # SciPy's reads what is not there
    x = np.array([1 + 1j, 2 - 1j, 3j])
    same(ours.zspr(3, 2, x, np.zeros(6), incx=-1), _fblas.zspr(3, 2, x[::-1], np.zeros(6)), 1e-14)
    # What SciPy's functions do nothing for, with a message of the library.
    with pytest.raises(ours.error):
        ours.zherk(1, a, trans=1)
    with pytest.raises(ours.error):
        ours.zsyrk(1, a, trans=2)
    with pytest.raises(ours.error):
        ours.dgbmv(3, 3, 1, 1, 1, a[:2], v)
    with pytest.raises(MemoryError):
        ours.dgemv(1, a, v, incy=2**60)
    with pytest.raises(OverflowError):
        ours.ddot([1.0], [1.0], incx=2**70)

    # A band matrix without rows, not even the diagonal.
    empty, x = np.zeros((0, 3)), np.ones(3)
    for call in (lambda: ours.dsbmv(0, 1.0, empty, x), lambda: ours.zhbmv(0, 1.0, empty, x),
                 lambda: ours.dtbmv(0, empty, x), lambda: ours.dtbsv(0, empty, x)):
        with pytest.raises(ours.error, match="failed for .* argument a"):
            call()


def test_what_is_not_read():
    """NaNs where nothing should look."""
    nan, rng = np.nan, np.random.default_rng(3)
    a, x = rng.random((3, 3)), rng.random(3)
    bad, hole = np.full(3, nan), np.full((3, 3), nan)
    finite = [
        ours.dgemv(1, a, x, beta=0, y=bad), ours.dgemv(0, hole, bad), ours.dgemm(1, a, a, beta=0, c=hole),
        ours.dgemm(0, hole, hole), ours.daxpy(bad, x, a=0), ours.dger(0, bad, bad), ours.dtrmm(0, hole, hole),
        ours.dtrsm(0, hole, a), ours.dsymv(1, a, x, beta=0, y=bad), ours.dsymm(1, a, a, beta=0, c=hole),
    ]
    for lower in 0, 1:
        half = np.where(np.tri(3) if lower else np.tri(3).T, a, nan)
        finite += [ours.dsymv(1, half, x, lower=lower), ours.dtrmv(half, x, lower=lower),
                   ours.dtrsv(half, x, lower=lower), ours.dtrmm(1, half, a, lower=lower),
                   ours.dtrsm(1, half, a, lower=lower), ours.dsymm(1, half, a, lower=lower),
                   ours.dsymm(1, half, a, lower=lower, side=1)]
        unit = half.copy()
        np.fill_diagonal(unit, nan)
        finite += [f(unit, x, lower=lower, diag=1) for f in (ours.dtrmv, ours.dtrsv)]
        finite += [f(1, unit, a, lower=lower, diag=1) for f in (ours.dtrmm, ours.dtrsm)]
        # The other triangle stays as it is.
        for c in (ours.dsyrk(1, a, beta=2, c=half, lower=lower), ours.dsyr(1, x, a=half, lower=lower),
                  ours.dsyr2k(1, a, a, beta=0, c=half, lower=lower), ours.dsyr2(1, x, x, a=half, lower=lower)):
            assert np.array_equal(np.isnan(np.asarray(c)), np.isnan(half))
    assert all(np.isfinite(np.asarray(r)).all() for r in finite)

    # The diagonal of a hermitian matrix is real, whatever is there.
    h = a.astype(complex)
    np.fill_diagonal(h.imag, nan)
    for r in (ours.zhemv(1, h, x), ours.zhemm(1, h, a)):
        assert np.isfinite(np.asarray(r)).all()
    for r in (ours.zher(1, x, a=h), ours.zher2(1, x, x, a=h), ours.zherk(1, a, beta=1, c=h),
              ours.zher2k(1, a, a, beta=1, c=h)):
        assert (np.asarray(r).diagonal().imag == 0).all()


def test_scale():
    """Norms and rotations without overflow and underflow, by their definition."""
    for t, name in ((np.float32, "snrm2"), (np.float64, "dnrm2")):
        info = np.finfo(t)
        for big in (info.max / 4, info.max / 1e3, info.tiny, info.smallest_subnormal * 8, 1.0):
            x = np.full(7, big, t)
            np.testing.assert_allclose(getattr(ours, name)(x), np.sqrt(np.longdouble(7)) * np.longdouble(big), rtol=1e-6,
                                       atol=info.smallest_subnormal)
    assert ours.dnrm2([0.0, 0.0]) == 0
    assert ours.dnrm2([1.0, -np.inf]) == np.inf
    assert np.isnan(ours.dnrm2([np.inf, np.nan]))
    np.testing.assert_allclose(ours.dznrm2([3e200 + 4e200j]), 5e200, rtol=1e-15)

    for scale in (1e-310, 1e-300, 1e-160, 1.0, 1e160, 1e300):
        for a, b in ((3, 4), (-3, 4), (4, -3), (0, 2), (2, 0)):
            c, s = ours.drotg(a * scale, b * scale)
            np.testing.assert_allclose([c * c + s * s, c * b - s * a], [1, 0], atol=1e-14)
        for a, b in ((3 + 1j, 4 - 2j), (1e-200, 1j), (1j, 1e-200), (0, 2 - 1j), (2 + 1j, 0)):
            c, s = ours.zrotg(a * scale, b * scale)
            assert c.imag == 0
            size = max(abs(a), abs(b))
            np.testing.assert_allclose([c.real**2 + abs(s)**2, abs(c * (b / size) - np.conj(s) * (a / size))], [1, 0],
                                       atol=1e-12)


def test_special_values():
    nan, inf = np.nan, np.inf
    # The reference: a NaN counts only as the first element.
    assert ours.idamax([1.0, nan, 3.0]) == 2
    assert ours.idamax([nan, 5.0]) == 0
    assert ours.idamax([1.0, -inf, inf]) == 1
    assert ours.izamax([1 + 1j, 1.5]) == 0
    assert np.isnan(np.asarray(ours.dscal(0, [nan, inf]))).all()
    # A real factor does not mix the parts of a number.
    assert np.asarray(ours.zdscal(2.0, [complex(inf, 1)]))[0] == complex(inf, 2)
    # A singular matrix is not looked for.
    assert np.asarray(ours.dtrsv([[0.0, 1], [0, 1]], [1.0, 2])).tolist() == [-inf, 2]
    for side in 0, 1:
        for trans in 0, 1:
            args = [[0.0, 1], [0, 1e-310]], [[1.0, 2], [3, 4]]
            np.testing.assert_array_equal(np.isfinite(np.asarray(ours.dtrsm(1, *args, side=side, trans_a=trans))),
                                          np.isfinite(_fblas.dtrsm(1, *args, side=side, trans_a=trans)))
    grid = [0.0, -0.0, 1.0, -1.0, 1e-300, 1e300, 5e-324, inf, -inf, nan]
    for a in grid:
        for b in grid:
            for f in (ours.drotg, ours.srotg, ours.zrotg, ours.crotg):
                f(a, b)
            for c in grid:
                # No steps without end for an infinite scale.
                ours.drotmg(a, b, c, 1.0)
                ours.srotmg(b, 1.0, a, c)


def test_routines():
    f = ours.get_blas_funcs("gemm", dtype="complex64")
    assert (f.__name__, f.typecode, f.prefix, f.module_name, str(f.dtype), str(f.int_dtype)) == \
        ("cgemm", "c", "c", "fblas_64", "complex64", "int64")
    assert "cgemm" in repr(f) and "cgemm" in f.__doc__
    f = sciers.linalg.get_blas_funcs("gemm", (np.eye(2),), ilp64=False)
    assert f is ours.dgemm and (f.module_name, str(f.int_dtype)) == ("fblas", "int32")
    with pytest.raises(ValueError, match="could not be found"):
        ours.get_blas_funcs("nothing")
    with pytest.raises(ValueError, match="ilp64"):
        ours.get_blas_funcs("gemm", ilp64="yes")
    names = "nrm2", "dot", "ger"
    for t in "fdFD":
        want = [f.typecode for f in theirs.get_blas_funcs(names, dtype=t)] if t in "FD" else None
        if want:
            assert [f.typecode for f in ours.get_blas_funcs(names, dtype=t)] == want
    types = [np.ones((2, 3), t) for t in "?bhilfdFDgG"] + [np.ones((2, 3), t, order="F") for t in "fdFD"]
    for a in types:
        for b in types:
            got = ours.find_best_blas_type((a, b))
            want = theirs.find_best_blas_type((a, b))
            assert (got[0], str(got[1]), got[2]) == (want[0], str(want[1]), want[2])
        assert ours.find_best_blas_type((a,))[::2] == theirs.find_best_blas_type((a,))[::2]
        assert ours.find_best_blas_type(dtype=a.dtype)[0] == theirs.find_best_blas_type(dtype=a.dtype)[0]
    assert ours.find_best_blas_type()[0] == "d"
