"""The families of BLAS: signatures, defaults and checks of SciPy. See ``_f2py.py`` for the first argument, ``f``."""

# -- vectors ----------------------------------------------------------------------------------------------------------


def _one(f, x, n, offx, incx, positive=False):
    x = f.array("x", x)
    incx = f.step("incx", incx)
    if positive:
        f.check(incx > 0, "incx>0", "incx", incx)
    offx = f.whole("offx", offx, 0)
    f.check(0 <= offx < x.size, "offx>=0 && offx<len(x)", "offx", offx)
    n = f.whole("n", n, (x.size - offx) // abs(incx))
    f.check(x.size - offx > (n - 1) * abs(incx), "len(x)-offx>(n-1)*abs(incx)", "n", n)
    return x, [n, offx, incx]


def _two(f, x, y, n, offx, incx, offy, incy, last=False):
    x, y = f.array("x", x), f.array("y", y)
    incx, incy = f.step("incx", incx), f.step("incy", incy)
    offx, offy = f.whole("offx", offx, 0), f.whole("offy", offy, 0)
    f.check(0 <= offx < x.size, "offx>=0 && offx<len(x)", "offx", offx)
    f.check(0 <= offy < y.size, "offy>=0 && offy<len(y)", "offy", offy)
    # Only the default of ``rot`` counts a last element after which there is no whole increment.
    n = f.whole("n", n, (x.size - 1 - offx) // abs(incx) + 1 if last else (x.size - offx) // abs(incx))
    f.check(x.size - offx > (n - 1) * abs(incx), "len(x)-offx>(n-1)*abs(incx)", "n", n)
    f.check(y.size - offy > (n - 1) * abs(incy), "len(y)-offy>(n-1)*abs(incy)", "n", n)
    return x, y, [n, offx, incx, offy, incy]


def rotg(f, a, b):
    """The ``c`` and ``s`` of the Givens rotation with ``c*a + s*b = r`` and ``c*b - conj(s)*a = 0``."""
    return f.run([], [f.number("a", a), f.number("b", b)], [])


def rotmg(f, d1, d2, x1, y1):
    """The parameters of the modified Givens rotation that zeroes the second of ``sqrt(d1)*x1``, ``sqrt(d2)*y1``."""
    return f.run([], [f.number("d1", d1), f.number("d2", d2), f.number("x1", x1), f.number("y1", y1)], [])


def rot(f, x, y, c, s, n=None, offx=0, incx=1, offy=0, incy=1, overwrite_x=0, overwrite_y=0):
    """``(c*x + s*y, c*y - s*x)`` for real ``c`` and ``s``."""
    x, y, ints = _two(f, x, y, n, offx, incx, offy, incy, last=True)
    return f.run(ints, [f.number("c", c), f.number("s", s)], [x, y])


def rotm(f, x, y, param, n=None, offx=0, incx=1, offy=0, incy=1, overwrite_x=0, overwrite_y=0):
    """The vectors turned by the modified Givens rotation with the parameters of ``rotmg``."""
    x, y, ints = _two(f, x, y, n, offx, incx, offy, incy)
    param, _, _ = f.matrix("param", param, 5, 1)
    return f.run(ints, [], [x, y, param])


def swap(f, x, y, n=None, offx=0, incx=1, offy=0, incy=1):
    """``(y, x)``."""
    x, y, ints = _two(f, x, y, n, offx, incx, offy, incy)
    return f.run(ints, [], [x, y])


def copy(f, x, y, n=None, offx=0, incx=1, offy=0, incy=1):
    """``y`` with the elements of ``x`` in it."""
    x, y, ints = _two(f, x, y, n, offx, incx, offy, incy)
    return f.run(ints, [], [x, y])


def axpy(f, x, y, n=None, a=1.0, offx=0, incx=1, offy=0, incy=1):
    """``a*x + y``."""
    x, y, ints = _two(f, x, y, n, offx, incx, offy, incy)
    return f.run(ints, [f.number("a", a, 1.0)], [x, y])


def dot(f, x, y, n=None, offx=0, incx=1, offy=0, incy=1):
    """The sum of ``x*y``."""
    x, y, ints = _two(f, x, y, n, offx, incx, offy, incy)
    return f.run(ints, [], [x, y])


def dotc(f, x, y, n=None, offx=0, incx=1, offy=0, incy=1):
    """The sum of ``conj(x)*y``."""
    x, y, ints = _two(f, x, y, n, offx, incx, offy, incy)
    return f.run(ints, [], [x, y])


def scal(f, a, x, n=None, offx=0, incx=1):
    """``a*x``."""
    x, ints = _one(f, x, n, offx, incx)
    return f.run(ints, [f.number("a", a)], [x])


def scal_real(f, a, x, n=None, offx=0, incx=1, overwrite_x=0):
    """``a*x`` for a real ``a``."""
    return scal(f, a, x, n, offx, incx)


def nrm2(f, x, n=None, offx=0, incx=1):
    """The Euclidean norm of ``x``."""
    x, ints = _one(f, x, n, offx, incx, positive=True)
    return f.run(ints, [], [x])


def asum(f, x, n=None, offx=0, incx=1):
    """The sum of ``abs(x.real) + abs(x.imag)``."""
    x, ints = _one(f, x, n, offx, incx)
    return f.run(ints, [], [x])


def iamax(f, x, n=None, offx=0, incx=1):
    """The index of the first of the largest ``abs(x.real) + abs(x.imag)``."""
    x, ints = _one(f, x, n, offx, incx)
    return f.run(ints, [], [x])


# -- a matrix and vectors ---------------------------------------------------------------------------------------------


def _x_and_y(f, x, y, offx, incx, offy, incy, cols, rows=None, names=("n", "n")):
    incx, incy = f.step("incx", incx), f.step("incy", incy)
    offx, offy = f.whole("offx", offx, 0), f.whole("offy", offy, 0)
    x = f.span("x", x, offx, incx, cols, "incx", "offx", names[0])
    y = f.span("y", y, offy, incy, cols if rows is None else rows, "incy", "offy", names[1])
    return x, y, [offx, incx, offy, incy]


def _square(f, a):
    a, m, n = f.matrix("a", a)
    f.check(m == n, "shape(a,0)==shape(a,1)", "a")
    return a, n


def _band(f, k, a):
    a, rows, n = f.matrix("a", a)
    k = f.whole("k", k)
    f.check(0 <= k <= max(rows, 1) - 1, "k>=0&&k<=lda-1", "k", k)
    f.check(rows >= 1, "shape(a,0)>=k+1", "a")  # SciPy reads what is not there
    return k, a, n


def _packed(f, n, ap):
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    ap = f.array("ap", ap)
    f.check(ap.size >= n * (n + 1) // 2, "len(ap)>=(n*(n+1)/2)", "ap")
    return n, ap


def _scalars(f, alpha, beta):
    return [f.number("alpha", alpha), f.number("beta", beta, 0.0)]


def gemv(f, alpha, a, x, beta=0.0, y=None, offx=0, incx=1, offy=0, incy=1, trans=0, overwrite_y=0):
    """``alpha*op(a)@x + beta*y``, where ``op`` is the transpose for ``trans=1`` and the adjoint for ``trans=2``."""
    trans = f.op("trans", trans)
    a, m, n = f.matrix("a", a)
    rows, cols = (n, m) if trans else (m, n)
    x, y, ints = _x_and_y(f, x, y, offx, incx, offy, incy, cols, rows, ("cols", "rows"))
    return f.run([trans, m, n, *ints], _scalars(f, alpha, beta), [a, x, y])


def gbmv(f, m, n, kl, ku, alpha, a, x, incx=1, offx=0, beta=0.0, y=None, incy=1, offy=0, trans=0, overwrite_y=0):
    """``gemv`` for an ``m`` by ``n`` band matrix with ``kl`` diagonals under the main one and ``ku`` over it, which are
    the rows of ``a``."""
    trans = f.op("trans", trans)
    a, rows, cols = f.matrix("a", a)
    m, n, kl, ku = f.whole("m", m), f.whole("n", n), f.whole("kl", kl), f.whole("ku", ku)
    f.check(kl >= 0, "kl>=0", "kl", kl)
    f.check(ku >= 0, "ku>=0", "ku", ku)
    f.check(m >= ku + kl + 1, "m>=ku+kl+1", "m", m)
    f.check(n >= 0 and n == cols, "n>=0&&n==shape(a,1)", "n", n)
    # Without this, SciPy's functions do nothing and give ``y`` back.
    f.check(rows >= ku + kl + 1, "shape(a,0)>=ku+kl+1", "a")
    long, wide = (n, m) if trans else (m, n)
    x, y, ints = _x_and_y(f, x, y, offx, incx, offy, incy, wide, long)
    return f.run([trans, m, n, kl, ku, *ints], _scalars(f, alpha, beta), [a, x, y])


def symv(f, alpha, a, x, beta=0.0, y=None, offx=0, incx=1, offy=0, incy=1, lower=0, overwrite_y=0):
    """``alpha*a@x + beta*y`` for a symmetric matrix, of which one triangle is read."""
    lower = f.flag("lower", lower)
    a, n = _square(f, a)
    x, y, ints = _x_and_y(f, x, y, offx, incx, offy, incy, n)
    return f.run([lower, n, *ints], _scalars(f, alpha, beta), [a, x, y])


def hemv(f, alpha, a, x, beta=0.0, y=None, offx=0, incx=1, offy=0, incy=1, lower=0, overwrite_y=0):
    """``alpha*a@x + beta*y`` for a hermitian matrix, of which one triangle is read."""
    return symv(f, alpha, a, x, beta, y, offx, incx, offy, incy, lower)


def sbmv(f, k, alpha, a, x, incx=1, offx=0, beta=0.0, y=None, incy=1, offy=0, lower=0, overwrite_y=0):
    """``symv`` for a band matrix: the rows of ``a`` are the diagonal and ``k`` more of one triangle."""
    lower = f.flag("lower", lower)
    k, a, n = _band(f, k, a)
    x, y, ints = _x_and_y(f, x, y, offx, incx, offy, incy, n)
    return f.run([lower, n, k, *ints], _scalars(f, alpha, beta), [a, x, y])


def hbmv(f, k, alpha, a, x, incx=1, offx=0, beta=0.0, y=None, incy=1, offy=0, lower=0, overwrite_y=0):
    """``hemv`` for a band matrix: the rows of ``a`` are the diagonal and ``k`` more of one triangle."""
    return sbmv(f, k, alpha, a, x, incx, offx, beta, y, incy, offy, lower)


def spmv(f, n, alpha, ap, x, incx=1, offx=0, beta=0.0, y=None, incy=1, offy=0, lower=0, overwrite_y=0):
    """``symv`` for an ``n`` by ``n`` matrix, of which ``ap`` has the columns of one triangle."""
    lower = f.flag("lower", lower)
    n, ap = _packed(f, n, ap)
    x, y, ints = _x_and_y(f, x, y, offx, incx, offy, incy, n)
    return f.run([lower, n, *ints], _scalars(f, alpha, beta), [ap, x, y])


def hpmv(f, n, alpha, ap, x, incx=1, offx=0, beta=0.0, y=None, incy=1, offy=0, lower=0, overwrite_y=0):
    """``hemv`` for an ``n`` by ``n`` matrix, of which ``ap`` has the columns of one triangle."""
    return spmv(f, n, alpha, ap, x, incx, offx, beta, y, incy, offy, lower)


def _triangular(f, a, sizes, n, x, incx, offx, lower, trans, diag):
    lower, trans, diag = f.flag("lower", lower), f.whole("trans", trans, 0), f.flag("diag", diag)
    incx, offx = f.step("incx", incx), f.whole("offx", offx, 0)
    x = f.span("x", x, offx, incx, n, "incx", "offx")
    return f.run([lower, trans, diag, *sizes, offx, incx], [], [a, x])


def trmv(f, a, x, offx=0, incx=1, lower=0, trans=0, diag=0, overwrite_x=0):
    """``op(a)@x`` for a triangular matrix, with ones on the diagonal if ``diag``."""
    trans = f.op("trans", trans)
    a, n = _square(f, a)
    return _triangular(f, a, [n], n, x, incx, offx, lower, trans, diag)


def trsv(f, a, x, incx=1, offx=0, lower=0, trans=0, diag=0, overwrite_x=0):
    """The solution of ``op(a)@xout = x`` for a triangular matrix, with ones on the diagonal if ``diag``."""
    a, n = _square(f, a)
    return _triangular(f, a, [n], n, x, incx, offx, lower, trans, diag)


def tbmv(f, k, a, x, incx=1, offx=0, lower=0, trans=0, diag=0, overwrite_x=0):
    """``trmv`` for a band matrix: the rows of ``a`` are the diagonal and ``k`` more."""
    k, a, n = _band(f, k, a)
    return _triangular(f, a, [n, k], n, x, incx, offx, lower, trans, diag)


def tbsv(f, k, a, x, incx=1, offx=0, lower=0, trans=0, diag=0, overwrite_x=0):
    """``trsv`` for a band matrix: the rows of ``a`` are the diagonal and ``k`` more."""
    return tbmv(f, k, a, x, incx, offx, lower, trans, diag)


def tpmv(f, n, ap, x, incx=1, offx=0, lower=0, trans=0, diag=0, overwrite_x=0):
    """``trmv`` for an ``n`` by ``n`` matrix, of which ``ap`` has the columns of the triangle."""
    n, ap = _packed(f, n, ap)
    return _triangular(f, ap, [n], n, x, incx, offx, lower, trans, diag)


def tpsv(f, n, ap, x, incx=1, offx=0, lower=0, trans=0, diag=0, overwrite_x=0):
    """``trsv`` for an ``n`` by ``n`` matrix, of which ``ap`` has the columns of the triangle."""
    return tpmv(f, n, ap, x, incx, offx, lower, trans, diag)


def ger(f, alpha, x, y, incx=1, incy=1, a=None, overwrite_x=1, overwrite_y=1, overwrite_a=0):
    """``a + alpha*outer(x, y)``. The increments can be 1 or -1."""
    x, y = f.array("x", x), f.array("y", y)
    incx, incy = f.whole("incx", incx, 1), f.whole("incy", incy, 1)
    f.check(incx in (1, -1), "incx==1||incx==-1", "incx", incx)
    f.check(incy in (1, -1), "incy==1||incy==-1", "incy", incy)
    if a is not None:
        a, _, _ = f.matrix("a", a, x.size, y.size)
    return f.run([x.size, y.size, incx, incy], [f.number("alpha", alpha)], [x, y, a])


def gerc(f, alpha, x, y, incx=1, incy=1, a=None, overwrite_x=1, overwrite_y=1, overwrite_a=0):
    """``a + alpha*outer(x, conj(y))``. The increments can be 1 or -1."""
    return ger(f, alpha, x, y, incx, incy, a)


def _order(f, n, vectors):
    """The number of elements that all of the ``(name, array, offset, increment)`` have, or the ``n`` that is given."""
    longest = []
    for name, v, offset, step in vectors:
        f.check(0 <= offset < v.size, f"off{name} >= 0 && off{name} < len({name})", name)
        longest.append((v.size - 1 - offset) // abs(step) + 1)
    n = f.whole("n", n, min(longest))
    f.check(n >= 0, "n >= 0", "n", n)
    for (name, *_), most in zip(vectors, longest, strict=True):
        f.check(n <= most, f"n <= (len({name})-1-off{name})/abs(inc{name})+1", "n", n)
    return n


def syr(f, alpha, x, lower=0, incx=1, offx=0, n=None, a=None, overwrite_a=0):
    """``a + alpha*outer(x, x)`` in one triangle."""
    lower, x = f.flag("lower", lower), f.array("x", x)
    incx, offx = f.step("incx", incx), f.whole("offx", offx, 0)
    n = _order(f, n, [("x", x, offx, incx)])
    if a is not None:
        a, _, _ = f.matrix("a", a, n, n)
    return f.run([lower, n, offx, incx], [f.number("alpha", alpha)], [x, a])


def her(f, alpha, x, lower=0, incx=1, offx=0, n=None, a=None, overwrite_a=0):
    """``a + alpha*outer(x, conj(x))`` in one triangle, for a real ``alpha``."""
    return syr(f, alpha, x, lower, incx, offx, n, a)


def syr2(f, alpha, x, y, lower=0, incx=1, offx=0, incy=1, offy=0, n=None, a=None, overwrite_a=0):
    """``a + alpha*outer(x, y) + alpha*outer(y, x)`` in one triangle."""
    lower, x, y = f.flag("lower", lower), f.array("x", x), f.array("y", y)
    incx, incy = f.step("incx", incx), f.step("incy", incy)
    offx, offy = f.whole("offx", offx, 0), f.whole("offy", offy, 0)
    n = _order(f, n, [("x", x, offx, incx), ("y", y, offy, incy)])
    if a is not None:
        a, _, _ = f.matrix("a", a, n, n)
    return f.run([lower, n, offx, incx, offy, incy], [f.number("alpha", alpha)], [x, y, a])


def her2(f, alpha, x, y, lower=0, incx=1, offx=0, incy=1, offy=0, n=None, a=None, overwrite_a=0):
    """``a + alpha*outer(x, conj(y)) + conj(alpha)*outer(y, conj(x))`` in one triangle."""
    return syr2(f, alpha, x, y, lower, incx, offx, incy, offy, n, a)


def spr(f, n, alpha, x, ap, incx=1, offx=0, lower=0, overwrite_ap=0):
    """``syr`` for an ``n`` by ``n`` matrix, of which ``ap`` has the columns of one triangle."""
    lower = f.flag("lower", lower)
    n, ap = _packed(f, n, ap)
    incx, offx = f.step("incx", incx), f.whole("offx", offx, 0)
    x = f.span("x", x, offx, incx, n, "incx", "offx")
    return f.run([lower, n, offx, incx], [f.number("alpha", alpha)], [x, ap])


def hpr(f, n, alpha, x, ap, incx=1, offx=0, lower=0, overwrite_ap=0):
    """``her`` for an ``n`` by ``n`` matrix, of which ``ap`` has the columns of one triangle."""
    return spr(f, n, alpha, x, ap, incx, offx, lower)


def spr2(f, n, alpha, x, y, ap, incx=1, offx=0, incy=1, offy=0, lower=0, overwrite_ap=0):
    """``syr2`` for an ``n`` by ``n`` matrix, of which ``ap`` has the columns of one triangle."""
    lower = f.flag("lower", lower)
    n, ap = _packed(f, n, ap)
    incx, incy = f.step("incx", incx), f.step("incy", incy)
    offx, offy = f.whole("offx", offx, 0), f.whole("offy", offy, 0)
    x = f.span("x", x, offx, incx, n, "incx", "offx")
    y = f.span("y", f.array("y", y), offy, incy, n, "incy", "offy")
    return f.run([lower, n, offx, incx, offy, incy], [f.number("alpha", alpha)], [x, y, ap])


def hpr2(f, n, alpha, x, y, ap, incx=1, offx=0, incy=1, offy=0, lower=0, overwrite_ap=0):
    """``her2`` for an ``n`` by ``n`` matrix, of which ``ap`` has the columns of one triangle."""
    return spr2(f, n, alpha, x, y, ap, incx, offx, incy, offy, lower)


# -- matrices ---------------------------------------------------------------------------------------------------------


def gemm(f, alpha, a, b, beta=0.0, c=None, trans_a=0, trans_b=0, overwrite_c=0):
    """``alpha*op(a)@op(b) + beta*c``, where ``op`` is the transpose for 1 and the adjoint for 2."""
    trans_a, trans_b = f.op("trans_a", trans_a), f.op("trans_b", trans_b)
    a, m, k = f.matrix("a", a)
    b, inner, n = f.matrix("b", b)
    if trans_a:
        m, k = k, m
    if trans_b:
        inner, n = n, inner
    f.check(inner == k, "trans_b?kb==k:ldb==k", "n", n)
    if c is not None:
        c, _, _ = f.matrix("c", c, m, n)
    return f.run([trans_a, trans_b, m, n, k], _scalars(f, alpha, beta), [a, b, c])


def symm(f, alpha, a, b, beta=0.0, c=None, side=0, lower=0, overwrite_c=0):
    """``alpha*a@b + beta*c``, or with ``b@a`` if ``side``, for a symmetric ``a``, of which one triangle is read."""
    side, lower = f.flag("side", side), f.flag("lower", lower)
    a, order = _square(f, a)
    b, m, n = f.matrix("b", b)
    f.check((n if side else m) == order, "side? kb==lda : ka==ldb", "n", n)
    if c is not None:
        c, _, _ = f.matrix("c", c, m, n)
    return f.run([side, lower, m, n], _scalars(f, alpha, beta), [a, b, c])


def hemm(f, alpha, a, b, beta=0.0, c=None, side=0, lower=0, overwrite_c=0):
    """``alpha*a@b + beta*c``, or with ``b@a`` if ``side``, for a hermitian ``a``, of which one triangle is read."""
    return symm(f, alpha, a, b, beta, c, side, lower)


def _rank_k(f, alpha, a, b, beta, c, trans, lower, adjoint):
    trans, lower = f.op("trans", trans), f.flag("lower", lower)
    if f.typecode in "cz":
        # SciPy's functions do nothing for the other one, and give ``c`` back.
        f.check(trans != (1 if adjoint else 2), f"trans!={1 if adjoint else 2}", "trans", trans)
    a, rows, cols = f.matrix("a", a)
    n, k = (cols, rows) if trans else (rows, cols)
    arrays = [a]
    if b is not None:
        b, *shape = f.matrix("b", b)
        f.check(shape[0 if trans else 1] == k, "trans ? lda==ldb: ka==kb", "k", k)
        f.check(shape[1 if trans else 0] == n, "trans ? ka==kb: lda==ldb", "b")
        arrays.append(b)
    if c is not None:
        c, _, _ = f.matrix("c", c, n, n)
    return f.run([trans, lower, n, k], _scalars(f, alpha, beta), [*arrays, c])


def syrk(f, alpha, a, beta=0.0, c=None, trans=0, lower=0, overwrite_c=0):
    """``alpha*a@a.T + beta*c`` in one triangle, or with ``a.T@a`` if ``trans``."""
    return _rank_k(f, alpha, a, None, beta, c, trans, lower, False)


def herk(f, alpha, a, beta=0.0, c=None, trans=0, lower=0, overwrite_c=0):
    """``alpha*a@a^H + beta*c`` in one triangle, or with ``a^H@a`` if ``trans=2``, for real ``alpha`` and ``beta``."""
    return _rank_k(f, alpha, a, None, beta, c, trans, lower, True)


def syr2k(f, alpha, a, b, beta=0.0, c=None, trans=0, lower=0, overwrite_c=0):
    """``alpha*a@b.T + alpha*b@a.T + beta*c`` in one triangle, or with ``a.T@b`` and ``b.T@a`` if ``trans``."""
    return _rank_k(f, alpha, a, f.array("b", b), beta, c, trans, lower, False)


def her2k(f, alpha, a, b, beta=0.0, c=None, trans=0, lower=0, overwrite_c=0):
    """``alpha*a@b^H + conj(alpha)*b@a^H + beta*c`` in one triangle, or with ``a^H@b`` and ``b^H@a`` if ``trans=2``."""
    return _rank_k(f, alpha, a, f.array("b", b), beta, c, trans, lower, True)


def trmm(f, alpha, a, b, side=0, lower=0, trans_a=0, diag=0, overwrite_b=0):
    """``alpha*op(a)@b``, or ``alpha*b@op(a)`` if ``side``, for a triangular ``a``, with ones on its diagonal if ``diag``."""
    side, lower = f.flag("side", side), f.flag("lower", lower)
    trans_a, diag = f.op("trans_a", trans_a), f.flag("diag", diag)
    a, rows, cols = f.matrix("a", a)
    b, m, n = f.matrix("b", b)
    f.check((n if side else m) <= cols <= rows, "k>=(side?n:m) && k<=shape(a, 0)", "k", cols)
    return f.run([side, lower, trans_a, diag, m, n, rows, cols], [f.number("alpha", alpha)], [a, b])


def trsm(f, alpha, a, b, side=0, lower=0, trans_a=0, diag=0, overwrite_b=0):
    """The solution of ``op(a)@x = alpha*b``, or of ``x@op(a) = alpha*b`` if ``side``, for a triangular ``a``, with ones on
    its diagonal if ``diag``."""
    side, lower = f.flag("side", side), f.flag("lower", lower)
    trans_a, diag = f.op("trans_a", trans_a), f.flag("diag", diag)
    a, order = _square(f, a)
    b, m, n = f.matrix("b", b)
    f.check(order == (n if side else m), "shape(a,0)==(side?n:m)", "a")
    return f.run([side, lower, trans_a, diag, m, n, order, order], [f.number("alpha", alpha)], [a, b])
