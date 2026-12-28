"""The families of LAPACK: signatures, defaults and checks of SciPy. See ``_f2py.py`` for the first argument, ``f``.

Integers, letters and scalars go to the core in the order of the signature, arrays too. Sizes are those of the arrays.
"""

import numers as _nm

from ._blas_families import _two


def _levels(m, n):
    """How often ``min(m, n)`` can be halved until 25 are left."""
    return max(0, (min(m, n) // 26).bit_length())


def _chosen(select, w, extra):
    return _nm.asarray([bool(select(*x, *extra)) for x in zip(*(v.tolist() for v in w), strict=True)], dtype=bool)


def _reordered(select, w, extra, sdim, moved, n):
    """``sdim`` and ``info``, which tells if rounding has changed what ``select`` says."""
    chosen = _chosen(select, w, extra).tolist()
    if moved:
        return sum(chosen), n + 3
    return sum(chosen), 0 if all(chosen[:sdim]) and not any(chosen[sdim:]) else n + 2


def gbcon(f, kl, ku, ab, ipiv, anorm, norm="1", ldab=None):
    """``(rcond, info)``: the reciprocal condition number of a band matrix from the result of ``gbtrf``."""
    norm = f.letter("norm", norm, "1")
    kl = f.whole("kl", kl)
    f.check(kl >= 0, "kl>=0", "kl", kl)
    ku = f.whole("ku", ku)
    f.check(ku >= 0, "ku>=0", "ku", ku)
    ab, _, n = f.matrix("ab", ab)
    anorm = f.real("anorm", anorm)
    ldab = f.whole("ldab", ldab, 2 * kl + ku + 1)
    f.check(ldab >= (2 * kl + ku + 1), "ldab>=(2*kl+ku+1)", "ldab", ldab)
    ipiv = f.vector("ipiv", ipiv, n)[0]
    return f.run([kl, ku, norm], [anorm], [ab, ipiv])


def gbsv(f, kl, ku, ab, b, overwrite_ab=0, overwrite_b=0):
    """``(lub, piv, x, info)``: the solution of ``a@x = b`` for a band matrix, and its LU factorization."""
    kl = f.whole("kl", kl)
    ku = f.whole("ku", ku)
    ab, ab_rows, n = f.matrix("ab", ab, 1 + 2 * kl + ku)
    f.check(2 * kl + ku + 1 == ab_rows, "2*kl+ku+1==shape(ab,0)", "ab")
    b, b_rows, _ = f.matrix("b", b, n)
    f.check(n == b_rows, "shape(ab,1)==shape(b,0)", "b")
    return f.run([kl, ku], [], [ab, b])


def gbtrf(f, ab, kl, ku, m=None, n=None, ldab=None, overwrite_ab=0):
    """``(lu, ipiv, info)``: the LU factorization of a band matrix, under ``kl`` rows of room."""
    kl = f.whole("kl", kl)
    ku = f.whole("ku", ku)
    ab, ab_rows, ab_cols = f.matrix("ab", ab)
    m = f.whole("m", m, ab_cols)
    n = f.whole("n", n, ab_cols)
    ldab = f.whole("ldab", ldab, max(ab_rows, 1))
    f.check(ab_rows == ldab, "shape(ab,0)==ldab", "ldab", ldab)
    f.check(ab_cols == n, "shape(ab,1)==n", "ab")
    return f.run([kl, ku, m, n], [], [ab])


def gbtrs(f, ab, kl, ku, b, ipiv, trans=0, n=None, ldab=None, ldb=None, overwrite_b=0):
    """``(x, info)``: the solution of ``op(a)@x = b`` from the result of ``gbtrf``."""
    trans = f.whole("trans", trans, 0)
    kl = f.whole("kl", kl)
    ku = f.whole("ku", ku)
    ab, ab_rows, ab_cols = f.matrix("ab", ab)
    b, b_rows, _ = f.matrix("b", b)
    n = f.whole("n", n, ab_cols)
    ldab = f.whole("ldab", ldab, ab_rows)
    f.check(ab_rows == ldab, "shape(ab,0)==ldab", "ldab", ldab)
    ipiv = f.vector("ipiv", ipiv, n)[0]
    ldb = f.whole("ldb", ldb, b_rows)
    f.check(b_rows == ldb, "shape(b,0)==ldb", "ldb", ldb)
    f.check(ab_cols == n, "shape(ab,1)==n", "ab")
    return f.run([kl, ku, trans, n], [], [ab, b, ipiv])


def gebal(f, a, scale=0, permute=0, overwrite_a=0):
    """``(ba, lo, hi, pivscale, info)``: a matrix balanced by permutations and powers of 2."""
    permute = f.whole("permute", permute, 0)
    scale = f.whole("scale", scale, 0)
    a, m, n = f.matrix("a", a)
    f.check(m >= n, "m>=n", "m", m)
    return f.run([scale, permute], [], [a])


def gecon(f, a, anorm, norm="1"):
    """``(rcond, info)``: the reciprocal condition number from the result of ``getrf``."""
    norm = f.letter("norm", norm, "1")
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    anorm = f.real("anorm", anorm)
    return f.run([norm], [anorm], [a])


def geequ(f, a):
    """``(r, c, rowcnd, colcnd, amax, info)``: scales for rows and columns that make their largest elements 1."""
    a = f.matrix("a", a)[0]
    return f.run([], [], [a])


def geequb(f, a):
    """``geequ`` with powers of 2."""
    a = f.matrix("a", a)[0]
    return f.run([], [], [a])


def gees(f, select, a, compute_v=1, sort_t=0, lwork=None, select_extra_args=(), overwrite_a=0):
    """The Schur form ``t``, ``sdim``, the eigenvalues, ``vs``, ``work`` and ``info``. With ``sort_t``, those eigenvalues come
    first for which ``select`` is true. It takes the real and the imaginary part, or a complex number."""
    compute_v, sort_t = f.flag("compute_v", compute_v, 1), f.flag("sort_t", sort_t)
    a, rows, n = f.matrix("a", a)
    f.check(rows == n, "shape(a,0)==shape(a,1)", "a")
    lwork = f.whole("lwork", lwork, max(3 * n, 1))
    f.check(lwork == -1 or lwork >= max(1, 2 * n), "(lwork==-1)||(lwork>=MAX(1,2*n))", "lwork", lwork)
    size = (lwork, 34 * n)
    count = 7 if f.is_real else 6
    if lwork == -1:
        return f.run([], [], [], (*size, count - 2, count))
    t, *w, vs, info = f.run([compute_v], [], [a])
    sdim = 0
    if sort_t and info == 0:
        chosen = _chosen(select, w, select_extra_args)
        t, vs, *w, sdim, _, _, moved = f.core("trsen", [ord("n"), compute_v], [], [chosen, t, vs if compute_v else t])
        if not compute_v:
            vs = _nm.zeros((1, n), dtype=f.dtype, order="F")
        sdim, info = _reordered(select, w, select_extra_args, sdim, moved, n)
    return (t, sdim, *w, vs, f.work(*size), info)


def geev(f, a, compute_vl=1, compute_vr=1, lwork=None, overwrite_a=0):
    """The eigenvalues, ``vl``, ``vr`` and ``info``: left and right eigenvectors of norm 1."""
    compute_vl = f.flag("compute_vl", compute_vl, 1)
    compute_vr = f.flag("compute_vr", compute_vr, 1)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    if f.is_real:
        lwork = f.whole("lwork", lwork, max(4 * n, 1))
        f.check(lwork >= (4 * n if (compute_vl or compute_vr) else 3 * n),
                "lwork>=((compute_vl||compute_vr)?4*n:3*n)", "lwork", lwork)
    else:
        lwork = f.whole("lwork", lwork, max(2 * n, 1))
        f.check(lwork >= 2 * n, "lwork>=2*n", "lwork", lwork)
    return f.run([compute_vl, compute_vr], [], [a])


def geev_lwork(f, n, compute_vl=1, compute_vr=1):
    """The sizes of the work arrays of ``geev``, and ``info``."""
    compute_vl = f.flag("compute_vl", compute_vl, 1)
    compute_vr = f.flag("compute_vr", compute_vr, 1)
    n = f.whole("n", n)
    return f.sizes(work=34 * n)


def gehrd(f, a, lo=0, hi=None, lwork=None, overwrite_a=0):
    """``(ht, tau, info)``: the Hessenberg form, and under it the reflectors that lead to it."""
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    lo = f.whole("lo", lo, 0)
    hi = f.whole("hi", hi, n - 1)
    lwork = f.whole("lwork", lwork, max(n, 1))
    f.check(lwork >= max(n, 1), "lwork>=MAX(n,1)", "lwork", lwork)
    return f.run([lo, hi], [], [a])


def gehrd_lwork(f, n, lo=0, hi=None):
    """The sizes of the work arrays of ``gehrd``, and ``info``."""
    n = f.whole("n", n)
    lo = f.whole("lo", lo, 0)
    hi = f.whole("hi", hi, n - 1)
    return f.sizes(work=32 * n + 4160)


def gejsv(f, a, joba=4, jobu=0, jobv=0, jobr=1, jobt=0, jobp=1, lwork=None, overwrite_a=0):
    """``(sva, u, v, workout, iworkout, info)``: the singular value decomposition by Jacobi rotations."""
    joba = f.whole("joba", joba, 4)
    f.check((0 <= joba < 6), "(0<=joba)&&(joba<6)", "joba", joba)
    jobu = f.whole("jobu", jobu, 0)
    f.check((0 <= jobu < 4), "(0<=jobu)&&(jobu<4)", "jobu", jobu)
    jobr = f.flag("jobr", jobr, 1)
    jobt = f.flag("jobt", jobt)
    jobp = f.flag("jobp", jobp, 1)
    a, m, n = f.matrix("a", a)
    jobv = f.whole("jobv", jobv, 0)
    f.check((0 <= jobv) and (jobv < 4) and ((jobv < 1) or (1 < jobv) or ((jobv == 1) and (jobu < 2))),
            "(0<=jobv)&&(jobv<4)&&((jobv<1)||(1<jobv)||((jobv==1)&&(jobu<2)))", "jobv", jobv)
    f.check(m >= n, "m>=n", "m", m)
    lwork = f.whole("lwork", lwork, max(6 * n + 2 * n * n, max(2 * m + n, max(4 * n + n * n, max(2 * n + n * n + 6,
                    7)))))
    f.check(lwork >= 7, "lwork>=7", "lwork", lwork)
    return f.run([joba, jobu, jobv, jobr, jobt, jobp], [], [a])


def gels(f, a, b, trans="N", lwork=None, overwrite_a=0, overwrite_b=0):
    """``(lqr, x, info)``: least squares or least norm solutions for a matrix of full rank."""
    a, m, n = f.matrix("a", a)
    trans = f.letter("trans", trans, "n")
    f.check(trans in ("n", f.adjoint), f"trans=='N'||trans=='{f.adjoint.upper()}'", "trans", trans)
    b, b_rows, nrhs = f.matrix("b", b, max(m, n))
    f.check(b_rows == max(m, n), "shape(b,0)==MAX(m,n)", "b")
    lwork = f.whole("lwork", lwork, max(min(m, n) + max(min(m, n), nrhs), 1))
    f.check(lwork >= 1 or lwork == -1, "lwork>=1||lwork==-1", "lwork", lwork)
    return f.run([trans], [], [a, b])


def gels_lwork(f, m, n, nrhs, trans="N"):
    """The sizes of the work arrays of ``gels``, and ``info``."""
    m = f.whole("m", m)
    f.check(m >= 0, "m>=0", "m", m)
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    nrhs = f.whole("nrhs", nrhs)
    f.check(nrhs >= 0, "nrhs>=0", "nrhs", nrhs)
    trans = f.letter("trans", trans, "n")
    f.check(trans in ("n", f.adjoint), f"trans=='N'||trans=='{f.adjoint.upper()}'", "trans", trans)
    return f.sizes(work=min(m, n) + 32 * max(m, n, nrhs))


def gelsd(f, a, b, lwork, size_iwork, cond=-1.0, overwrite_a=0, overwrite_b=0):
    """``(x, s, rank, info)``: least squares solutions of least norm by the singular values."""
    a, m, n = f.matrix("a", a)
    cond = f.real("cond", cond, -1.0)
    lwork = f.whole("lwork", lwork)
    f.check(lwork >= 1, "lwork>=1", "lwork", lwork)
    maxmn = max(m, n)
    b, b_rows, _ = f.matrix("b", b, maxmn)
    f.check(maxmn == b_rows, "maxmn==shape(b,0)", "b")
    return f.run([], [cond], [a, b])


def gelsd_complex(f, a, b, lwork, size_rwork, size_iwork, cond=-1.0, overwrite_a=0, overwrite_b=0):
    """``(x, s, rank, info)``: least squares solutions of least norm by the singular values."""
    a, m, n = f.matrix("a", a)
    cond = f.real("cond", cond, -1.0)
    lwork = f.whole("lwork", lwork)
    f.check(lwork >= 1 or lwork == -1, "lwork>=1||lwork==-1", "lwork", lwork)
    maxmn = max(m, n)
    b, b_rows, _ = f.matrix("b", b, maxmn)
    f.check(maxmn == b_rows, "maxmn==shape(b,0)", "b")
    return f.run([], [cond], [a, b])


def gelsd_lwork(f, m, n, nrhs, cond=-1.0, lwork=-1):
    """The sizes of the work arrays of ``gelsd``, and ``info``."""
    m = f.whole("m", m)
    n = f.whole("n", n)
    nrhs = f.whole("nrhs", nrhs)
    cond = f.real("cond", cond, -1.0)
    if f.is_real:
        return f.sizes(work=12 * min(m, n) + 50 * min(m, n) + 8 * min(m, n) * _levels(m, n) + min(m, n) * nrhs + 676 +
                       32 * max(m, n, nrhs), iwork=3 * min(m, n) * _levels(m, n) + 11 * min(m, n))
    return f.sizes(work=2 * min(m, n) + 32 * max(m, n, nrhs) + min(m, n) * nrhs, rwork=60 * min(m, n) + 8 * min(m, n)
                   * _levels(m, n) + 75 * nrhs + max(676, min(m, n) * (1 + nrhs) + 2 * nrhs), iwork=3 * min(m, n) *
                   _levels(m, n) + 11 * min(m, n))


def gelss(f, a, b, cond=-1.0, lwork=None, overwrite_a=0, overwrite_b=0):
    """``(v, x, s, rank, work, info)``: least squares solutions of least norm by the singular values."""
    a, m, n = f.matrix("a", a)
    cond = f.real("cond", cond, -1.0)
    minmn = min(m, n)
    maxmn = max(m, n)
    b, b_rows, nrhs = f.matrix("b", b, maxmn)
    f.check(maxmn == b_rows, "maxmn==shape(b,0)", "b")
    if f.is_real:
        lwork = f.whole("lwork", lwork, max(3 * minmn + max(2 * minmn, max(maxmn, nrhs)), 1))
    else:
        lwork = f.whole("lwork", lwork, max(2 * minmn + max(maxmn, nrhs), 1))
    f.check(lwork >= 1 or lwork == -1, "lwork>=1||lwork==-1", "lwork", lwork)
    return f.run([], [cond], [a, b], (lwork, 3 * min(m, n) + 32 * max(m, n, nrhs), 4, 6))


def gelss_lwork(f, m, n, nrhs, cond=-1.0, lwork=-1):
    """The sizes of the work arrays of ``gelss``, and ``info``."""
    m = f.whole("m", m)
    n = f.whole("n", n)
    nrhs = f.whole("nrhs", nrhs)
    cond = f.real("cond", cond, -1.0)
    return f.sizes(work=3 * min(m, n) + 32 * max(m, n, nrhs))


def gelsy(f, a, b, jptv, cond, lwork, overwrite_a=0, overwrite_b=0):
    """``(v, x, j, rank, info)``: least squares solutions of least norm by a complete orthogonal factorization."""
    a, m, n = f.matrix("a", a)
    cond = f.real("cond", cond)
    maxmn = max(m, n)
    minmn = min(m, n)
    b, b_rows, nrhs = f.matrix("b", b, maxmn)
    f.check(maxmn == b_rows, "maxmn==shape(b,0)", "b")
    jptv = f.vector("jptv", jptv, n)[0]
    lwork = f.whole("lwork", lwork)
    if f.is_real:
        f.check(lwork >= max(minmn + 3 * n + 1, 2 * minmn + nrhs), "lwork>=MAX(minmn+3*n+1,2*minmn+nrhs)", "lwork",
                lwork)
    else:
        f.check(lwork >= minmn + max(max(2 * minmn, n + 1), minmn + nrhs),
                "lwork>=minmn+MAX(MAX(2*minmn,n+1),minmn+nrhs)", "lwork", lwork)
    return f.run([], [cond], [a, b, jptv])


def gelsy_lwork(f, m, n, nrhs, cond, lwork=-1):
    """The sizes of the work arrays of ``gelsy``, and ``info``."""
    m = f.whole("m", m)
    n = f.whole("n", n)
    nrhs = f.whole("nrhs", nrhs)
    cond = f.real("cond", cond)
    return f.sizes(work=2 * min(m, n) + 32 * max(n + 1, nrhs))


def gemqrt(f, v, t, c, side="L", trans="N", overwrite_c=0):
    """``(c, info)``: a matrix multiplied by the unitary matrix of ``geqrt``."""
    side = f.letter("side", side, "l")
    f.check(side in ("l", "r"), "side=='L'||side=='R'", "side", side)
    c, m, n = f.matrix("c", c)
    v, _, k = f.matrix("v", v, m if side == "l" else n)
    trans = f.letter("trans", trans, "n")
    f.check(trans in ("n", f.adjoint), f"trans=='N'||trans=='{f.adjoint.upper()}'", "trans", trans)
    f.check((m if side == "l" else n) >= k >= 0, "(side=='L'?m:n)>=k&&k>=0", "k", k)
    t, nb, _ = f.matrix("t", t, None, k)
    f.check(k >= nb >= 1, "k>=nb&&nb>=1", "nb", nb)
    return f.run([side, trans], [], [v, t, c])


def geqp3(f, a, lwork=None, overwrite_a=0):
    """``(qr, jpvt, tau, work, info)``: the QR factorization with column pivoting."""
    a, _, n = f.matrix("a", a)
    lwork = f.whole("lwork", lwork, max(3 * (n + 1), 1))
    f.check(lwork >= n or lwork == -1, "lwork>=n||lwork==-1", "lwork", lwork)
    return f.run([], [], [a], (lwork, 2 * n + 32 * (n + 1), 3, 5))


def geqrf(f, a, lwork=None, overwrite_a=0):
    """``(qr, tau, work, info)``: the QR factorization, with reflectors under R."""
    a, _, n = f.matrix("a", a)
    lwork = f.whole("lwork", lwork, max(3 * n, 1))
    f.check(lwork >= n or lwork == -1, "lwork>=n||lwork==-1", "lwork", lwork)
    return f.run([], [], [a], (lwork, 32 * n, 2, 4))


def geqrf_lwork(f, m, n):
    """The sizes of the work arrays of ``geqrf``, and ``info``."""
    m = f.whole("m", m)
    f.check(m > 0, "m>0", "m", m)
    n = f.whole("n", n)
    f.check(n > 0, "n>0", "n", n)
    return f.sizes(work=32 * n)


def geqrfp(f, a, lwork=None, overwrite_a=0):
    """``(qr, tau, info)``: ``geqrf`` with no negative number on the diagonal of R."""
    a, m, n = f.matrix("a", a)
    f.check(m > 0, "m>0", "m", m)
    f.check(n > 0, "n>0", "n", n)
    lwork = f.whole("lwork", lwork, max(1, n))
    f.check(lwork >= n or lwork == -1, "lwork>=n||lwork==-1", "lwork", lwork)
    return f.run([], [], [a])


def geqrfp_lwork(f, m, n):
    """The sizes of the work arrays of ``geqrfp``, and ``info``."""
    m = f.whole("m", m)
    f.check(m > 0, "m>0", "m", m)
    n = f.whole("n", n)
    f.check(n > 0, "n>0", "n", n)
    return f.sizes(work=32 * n)


def geqrt(f, nb, a, overwrite_a=0):
    """``(a, t, info)``: ``geqrf`` with the triangular factors of blocks of ``nb`` reflectors."""
    a, m, n = f.matrix("a", a)
    nb = f.whole("nb", nb)
    f.check(min(m, n) >= nb >= 1, "MIN(m,n)>=nb&&nb>=1", "nb", nb)
    return f.run([nb], [], [a])


def gerqf(f, a, lwork=None, overwrite_a=0):
    """``(qr, tau, work, info)``: the RQ factorization."""
    a, m, _ = f.matrix("a", a)
    lwork = f.whole("lwork", lwork, max(3 * m, 1))
    f.check(lwork >= m or lwork == -1, "lwork>=m||lwork==-1", "lwork", lwork)
    return f.run([], [], [a], (lwork, 32 * m, 2, 4))


def gesc2(f, lu, rhs, ipiv, jpiv, overwrite_rhs=0):
    """``(x, scale)``: the solution of ``a@x = scale*rhs`` from the result of ``getc2``."""
    lu, n, lu_cols = f.matrix("lu", lu)
    f.check(n == lu_cols, "shape(lu,0)==shape(lu,1)", "lu")
    rhs, rhs_size = f.vector("rhs", rhs, n)
    f.check(n == rhs_size, "shape(lu,0)==len(rhs)", "rhs")
    ipiv = f.vector("ipiv", ipiv, n)[0]
    jpiv = f.vector("jpiv", jpiv, n)[0]
    return f.run([], [], [lu, rhs, ipiv, jpiv])


def gesdd(f, a, compute_uv=1, full_matrices=1, lwork=None, overwrite_a=0):
    """``(u, s, vt, info)``: the singular value decomposition."""
    compute_uv = f.flag("compute_uv", compute_uv, 1)
    full_matrices = f.flag("full_matrices", full_matrices, 1)
    a, m, n = f.matrix("a", a)
    minmn = min(m, n)
    if f.is_real:
        lwork = f.whole("lwork", lwork, max(((4 * minmn * minmn + max(m, n) + 9 * minmn if compute_uv else max(14 *
                        minmn + 4, 10 * minmn + 2 + 25 * (25 + 8)) + max(m, n))), 1))
    else:
        lwork = f.whole("lwork", lwork, max(((2 * minmn * minmn + max(m, n) + 2 * minmn if compute_uv else 2 * minmn +
                        max(m, n))), 1))
    return f.run([compute_uv, full_matrices], [], [a])


def gesdd_lwork(f, m, n, compute_uv=1, full_matrices=1):
    """The sizes of the work arrays of ``gesdd``, and ``info``."""
    compute_uv = f.flag("compute_uv", compute_uv, 1)
    full_matrices = f.flag("full_matrices", full_matrices, 1)
    m = f.whole("m", m)
    n = f.whole("n", n)
    return f.sizes(work=(3 * min(m, n) + 7) * min(m, n) + 32 * max(m, n) if max(m, n) > 11 * min(m, n) // 6 else 3 *
                   min(m, n) ** 2 + 7 * min(m, n) + max(m, n) - min(m, n))


def gesv(f, a, b, overwrite_a=0, overwrite_b=0):
    """``(lu, piv, x, info)``: the solution of ``a@x = b``, and the LU factorization of ``a``."""
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    b, b_rows, _ = f.matrix("b", b, n)
    f.check(n == b_rows, "shape(a,0)==shape(b,0)", "b")
    return f.run([], [], [a, b])


def gesvd(f, a, compute_uv=1, full_matrices=1, lwork=None, overwrite_a=0):
    """``(u, s, vt, info)``: the singular value decomposition."""
    compute_uv = f.flag("compute_uv", compute_uv, 1)
    full_matrices = f.flag("full_matrices", full_matrices, 1)
    a, m, n = f.matrix("a", a)
    minmn = min(m, n)
    if f.is_real:
        lwork = f.whole("lwork", lwork, max(max(3 * minmn + max(m, n), 5 * minmn), 1))
    else:
        lwork = f.whole("lwork", lwork, max(2 * minmn + max(m, n), 1))
    return f.run([compute_uv, full_matrices], [], [a])


def gesvd_lwork(f, m, n, compute_uv=1, full_matrices=1):
    """The sizes of the work arrays of ``gesvd``, and ``info``."""
    compute_uv = f.flag("compute_uv", compute_uv, 1)
    full_matrices = f.flag("full_matrices", full_matrices, 1)
    m = f.whole("m", m)
    n = f.whole("n", n)
    return f.sizes(work=5 * min(m, n) + 32 * (m + n))


def gesvx(f, a, b, fact="E", trans="N", af=None, ipiv=None, equed="B", r=None, c=None, overwrite_a=0, overwrite_b=0):
    """``gesv`` with equilibration, condition number and error bounds."""
    fact = f.letter("fact", fact, "e")
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    af = f.maybe("af", af, n, n)
    ipiv = f.maybe("ipiv", ipiv, n)
    r = f.maybe("r", r, n)
    c = f.maybe("c", c, n)
    b = f.matrix("b", b, n)[0]
    trans = f.letter("trans", trans, "n")
    equed = f.letter("equed", equed, "b")
    results = f.run([fact, trans, equed], [], [a, b, af, ipiv, r, c])
    return *results[:3], bytes([results[3]]), *results[4:]


def getc2(f, a, overwrite_a=0):
    """``(lu, ipiv, jpiv, info)``: the LU factorization with complete pivoting."""
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    return f.run([], [], [a])


def getrf(f, a, overwrite_a=0):
    """``(lu, piv, info)``: the LU factorization with row interchanges."""
    a = f.matrix("a", a)[0]
    return f.run([], [], [a])


def getri(f, lu, piv, lwork=None, overwrite_lu=0):
    """``(inv_a, info)``: the inverse from the result of ``getrf``."""
    lu, n, lu_cols = f.matrix("lu", lu)
    f.check(n == lu_cols, "shape(lu,0)==shape(lu,1)", "lu")
    piv = f.vector("piv", piv, n)[0]
    lwork = f.whole("lwork", lwork, max(3 * n, 1))
    f.check(lwork >= n, "lwork>=n", "lwork", lwork)
    return f.run([], [], [lu, piv])


def getri_lwork(f, n):
    """The sizes of the work arrays of ``getri``, and ``info``."""
    n = f.whole("n", n)
    return f.sizes(work=32 * n)


def getrs(f, lu, piv, b, trans=0, overwrite_b=0):
    """``(x, info)``: the solution of ``op(a)@x = b`` from the result of ``getrf``."""
    trans = f.whole("trans", trans, 0)
    f.check(trans >= 0 and trans <= 2, "trans>=0&&trans<=2", "trans", trans)
    lu, n, lu_cols = f.matrix("lu", lu)
    f.check(n == lu_cols, "shape(lu,0)==shape(lu,1)", "lu")
    piv = f.vector("piv", piv, n)[0]
    b, b_rows, _ = f.matrix("b", b, n)
    f.check(n == b_rows, "shape(lu,0)==shape(b,0)", "b")
    return f.run([trans], [], [lu, piv, b])


def gges(f, select, a, b, jobvsl=1, jobvsr=1, sort_t=0, ldvsl=None, ldvsr=None, lwork=None, select_extra_args=(),
         overwrite_a=0, overwrite_b=0):
    """The Schur form ``a``, ``b`` of a pencil, ``sdim``, the eigenvalues, ``vsl``, ``vsr``, ``work`` and ``info``. With
    ``sort_t``, those eigenvalues come first for which ``select`` is true. It takes ``alpha`` and ``beta``."""
    jobvsl, jobvsr = f.flag("jobvsl", jobvsl, 1), f.flag("jobvsr", jobvsr, 1)
    sort_t = f.flag("sort_t", sort_t)
    a, rows, n = f.matrix("a", a)
    f.check(rows == n, "shape(a,0)==shape(a,1)", "a")
    b = f.matrix("b", b, n, n)[0]
    least = max(1, 8 * n, 6 * n + 16) if f.is_real else max(1, 2 * n)
    lwork = f.whole("lwork", lwork, max(8 * n + 16, 1) if f.is_real else least)
    f.check(lwork == -1 or lwork >= least, "lwork>=MAX(1,MAX(8*n,6*n+16))||lwork==-1", "lwork", lwork)
    size = (lwork, 40 * n + 16)
    count = 10 if f.is_real else 9
    if lwork == -1:
        return f.run([], [], [], (*size, count - 2, count))
    s, t, *w, vsl, vsr, info = f.run([jobvsl, jobvsr], [], [a, b])
    sdim = 0
    if sort_t and info == 0:
        chosen = _chosen(select, w, select_extra_args)
        q, z = vsl if jobvsl else s, vsr if jobvsr else s
        s, t, *w, q, z, sdim, _, _, _, moved = f.core("tgsen", [0, jobvsl, jobvsr], [], [chosen, s, t, q, z])
        vsl, vsr = q if jobvsl else vsl, z if jobvsr else vsr
        sdim, info = _reordered(select, w, select_extra_args, sdim, moved, n)
    return (s, t, sdim, *w, vsl, vsr, f.work(*size), info)


def ggev(f, a, b, compute_vl=1, compute_vr=1, lwork=None, overwrite_a=0, overwrite_b=0):
    """The eigenvalues of a pencil as ``alpha/beta``, ``vl``, ``vr``, ``work`` and ``info``."""
    compute_vl = f.flag("compute_vl", compute_vl, 1)
    compute_vr = f.flag("compute_vr", compute_vr, 1)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    b, b_rows, b_cols = f.matrix("b", b, n, n)
    f.check(b_rows == b_cols, "shape(b,0)==shape(b,1)", "b")
    if f.is_real:
        lwork = f.whole("lwork", lwork, max(8 * n, 1))
        f.check((lwork == -1) or (lwork >= max(1, 8 * n)), "(lwork==-1)||(lwork>=MAX(1,8*n))", "lwork", lwork)
    else:
        lwork = f.whole("lwork", lwork, max(2 * n, 1))
        f.check((lwork == -1) or (lwork >= max(1, 2 * n)), "(lwork==-1)||(lwork>=MAX(1,2*n))", "lwork", lwork)
    if f.is_real:
        return f.run([compute_vl, compute_vr], [], [a, b], (lwork, 40 * n, 5, 7))
    return f.run([compute_vl, compute_vr], [], [a, b], (lwork, 40 * n, 4, 6))


def gglse(f, a, b, c, d, lwork=None, overwrite_a=0, overwrite_b=0, overwrite_c=0, overwrite_d=0):
    """``(t, r, res, x, info)``: the least squares solution of ``a@x = c`` with ``b@x = d``."""
    a, m, n = f.matrix("a", a)
    f.check(m >= 0, "m>=0", "m", m)
    f.check(n >= 0, "n>=0", "n", n)
    b, p, _ = f.matrix("b", b, None, n)
    f.check((p >= n - m) and (p >= 0), "(p>=n-m)&&(p>=0)", "p", p)
    c = f.vector("c", c, m)[0]
    d = f.vector("d", d, p)[0]
    lwork = f.whole("lwork", lwork, max(m + n + p, 1))
    f.check((lwork == -1) or (lwork >= 1), "(lwork==-1)||(lwork>=1)", "lwork", lwork)
    return f.run([], [], [a, b, c, d])


def gglse_lwork(f, m, n, p):
    """The sizes of the work arrays of ``gglse``, and ``info``."""
    m = f.whole("m", m)
    f.check(m >= 0, "m>=0", "m", m)
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    p = f.whole("p", p)
    f.check((p >= n - m) and (p >= 0) and p <= n, "(p>=n-m)&&(p>=0)&&p<=n", "p", p)
    return f.sizes(work=p + min(m, n) + 32 * max(m, n))


def gtcon(f, dl, d, du, du2, ipiv, anorm, norm="1"):
    """``(rcond, info)``: the reciprocal condition number from the result of ``gttrf``."""
    norm = f.letter("norm", norm, "1")
    d, d_size = f.vector("d", d)
    anorm = f.real("anorm", anorm)
    n = max(3, d_size)
    dl = f.vector("dl", dl, n - 1)[0]
    du = f.vector("du", du, n - 1)[0]
    du2 = f.vector("du2", du2, n - 2)[0]
    ipiv = f.vector("ipiv", ipiv, n)[0]
    f.check(d_size == n, "shape(d,0)==n", "d")
    return f.run([norm], [anorm], [dl, d, du, du2, ipiv])


def gtsv(f, dl, d, du, b, overwrite_dl=0, overwrite_d=0, overwrite_du=0, overwrite_b=0):
    """``(du2, d, du, x, info)``: the solution for a tridiagonal matrix."""
    d, n = f.vector("d", d)
    dl = f.vector("dl", dl, n - 1)[0]
    du = f.vector("du", du, n - 1)[0]
    b, b_rows, _ = f.matrix("b", b, n)
    f.check(b_rows == n, "shape(b,0)==n", "b")
    return f.run([], [], [dl, d, du, b])


def gtsvx(f, dl, d, du, b, fact="N", trans="N", dlf=None, df=None, duf=None, du2=None, ipiv=None):
    """``gtsv`` with condition number and error bounds."""
    d, n = f.vector("d", d)
    b, b_rows, _ = f.matrix("b", b)
    dl = f.vector("dl", dl, max(0, n - 1))[0]
    du = f.vector("du", du, max(0, n - 1))[0]
    dlf = f.maybe("dlf", dlf, max(0, n - 1))
    df = f.maybe("df", df, n)
    duf = f.maybe("duf", duf, max(0, n - 1))
    du2 = f.maybe("du2", du2, max(0, n - 2))
    ipiv = f.maybe("ipiv", ipiv, n)
    ldb = max(1, b_rows)
    f.check(ldb >= n, "ldb>=n", "ldb", ldb)
    fact = f.letter("fact", fact, "n")
    f.check(fact in ("f", "n"), "fact=='F'||fact=='N'", "fact", fact)
    trans = f.letter("trans", trans, "n")
    f.check(trans in ("n", "c", "t"), "trans=='N'||trans=='C'||trans=='T'", "trans", trans)
    return f.run([fact, trans], [], [dl, d, du, b, dlf, df, duf, du2, ipiv])


def gttrf(f, dl, d, du, overwrite_dl=0, overwrite_d=0, overwrite_du=0):
    """``(dl, d, du, du2, ipiv, info)``: the LU factorization of a tridiagonal matrix."""
    d, d_size = f.vector("d", d)
    n = max(3, d_size)
    dl = f.vector("dl", dl, n - 1)[0]
    du = f.vector("du", du, n - 1)[0]
    f.check(d_size == n, "shape(d,0)==n", "d")
    return f.run([], [], [dl, d, du])


def gttrs(f, dl, d, du, du2, ipiv, b, trans="N", overwrite_b=0):
    """``(x, info)``: the solution of ``op(a)@x = b`` from the result of ``gttrf``."""
    d, d_size = f.vector("d", d)
    n = max(3, d_size)
    ldb = max(1, n)
    dl = f.vector("dl", dl, n - 1)[0]
    du = f.vector("du", du, n - 1)[0]
    du2 = f.vector("du2", du2, n - 2)[0]
    ipiv = f.vector("ipiv", ipiv, n)[0]
    b, _, b_cols = f.matrix("b", b, ldb)
    trans = f.letter("trans", trans, "n")
    f.check(trans in ("n", "t", "c"), "trans=='N'||trans=='T'||trans=='C'", "trans", trans)
    nrhs = max(1, b_cols)
    f.check(d_size == n, "shape(d,0)==n", "d")
    f.check(b_cols == nrhs, "shape(b,1)==nrhs", "b")
    return f.run([trans], [], [dl, d, du, du2, ipiv, b])


def hbevd(f, ab, compute_v=1, lower=0, ldab=None, lrwork=None, liwork=None, overwrite_ab=0):
    """``(w, z, info)``: eigenvalues and vectors of a band matrix."""
    ab, ab_rows, n = f.matrix("ab", ab)
    compute_v = f.flag("compute_v", compute_v, 1)
    lower = f.flag("lower", lower)
    ldab = f.whole("ldab", ldab, ab_rows)
    f.check(ab_rows == ldab, "shape(ab,0)==ldab", "ldab", ldab)
    f.check(n > 0, "n>0", "n", n)
    return f.run([compute_v, lower], [], [ab])


def hbevx(f, ab, vl, vu, il, iu, ldab=None, compute_v=1, range=0, lower=0, abstol=0.0, mmax=None, overwrite_ab=0):
    """``(w, z, m, ifail, info)``: some or all eigenvalues and vectors of a band matrix."""
    compute_v = f.flag("compute_v", compute_v, 1)
    lower = f.flag("lower", lower)
    range = f.whole("range", range, 0)
    f.check(range in (2, 1, 0), "range==2||range==1||range==0", "range", range)
    ab, ab_rows, n = f.matrix("ab", ab)
    vl = f.real("vl", vl)
    vu = f.real("vu", vu)
    abstol = f.real("abstol", abstol, 0.0)
    ldab = f.whole("ldab", ldab, ab_rows)
    f.check(ab_rows == ldab, "shape(ab,0)==ldab", "ldab", ldab)
    il = f.whole("il", il)
    f.check(il >= 1 and il <= n, "(il>=1&&il<=n)", "il", il)
    iu = f.whole("iu", iu)
    f.check(iu >= 1 and iu <= n and iu >= il, "(iu>=1&&iu<=n&&iu>=il)", "iu", iu)
    mmax = f.whole("mmax", mmax, ((iu - il + 1) if range == 2 else n) if compute_v else 1)
    return f.run([il, iu, compute_v, range, lower], [vl, vu, abstol], [ab])


def hecon(f, a, ipiv, anorm, lower=0):
    """``(rcond, info)``: the reciprocal condition number from the result of ``hetrf``."""
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    anorm = f.real("anorm", anorm)
    ipiv = f.vector("ipiv", ipiv, n)[0]
    return f.run([lower], [anorm], [a, ipiv])


def heequb(f, a, lower=0):
    """``(s, scond, amax, info)``: powers of 2 that scale a hermitian matrix."""
    lower = f.flag("lower", lower)
    a, a_rows, n = f.matrix("a", a)
    f.check(a_rows == n, "shape(a,0)==shape(a,1)", "a")
    return f.run([lower], [], [a])


def heev(f, a, compute_v=1, lower=0, lwork=None, overwrite_a=0):
    """``(w, v, info)``: eigenvalues and vectors of a hermitian matrix."""
    compute_v = f.flag("compute_v", compute_v, 1)
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    lwork = f.whole("lwork", lwork, max(2 * n - 1, 1))
    f.check(lwork >= 2 * n - 1, "lwork>=2*n-1", "lwork", lwork)
    return f.run([compute_v, lower], [], [a])


def heev_lwork(f, n, lower=0):
    """The sizes of the work arrays of ``heev``, and ``info``."""
    n = f.whole("n", n)
    lower = f.flag("lower", lower)
    return f.sizes(work=34 * n)


def heevd(f, a, compute_v=1, lower=0, lwork=None, liwork=None, lrwork=None, overwrite_a=0):
    """``(w, v, info)``: eigenvalues and vectors of a hermitian matrix."""
    compute_v = f.flag("compute_v", compute_v, 1)
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    lwork = f.whole("lwork", lwork, max(((2 * n + n * n if compute_v else n + 1)), 1))
    f.check((lwork >= (2 * n + n * n if compute_v else n + 1)) or ((n == 1) and (lwork >= 1)),
            "(lwork>=(compute_v?2*n+n*n:n+1))||((n==1)&&(lwork>=1))", "lwork", lwork)
    return f.run([compute_v, lower], [], [a])


def heevd_lwork(f, n, compute_v=1, lower=0):
    """The sizes of the work arrays of ``heevd``, and ``info``."""
    n = f.whole("n", n)
    lower = f.flag("lower", lower)
    compute_v = f.flag("compute_v", compute_v, 1)
    return f.sizes(work=2 * n + n * n if compute_v else n + 1, iwork=3 + 5 * n if compute_v else 1, rwork=1 + 5 * n +
                   2 * n * n if compute_v else n)


def heevr(f, a, compute_v=1, range="A", lower=0, vl=0.0, vu=1.0, il=1, iu=None, abstol=0.0, lwork=None, lrwork=None,
          liwork=None, overwrite_a=0):
    """``(w, z, m, isuppz, info)``: some or all eigenvalues and vectors of a hermitian matrix."""
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    compute_v = f.flag("compute_v", compute_v, 1)
    lower = f.flag("lower", lower)
    vl = f.real("vl", vl, 0.0)
    abstol = f.real("abstol", abstol, 0.0)
    range = f.letter("range", range, "a")
    f.check(range in ("a", "v", "i"), "range=='A'||range=='V'||range=='I'", "range", range)
    vu = f.real("vu", vu, 1.0)
    f.check(vu > vl, "vu>vl", "vu", vu)
    il = f.whole("il", il, 1)
    f.check(il >= 1 and il <= n, "il>=1&&il<=n", "il", il)
    iu = f.whole("iu", iu, n)
    f.check(n >= iu >= il, "n>=iu&&iu>=il", "iu", iu)
    lwork = f.whole("lwork", lwork, max(2 * n, 1))
    f.check(lwork >= (1 if n <= 1 else max(1, 2 * n)) or lwork == -1, "lwork>=(n<=1?1:max(1,2*n))||lwork==-1",
            "lwork", lwork)
    return f.run([compute_v, range, lower, il, iu], [vl, vu, abstol], [a])


def heevr_lwork(f, n, lower=0):
    """The sizes of the work arrays of ``heevr``, and ``info``."""
    n = f.whole("n", n)
    lower = f.flag("lower", lower)
    return f.sizes(work=33 * n, rwork=24 * n, iwork=10 * n)


def heevx(f, a, compute_v=1, range="A", lower=0, vl=0.0, vu=1.0, il=1, iu=None, abstol=0.0, lwork=None,
          overwrite_a=0):
    """``(w, z, m, ifail, info)``: some or all eigenvalues and vectors of a hermitian matrix."""
    compute_v = f.flag("compute_v", compute_v, 1)
    lower = f.flag("lower", lower)
    vl = f.real("vl", vl, 0.0)
    abstol = f.real("abstol", abstol, 0.0)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    range = f.letter("range", range, "a")
    f.check(range in ("a", "v", "i"), "range=='A'||range=='V'||range=='I'", "range", range)
    vu = f.real("vu", vu, 1.0)
    f.check(vu > vl, "vu>vl", "vu", vu)
    il = f.whole("il", il, 1)
    f.check(il >= 1 and il <= n, "il>=1&&il<=n", "il", il)
    iu = f.whole("iu", iu, n)
    f.check(n >= iu >= il, "n>=iu&&iu>=il", "iu", iu)
    lwork = f.whole("lwork", lwork, max(2 * n, 1))
    f.check(lwork >= 1 or lwork == -1, "lwork>=1||lwork==-1", "lwork", lwork)
    return f.run([compute_v, range, lower, il, iu], [vl, vu, abstol], [a])


def heevx_lwork(f, n, lower=0):
    """The sizes of the work arrays of ``heevx``, and ``info``."""
    n = f.whole("n", n)
    lower = f.flag("lower", lower)
    return f.sizes(work=35 * n)


def hegst(f, a, b, itype=1, lower=0, overwrite_a=0):
    """``(c, info)``: the standard form of a hermitian eigenproblem with the Cholesky factor ``b``."""
    itype = f.whole("itype", itype, 1)
    f.check(itype in (1, 2, 3), "itype==1||itype==2||itype==3", "itype", itype)
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    b = f.matrix("b", b, n, n)[0]
    f.check(a_cols == n, "shape(a,1)==n", "a")
    return f.run([itype, lower], [], [a, b])


def hegv(f, a, b, itype=1, jobz="V", uplo="L", lwork=None, overwrite_a=0, overwrite_b=0):
    """``(w, v, info)``: eigenvalues and vectors of a hermitian pencil."""
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    itype = f.whole("itype", itype, 1)
    f.check(itype > 0 or itype < 4, "itype>0||itype<4", "itype", itype)
    jobz = f.letter("jobz", jobz, "v")
    f.check(jobz in ("n", "v"), "jobz=='N'||jobz=='V'", "jobz", jobz)
    uplo = f.letter("uplo", uplo, "l")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    b, b_rows, b_cols = f.matrix("b", b, n, n)
    f.check(b_rows == n, "shape(b,0)==n", "b")
    f.check(b_rows == b_cols, "shape(b,0)==shape(b,1)", "b")
    lwork = f.whole("lwork", lwork, max(2 * n - 1, 1))
    f.check(lwork > 0 or lwork == -1, "lwork>0||lwork==-1", "lwork", lwork)
    return f.run([itype, jobz, uplo], [], [a, b])


def hegv_lwork(f, n, uplo="L"):
    """The sizes of the work arrays of ``hegv``, and ``info``."""
    n = f.whole("n", n)
    uplo = f.letter("uplo", uplo, "l")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    return f.sizes(work=34 * n)


def hegvd(f, a, b, itype=1, jobz="V", uplo="L", lwork=None, lrwork=None, liwork=None, overwrite_a=0, overwrite_b=0):
    """``(w, v, info)``: eigenvalues and vectors of a hermitian pencil."""
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    itype = f.whole("itype", itype, 1)
    f.check(itype > 0 or itype < 4, "itype>0||itype<4", "itype", itype)
    jobz = f.letter("jobz", jobz, "v")
    f.check(jobz in ("n", "v"), "jobz=='N'||jobz=='V'", "jobz", jobz)
    uplo = f.letter("uplo", uplo, "l")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    b, b_rows, b_cols = f.matrix("b", b, n, n)
    f.check(b_rows == n, "shape(b,0)==n", "b")
    f.check(b_rows == b_cols, "shape(b,0)==shape(b,1)", "b")
    lwork = f.whole("lwork", lwork, n + 1 if jobz == "n" else n * (n + 2))
    f.check(lwork > 0 or lwork == -1, "lwork>0||lwork==-1", "lwork", lwork)
    return f.run([itype, jobz, uplo], [], [a, b])


def hegvx(f, a, b, itype=1, jobz="V", range="A", uplo="L", vl=0.0, vu=1.0, il=1, iu=None, abstol=0.0, lwork=None,
          overwrite_a=0, overwrite_b=0):
    """``(w, z, m, ifail, info)``: some or all eigenvalues and vectors of a hermitian pencil."""
    itype = f.whole("itype", itype, 1)
    f.check(itype > 0 or itype < 4, "itype>0||itype<4", "itype", itype)
    jobz = f.letter("jobz", jobz, "v")
    f.check(jobz in ("n", "v"), "jobz=='N'||jobz=='V'", "jobz", jobz)
    uplo = f.letter("uplo", uplo, "l")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    il = f.whole("il", il, 1)
    vl = f.real("vl", vl, 0.0)
    abstol = f.real("abstol", abstol, 0.0)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    range = f.letter("range", range, "a")
    f.check(range in ("a", "v", "i"), "range=='A'||range=='V'||range=='I'", "range", range)
    iu = f.whole("iu", iu, n)
    vu = f.real("vu", vu, 1.0)
    f.check(vu > vl, "vu>vl", "vu", vu)
    lwork = f.whole("lwork", lwork, max(2 * n, 1))
    f.check(lwork >= 1 or lwork == -1, "lwork>=1||lwork==-1", "lwork", lwork)
    b, b_rows, b_cols = f.matrix("b", b, n, n)
    f.check(b_rows == n, "shape(b,0)==n", "b")
    f.check(b_rows == b_cols, "shape(b,0)==shape(b,1)", "b")
    return f.run([itype, jobz, range, uplo, il, iu], [vl, vu, abstol], [a, b])


def hegvx_lwork(f, n, uplo="L"):
    """The sizes of the work arrays of ``hegvx``, and ``info``."""
    n = f.whole("n", n)
    uplo = f.letter("uplo", uplo, "l")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    return f.sizes(work=35 * n)


def hesv(f, a, b, lwork=None, lower=0, overwrite_a=0, overwrite_b=0):
    """The factorization, ``ipiv``, the solution for a hermitian matrix, and ``info``."""
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    b, b_rows, _ = f.matrix("b", b, n)
    f.check(b_rows == n, "shape(b,0)==n", "b")
    lwork = f.whole("lwork", lwork, max(n, 1))
    f.check(lwork >= 1 or lwork == -1, "lwork>=1||lwork==-1", "lwork", lwork)
    return f.run([lower], [], [a, b])


def hesv_lwork(f, n, lower=0):
    """The sizes of the work arrays of ``hesv``, and ``info``."""
    lower = f.flag("lower", lower)
    n = f.whole("n", n)
    return f.sizes(work=32 * n)


def hesvx(f, a, b, af=None, ipiv=None, lwork=None, factored=0, lower=0, overwrite_a=0, overwrite_b=0):
    """``hesv`` with condition number and error bounds."""
    factored = f.flag("factored", factored)
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    af = f.maybe("af", af, n, n)
    ipiv = f.maybe("ipiv", ipiv, n)
    b = f.matrix("b", b, n)[0]
    lwork = f.whole("lwork", lwork, max(2 * n, 1))
    f.check(lwork >= 1 or lwork == -1, "lwork>=1||lwork==-1", "lwork", lwork)
    return f.run([factored, lower], [], [a, b, af, ipiv])


def hesvx_lwork(f, n, lower=0):
    """The sizes of the work arrays of ``hesvx``, and ``info``."""
    lower = f.flag("lower", lower)
    n = f.whole("n", n)
    return f.sizes(work=32 * n)


def hetrd(f, a, lower=0, lwork=None, overwrite_a=0):
    """``(c, d, e, tau, info)``: the tridiagonal form, and the reflectors that lead to it."""
    lower = f.flag("lower", lower)
    a, a_rows, n = f.matrix("a", a)
    f.check(a_rows == n, "shape(a,0)==shape(a,1)", "a")
    if n == 0:
        raise ValueError("a: an empty matrix has no tridiagonal form, whose e would have the size -1")
    lwork = f.whole("lwork", lwork, max(n, 1))
    f.check(lwork >= 1 or lwork == -1, "lwork>=1||lwork==-1", "lwork", lwork)
    return f.run([lower], [], [a])


def hetrd_lwork(f, n, lower=0):
    """The sizes of the work arrays of ``hetrd``, and ``info``."""
    n = f.whole("n", n)
    lower = f.flag("lower", lower)
    return f.sizes(work=32 * n)


def hetrf(f, a, lower=0, lwork=None, overwrite_a=0):
    """``(ldu, ipiv, info)``: the factorization of a hermitian matrix with 1 by 1 and 2 by 2 pivots."""
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    lwork = f.whole("lwork", lwork, max(n, 1))
    f.check(lwork >= n or lwork == -1, "lwork>=n||lwork==-1", "lwork", lwork)
    f.check(a_cols == n, "shape(a,1)==n", "a")
    return f.run([lower], [], [a])


def hetrf_lwork(f, n, lower=0):
    """The sizes of the work arrays of ``hetrf``, and ``info``."""
    n = f.whole("n", n)
    lower = f.flag("lower", lower)
    return f.sizes(work=32 * n)


def hetri(f, a, ipiv, lower=0, overwrite_a=0):
    """``(inv_a, info)``: the inverse from the result of ``hetrf``."""
    lower = f.flag("lower", lower)
    a, _, n = f.matrix("a", a)
    ipiv = f.vector("ipiv", ipiv, n)[0]
    return f.run([lower], [], [a, ipiv])


def hetrs(f, a, ipiv, b, lower=0, overwrite_b=0):
    """``(x, info)``: the solution from the result of ``hetrf``."""
    a, a_rows, n = f.matrix("a", a)
    f.check((max(1, a_rows) >= n >= 0), "(lda>=n)&&(n>=0)", "a")
    b, b_rows, _ = f.matrix("b", b)
    lower = f.flag("lower", lower)
    f.check(n >= 0, "n>=0", "n", n)
    ldb = max(1, b_rows)
    f.check(ldb >= n, "ldb>=n", "ldb", ldb)
    ipiv = f.vector("ipiv", ipiv, n)[0]
    return f.run([lower], [], [a, ipiv, b])


def hfrk(f, n, k, alpha, a, beta, c, transr="N", uplo="U", trans="N", overwrite_c=0):
    """``alpha*op(a)@op(a)^H + beta*c`` in rectangular full packed storage."""
    uplo = f.letter("uplo", uplo, "u")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    k = f.whole("k", k)
    f.check(k >= 0, "k>=0", "k", k)
    alpha = f.real("alpha", alpha)
    beta = f.real("beta", beta)
    a, _, ka = f.matrix("a", a)
    c, nt = f.vector("c", c)
    transr = f.letter("transr", transr, "n")
    f.check(transr in ("n", "c"), "transr=='N'||transr=='C'", "transr", transr)
    trans = f.letter("trans", trans, "n")
    f.check(trans in ("n", "c"), "trans=='N'||trans=='C'", "trans", trans)
    f.check(ka == (k if trans == "n" else n), "ka==(trans=='N'?k:n)", "ka", ka)
    f.check(nt == (n * (n + 1) // 2), "nt==(n*(n+1)/2)", "nt", nt)
    return f.run([n, k, transr, uplo, trans], [alpha, beta], [a, c])


def _arithmetic(dtype, digits, least):
    info = _nm.finfo(dtype)
    eps, tiny = float(info.eps) / 2, float(info.tiny)
    return {"e": eps, "s": tiny, "b": 2.0, "p": 2 * eps, "n": float(digits), "r": 1.0, "m": float(least), "u": tiny,
            "l": float(3 - least), "o": float(info.max)}


_ARITHMETIC = {"s": _arithmetic("float32", 24, -125), "d": _arithmetic("float64", 53, -1021)}


def lamch(f, cmach):
    """A number that describes the arithmetic, by its letter: ``e`` for the rounding error, ``s`` for the least number whose
    reciprocal is finite, ``p`` for the distance from 1 to the next number, and so on; 0 for other letters."""
    return _ARITHMETIC[f.typecode].get(f.letter("cmach", cmach), 0.0)


def langb(f, norm, kl, ku, ab, ldab=None):
    """The norm of a band matrix."""
    norm = f.letter("norm", norm)
    f.check(norm in ("m", "1", "o", "i", "f", "e"),
            "norm=='M'||norm=='1'||norm=='O'||norm=='I'||norm=='F'||norm=='E'", "norm", norm)
    kl = f.whole("kl", kl)
    f.check(kl >= 0, "kl>=0", "kl", kl)
    ku = f.whole("ku", ku)
    f.check(ku >= 0, "ku>=0", "ku", ku)
    ab = f.matrix("ab", ab)[0]
    ldab = f.whole("ldab", ldab, kl + ku + 1)
    f.check(ldab >= (kl + ku + 1), "ldab>=(kl+ku+1)", "ldab", ldab)
    return f.run([norm, kl, ku], [], [ab])


def lange(f, norm, a):
    """The norm of a matrix."""
    norm = f.letter("norm", norm)
    f.check(norm in ("m", "1", "o", "i", "f", "e"),
            "norm=='M'||norm=='1'||norm=='O'||norm=='I'||norm=='F'||norm=='E'", "norm", norm)
    a = f.matrix("a", a)[0]
    return f.run([norm], [], [a])


def lantr(f, norm, a, uplo="U", diag="N"):
    """The norm of a triangular or trapezoidal matrix."""
    norm = f.letter("norm", norm)
    f.check(norm in ("m", "1", "o", "i", "f", "e"),
            "norm=='M'||norm=='1'||norm=='O'||norm=='I'||norm=='F'||norm=='E'", "norm", norm)
    uplo = f.letter("uplo", uplo, "u")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    a = f.matrix("a", a)[0]
    diag = f.letter("diag", diag, "n")
    f.check(diag in ("n", "u"), "diag=='N'||diag=='U'", "diag", diag)
    return f.run([norm, uplo, diag], [], [a])


def larf(f, v, tau, c, work, side="L", incv=1, overwrite_c=0):
    """``c`` multiplied by the reflector ``1 - tau*v@v^H``."""
    side = f.letter("side", side, "l")
    f.check(side in ("l", "r"), "side=='L'||side=='R'", "side", side)
    incv = f.whole("incv", incv, 1)
    f.check(incv > 0 or incv < 0, "incv>0||incv<0", "incv", incv)
    tau = f.number("tau", tau)
    c, m, n = f.matrix("c", c)
    v = f.vector("v", v, 1 - abs(incv) + m * abs(incv) if side == "l" else 1 - abs(incv) + n * abs(incv))[0]
    work = f.vector("work", work, n if side == "l" else m)[0]
    return f.run([side, incv], [tau], [v, c, work])


def larfg(f, n, alpha, x, incx=1, overwrite_x=0):
    """``(alpha, x, tau)``: the reflector that zeroes all but the first of ``alpha`` and ``x``."""
    n = f.whole("n", n)
    f.check(n >= 1, "n>=1", "n", n)
    alpha = f.number("alpha", alpha)
    incx = f.whole("incx", incx, 1)
    f.check(incx > 0 or incx < 0, "incx>0||incx<0", "incx", incx)
    x = f.vector("x", x, 1 - 2 * abs(incx) + n * abs(incx))[0]
    return f.run([n, incx], [alpha], [x])


def lartg(this, f, g):
    """``(cs, sn, r)``: the rotation that zeroes ``g``."""
    f = this.number("f", f)
    g = this.number("g", g)
    return this.run([], [f, g], [])


def lasd4(f, i, d, z, rho=1.0):
    """``(delta, sigma, work, info)``: a root of the secular equation of ``diag(d)**2 + rho*outer(z, z)``."""
    d, n = f.vector("d", d)
    rho = f.real("rho", rho, 1.0)
    i = f.whole("i", i)
    f.check(i >= 0 and i <= (n - 1), "i>=0&&i<=(shape(d,0)-1)", "i", i)
    z = f.vector("z", z, n)[0]
    return f.run([i], [rho], [d, z])


def laswp(f, a, piv, k1=0, k2=None, off=0, inc=1, overwrite_a=0):
    """A matrix with the rows interchanged that ``piv`` names."""
    a, nrows, _ = f.matrix("a", a)
    piv, npiv = f.vector("piv", piv)
    k1 = f.whole("k1", k1, 0)
    f.check(0 <= k1, "0<=k1", "k1", k1)
    inc = f.whole("inc", inc, 1)
    f.check(inc > 0 or inc < 0, "inc>0||inc<0", "inc", inc)
    f.check(npiv <= nrows, "npiv<=nrows", "npiv", npiv)
    off = f.whole("off", off, 0)
    f.check(off >= 0 and off < npiv, "off>=0&&off<len(piv)", "off", off)
    m = (npiv - off) // abs(inc)
    f.check(npiv - off > (m - 1) * abs(inc), "npiv-off>(m-1)*abs(inc)", "m", m)
    k2 = f.whole("k2", k2, npiv - 1)
    f.check(k1 <= k2 < npiv - off, "k1<=k2&&k2<npiv-off", "k2", k2)
    return f.run([k1, k2, off, inc], [], [a, piv])


def lauum(f, c, lower=0, overwrite_c=0):
    """``(a, info)``: ``u@u^H`` or ``l^H@l`` in a triangle."""
    lower = f.flag("lower", lower)
    c, n, c_cols = f.matrix("c", c)
    f.check(n == c_cols, "shape(c,0)==shape(c,1)", "c")
    return f.run([lower], [], [c])


def orcsd(f, x11, x12, x21, x22, compute_u1=1, compute_u2=1, compute_v1t=1, compute_v2t=1, trans=0, signs=0,
          lwork=None, overwrite_x11=0, overwrite_x12=0, overwrite_x21=0, overwrite_x22=0):
    """The CS decomposition of a unitary matrix in four blocks."""
    compute_u1 = f.flag("compute_u1", compute_u1, 1)
    compute_u2 = f.flag("compute_u2", compute_u2, 1)
    compute_v1t = f.flag("compute_v1t", compute_v1t, 1)
    compute_v2t = f.flag("compute_v2t", compute_v2t, 1)
    trans = f.flag("trans", trans)
    signs = f.flag("signs", signs)
    x11, p, q = f.matrix("x11", x11)
    x22, mmp, mmq = f.matrix("x22", x22)
    m = p + mmp
    f.check(p + mmp == q + mmq, "p+mmp==q+mmq", "m", m)
    x12, x12_rows, x12_cols = f.matrix("x12", x12, p, mmq)
    f.check(mmq == x12_cols or p == x12_rows, "mmq==shape(x12,1)||p==shape(x12,0)", "x12")
    x21, x21_rows, x21_cols = f.matrix("x21", x21, mmp, q)
    f.check(mmp == x21_rows or q == x21_cols, "mmp==shape(x21,0)||q==shape(x21,1)", "x21")
    lwork = f.whole("lwork", lwork, 2 + 2 * m + 5 * max(1, q - 1) + 4 * max(1, q) + 8 * q)
    f.check(lwork == -1 or lwork > 0, "lwork==-1||lwork>0", "lwork", lwork)
    return f.run([compute_u1, compute_u2, compute_v1t, compute_v2t, trans, signs], [], [x11, x12, x21, x22])


def orcsd_lwork(f, m, p, q):
    """The sizes of the work arrays of ``orcsd``, and ``info``."""
    m = f.whole("m", m)
    p = f.whole("p", p)
    q = f.whole("q", q)
    return f.sizes(work=2 + 10 * m + 5 * max(1, q - 1) + 4 * max(1, q) + 8 * q + 32 * m)


def orghr(f, a, tau, lo=0, hi=None, lwork=None, overwrite_a=0):
    """``(ht, info)``: the unitary matrix from the result of ``gehrd``."""
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    lo = f.whole("lo", lo, 0)
    hi = f.whole("hi", hi, n - 1)
    tau = f.vector("tau", tau, n - 1)[0]
    lwork = f.whole("lwork", lwork, max(hi - lo, 1))
    f.check(lwork >= hi - lo, "lwork>=hi-lo", "lwork", lwork)
    return f.run([lo, hi], [], [a, tau])


def orghr_lwork(f, n, lo=0, hi=None):
    """The sizes of the work arrays of ``orghr``, and ``info``."""
    n = f.whole("n", n)
    lo = f.whole("lo", lo, 0)
    hi = f.whole("hi", hi, n - 1)
    return f.sizes(work=32 * max(1, hi - lo))


def orgqr(f, a, tau, lwork=None, overwrite_a=0):
    """``(q, work, info)``: columns of the unitary matrix from the result of ``geqrf``."""
    a, _, n = f.matrix("a", a)
    tau = f.vector("tau", tau)[0]
    lwork = f.whole("lwork", lwork, max(3 * n, 1))
    f.check(lwork >= n or lwork == -1, "lwork>=n||lwork==-1", "lwork", lwork)
    return f.run([], [], [a, tau], (lwork, 32 * n, 1, 3))


def orgrq(f, a, tau, lwork=None, overwrite_a=0):
    """``(q, work, info)``: rows of the unitary matrix from the result of ``gerqf``."""
    a, m, _ = f.matrix("a", a)
    tau = f.vector("tau", tau)[0]
    lwork = f.whole("lwork", lwork, max(3 * m, 1))
    f.check(lwork >= m or lwork == -1, "lwork>=m||lwork==-1", "lwork", lwork)
    return f.run([], [], [a, tau], (lwork, 32 * m, 1, 3))


def ormqr(f, side, trans, a, tau, c, lwork, overwrite_c=0):
    """``(cq, work, info)``: a matrix multiplied by the unitary matrix of ``geqrf``."""
    side = f.letter("side", side)
    f.check(side in ("l", "r"), "side=='L'||side=='R'", "side", side)
    trans = f.letter("trans", trans)
    f.check(trans in ("n", "t"), "trans=='N'||trans=='T'", "trans", trans)
    a, _, k = f.matrix("a", a)
    c, _, n = f.matrix("c", c)
    lwork = f.whole("lwork", lwork)
    tau = f.vector("tau", tau, k)[0]
    return f.run([side, trans], [], [a, tau, c], (lwork, 32 * max(k, n), 1, 3))


def ormrz(f, a, tau, c, side="L", trans="N", lwork=None, overwrite_c=0):
    """``(cq, info)``: a matrix multiplied by the unitary matrix of ``tzrzf``."""
    a, k, nt = f.matrix("a", a)
    f.check(nt >= k, "shape(a,1)>=shape(a,0)", "a")
    c, m, n = f.matrix("c", c)
    f.check(m >= 0, "m>=0", "m", m)
    f.check(n >= 0, "n>=0", "n", n)
    tau = f.vector("tau", tau, k)[0]
    side = f.letter("side", side, "l")
    f.check(side in ("l", "r"), "side=='L'||side=='R'", "side", side)
    trans = f.letter("trans", trans, "n")
    f.check(trans in ("n", "t"), "trans=='N'||trans=='T'", "trans", trans)
    f.check((m if side == "l" else n) == nt, "(side=='L'?m:n)==nt", "nt", nt)
    lwork = f.whole("lwork", lwork, max(((n if side == "l" else m)), 1))
    f.check(lwork >= (n if side == "l" else m) or lwork == -1, "lwork>=(side=='L'?n:m)||lwork==-1", "lwork", lwork)
    return f.run([side, trans], [], [a, tau, c])


def ormrz_lwork(f, m, n, side="L", trans="N"):
    """The sizes of the work arrays of ``ormrz``, and ``info``."""
    m = f.whole("m", m)
    n = f.whole("n", n)
    side = f.letter("side", side, "l")
    f.check(side in ("l", "r"), "side=='L'||side=='R'", "side", side)
    trans = f.letter("trans", trans, "n")
    f.check(trans in ("n", "t"), "trans=='N'||trans=='T'", "trans", trans)
    return f.sizes(work=32 * (n if side == "l" else m))


def pbsv(f, ab, b, lower=0, ldab=None, overwrite_ab=0, overwrite_b=0):
    """``(c, x, info)``: the solution for a positive definite band matrix."""
    lower = f.flag("lower", lower)
    b = f.matrix("b", b)[0]
    ab, ab_rows, _ = f.matrix("ab", ab)
    ldab = f.whole("ldab", ldab, ab_rows)
    f.check(ab_rows == ldab, "shape(ab,0)==ldab", "ldab", ldab)
    return f.run([lower], [], [ab, b])


def pbtrf(f, ab, lower=0, ldab=None, overwrite_ab=0):
    """``(c, info)``: the Cholesky factorization of a band matrix."""
    lower = f.flag("lower", lower)
    ab, ab_rows, _ = f.matrix("ab", ab)
    ldab = f.whole("ldab", ldab, ab_rows)
    f.check(ab_rows == ldab, "shape(ab,0)==ldab", "ldab", ldab)
    return f.run([lower], [], [ab])


def pbtrs(f, ab, b, lower=0, ldab=None, overwrite_b=0):
    """``(x, info)``: the solution from the result of ``pbtrf``."""
    lower = f.flag("lower", lower)
    b = f.matrix("b", b)[0]
    ab, ab_rows, _ = f.matrix("ab", ab)
    ldab = f.whole("ldab", ldab, ab_rows)
    f.check(ab_rows == ldab, "shape(ab,0)==ldab", "ldab", ldab)
    return f.run([lower], [], [ab, b])


def pftrf(f, n, a, transr="N", uplo="U", overwrite_a=0):
    """``(achol, info)``: the Cholesky factorization in rectangular full packed storage."""
    uplo = f.letter("uplo", uplo, "u")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    a, nt = f.vector("a", a)
    transr = f.letter("transr", transr, "n")
    f.check(transr in ("n", f.adjoint), f"transr=='N'||transr=='{f.adjoint.upper()}'", "transr", transr)
    f.check(nt == (n * (n + 1) // 2), "nt==(n*(n+1)/2)", "nt", nt)
    return f.run([n, transr, uplo], [], [a])


def pftri(f, n, a, transr="N", uplo="U", overwrite_a=0):
    """``(ainv, info)``: the inverse from the result of ``pftrf``."""
    uplo = f.letter("uplo", uplo, "u")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    a, nt = f.vector("a", a)
    transr = f.letter("transr", transr, "n")
    f.check(transr in ("n", f.adjoint), f"transr=='N'||transr=='{f.adjoint.upper()}'", "transr", transr)
    f.check(nt == (n * (n + 1) // 2), "nt==(n*(n+1)/2)", "nt", nt)
    return f.run([n, transr, uplo], [], [a])


def pftrs(f, n, a, b, transr="N", uplo="U", overwrite_b=0):
    """``(x, info)``: the solution from the result of ``pftrf``."""
    uplo = f.letter("uplo", uplo, "u")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    a, nt = f.vector("a", a)
    transr = f.letter("transr", transr, "n")
    f.check(transr in ("n", f.adjoint), f"transr=='N'||transr=='{f.adjoint.upper()}'", "transr", transr)
    f.check(nt == (n * (n + 1) // 2), "nt==(n*(n+1)/2)", "nt", nt)
    b, b_rows, _ = f.matrix("b", b)
    f.check(b_rows >= n, "shape(b,0)>=n", "b")
    return f.run([n, transr, uplo], [], [a, b])


def pocon(f, a, anorm, uplo="U"):
    """``(rcond, info)``: the reciprocal condition number from the result of ``potrf``."""
    uplo = f.letter("uplo", uplo, "u")
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    anorm = f.real("anorm", anorm)
    return f.run([uplo], [anorm], [a])


def posv(f, a, b, lower=0, overwrite_a=0, overwrite_b=0):
    """``(c, x, info)``: the solution for a positive definite matrix, and its Cholesky factorization."""
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    b, b_rows, _ = f.matrix("b", b, n)
    f.check(n == b_rows, "shape(a,0)==shape(b,0)", "b")
    return f.run([lower], [], [a, b])


def posvx(f, a, b, fact="E", af=None, equed="Y", s=None, lower=0, overwrite_a=0, overwrite_b=0):
    """``posv`` with equilibration, condition number and error bounds."""
    fact = f.letter("fact", fact, "e")
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    equed = f.letter("equed", equed, "y")
    af = f.maybe("af", af, n, n)
    s = f.maybe("s", s, n)
    b, b_rows, _ = f.matrix("b", b, n)
    f.check(b_rows == n, "shape(b,0)==n", "b")
    results = f.run([fact, equed, lower], [], [a, b, af, s])
    return *results[:2], bytes([results[2]]), *results[3:]


def potrf(f, a, lower=0, clean=1, overwrite_a=0):
    """``(c, info)``: the Cholesky factorization. ``clean`` puts zeros in the other triangle."""
    lower = f.flag("lower", lower)
    clean = f.flag("clean", clean, 1)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    return f.run([lower, clean], [], [a])


def potri(f, c, lower=0, overwrite_c=0):
    """``(inv_a, info)``: the inverse from the result of ``potrf``."""
    lower = f.flag("lower", lower)
    c, n, c_cols = f.matrix("c", c)
    f.check(n == c_cols, "shape(c,0)==shape(c,1)", "c")
    return f.run([lower], [], [c])


def potrs(f, c, b, lower=0, overwrite_b=0):
    """``(x, info)``: the solution from the result of ``potrf``."""
    lower = f.flag("lower", lower)
    c, n, c_cols = f.matrix("c", c)
    f.check(n == c_cols, "shape(c,0)==shape(c,1)", "c")
    b, b_rows, _ = f.matrix("b", b, n)
    f.check(n == b_rows, "shape(c,0)==shape(b,0)", "b")
    return f.run([lower], [], [c, b])


def ppcon(f, n, ap, anorm, lower=0):
    """``(rcond, info)``: the reciprocal condition number from the result of ``pptrf``."""
    lower = f.flag("lower", lower)
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    ap, L = f.vector("ap", ap)
    anorm = f.real("anorm", anorm)
    f.check(L >= (n * (n + 1) // 2), "L>=(n*(n+1)/2)", "L", L)
    return f.run([n, lower], [anorm], [ap])


def ppsv(f, n, ap, b, lower=0, overwrite_b=0):
    """``(x, info)``: the solution for a positive definite matrix in packed storage."""
    lower = f.flag("lower", lower)
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    ap, L = f.vector("ap", ap)
    b = f.matrix("b", b)[0]
    f.check(L >= (n * (n + 1) // 2), "L>=(n*(n+1)/2)", "L", L)
    return f.run([n, lower], [], [ap, b])


def pptrf(f, n, ap, lower=0, overwrite_ap=0):
    """``(ul, info)``: the Cholesky factorization in packed storage."""
    lower = f.flag("lower", lower)
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    ap, L = f.vector("ap", ap)
    f.check(L >= (n * (n + 1) // 2), "L>=(n*(n+1)/2)", "L", L)
    return f.run([n, lower], [], [ap])


def pptri(f, n, ap, lower=0, overwrite_ap=0):
    """``(uli, info)``: the inverse from the result of ``pptrf``."""
    lower = f.flag("lower", lower)
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    ap, L = f.vector("ap", ap)
    f.check(L >= (n * (n + 1) // 2), "L>=(n*(n+1)/2)", "L", L)
    return f.run([n, lower], [], [ap])


def pptrs(f, n, ap, b, lower=0, overwrite_b=0):
    """``(x, info)``: the solution from the result of ``pptrf``."""
    lower = f.flag("lower", lower)
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    ap, L = f.vector("ap", ap)
    b = f.matrix("b", b)[0]
    f.check(L >= (n * (n + 1) // 2), "L>=(n*(n+1)/2)", "L", L)
    return f.run([n, lower], [], [ap, b])


def pstf2(f, a, tol=-1.0, lower=0, overwrite_a=0):
    """``pstrf``."""
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    tol = f.real("tol", tol, -1.0)
    return f.run([lower], [tol], [a])


def pstrf(f, a, tol=-1.0, lower=0, overwrite_a=0):
    """``(c, piv, rank_c, info)``: the Cholesky factorization with complete pivoting of a semidefinite matrix."""
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    tol = f.real("tol", tol, -1.0)
    return f.run([lower], [tol], [a])


def pteqr(f, d, e, z, compute_z=0, overwrite_d=0, overwrite_e=0, overwrite_z=0):
    """``(d, e, z, info)``: eigenvalues and vectors of a positive definite tridiagonal matrix, largest first."""
    compute_z = f.whole("compute_z", compute_z, 0)
    f.check((compute_z >= 0) and (compute_z <= 2), "(compute_z>=0)&&(compute_z<=2)", "compute_z", compute_z)
    d, n = f.vector("d", d)
    e = f.vector("e", e, n - 1 if n > 0 else 0)[0]
    z = f.matrix("z", z)[0]
    return f.run([compute_z], [], [d, e, z])


def ptsv(f, d, e, b, overwrite_d=0, overwrite_e=0, overwrite_b=0):
    """``(d, du, x, info)``: the solution for a positive definite tridiagonal matrix."""
    d, n = f.vector("d", d)
    e = f.vector("e", e, n - 1)[0]
    b, b_rows, _ = f.matrix("b", b, n)
    f.check(b_rows == n, "shape(b,0)==n", "b")
    return f.run([], [], [d, e, b])


def ptsvx(f, d, e, b, fact="N", df=None, ef=None):
    """``ptsv`` with condition number and error bounds."""
    d, n = f.vector("d", d)
    e = f.vector("e", e, max(0, n - 1))[0]
    df = f.maybe("df", df, n)
    ef = f.maybe("ef", ef, max(0, n - 1))
    b, b_rows, _ = f.matrix("b", b)
    f.check(b_rows >= n, "shape(b,0)>=n", "b")
    fact = f.letter("fact", fact, "n")
    return f.run([fact], [], [d, e, b, df, ef])


def pttrf(f, d, e, overwrite_d=0, overwrite_e=0):
    """``(d, e, info)``: the ``l@d@l^H`` factorization of a positive definite tridiagonal matrix."""
    d, n = f.vector("d", d)
    e = f.vector("e", e, n - 1 if n > 0 else 0)[0]
    return f.run([], [], [d, e])


def pttrs(f, d, e, b, overwrite_b=0):
    """``(x, info)``: the solution from the result of ``pttrf``."""
    d, n = f.vector("d", d)
    b = f.matrix("b", b)[0]
    e = f.vector("e", e, n - 1 if n > 0 else 0)[0]
    return f.run([], [], [d, e, b])


def pttrs_complex(f, d, e, b, lower=0, overwrite_b=0):
    """``(x, info)``: the solution from the result of ``pttrf``."""
    lower = f.flag("lower", lower)
    d, n = f.vector("d", d)
    b = f.matrix("b", b)[0]
    e = f.vector("e", e, n - 1 if n > 0 else 0)[0]
    return f.run([lower], [], [d, e, b])


def rot(f, x, y, c, s, n=None, offx=0, incx=1, offy=0, incy=1, overwrite_x=0, overwrite_y=0):
    """``(c*x + s*y, c*y - conj(s)*x)`` for a real ``c``."""
    x, y, ints = _two(f, x, y, n, offx, incx, offy, incy, last=True)
    return f.run(ints, [f.number("c", c), f.number("s", s)], [x, y])


def sbev(f, ab, compute_v=1, lower=0, ldab=None, overwrite_ab=0):
    """``(w, z, info)``: eigenvalues and vectors of a band matrix."""
    ab, ab_rows, _ = f.matrix("ab", ab)
    compute_v = f.flag("compute_v", compute_v, 1)
    lower = f.flag("lower", lower)
    ldab = f.whole("ldab", ldab, ab_rows)
    f.check(ab_rows == ldab, "shape(ab,0)==ldab", "ldab", ldab)
    return f.run([compute_v, lower], [], [ab])


def sbevd(f, ab, compute_v=1, lower=0, ldab=None, liwork=None, overwrite_ab=0):
    """``(w, z, info)``: eigenvalues and vectors of a band matrix."""
    ab, ab_rows, _ = f.matrix("ab", ab)
    compute_v = f.flag("compute_v", compute_v, 1)
    lower = f.flag("lower", lower)
    ldab = f.whole("ldab", ldab, ab_rows)
    f.check(ab_rows == ldab, "shape(ab,0)==ldab", "ldab", ldab)
    return f.run([compute_v, lower], [], [ab])


def sbevx(f, ab, vl, vu, il, iu, ldab=None, compute_v=1, range=0, lower=0, abstol=0.0, mmax=None, overwrite_ab=0):
    """``(w, z, m, ifail, info)``: some or all eigenvalues and vectors of a band matrix."""
    compute_v = f.flag("compute_v", compute_v, 1)
    lower = f.flag("lower", lower)
    range = f.whole("range", range, 0)
    f.check(range in (2, 1, 0), "range==2||range==1||range==0", "range", range)
    ab, ab_rows, n = f.matrix("ab", ab)
    vl = f.real("vl", vl)
    vu = f.real("vu", vu)
    abstol = f.real("abstol", abstol, 0.0)
    ldab = f.whole("ldab", ldab, ab_rows)
    f.check(ab_rows == ldab, "shape(ab,0)==ldab", "ldab", ldab)
    il = f.whole("il", il)
    f.check(il >= 1 and il <= n, "(il>=1&&il<=n)", "il", il)
    iu = f.whole("iu", iu)
    f.check(iu >= 1 and iu <= n and iu >= il, "(iu>=1&&iu<=n&&iu>=il)", "iu", iu)
    mmax = f.whole("mmax", mmax, ((iu - il + 1) if range == 2 else n) if compute_v else 1)
    return f.run([il, iu, compute_v, range, lower], [vl, vu, abstol], [ab])


def sfrk(f, n, k, alpha, a, beta, c, transr="N", uplo="U", trans="N", overwrite_c=0):
    """``alpha*op(a)@op(a)^H + beta*c`` in rectangular full packed storage."""
    uplo = f.letter("uplo", uplo, "u")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    k = f.whole("k", k)
    f.check(k >= 0, "k>=0", "k", k)
    alpha = f.real("alpha", alpha)
    beta = f.real("beta", beta)
    a, _, ka = f.matrix("a", a)
    c, nt = f.vector("c", c)
    transr = f.letter("transr", transr, "n")
    f.check(transr in ("n", "t"), "transr=='N'||transr=='T'", "transr", transr)
    trans = f.letter("trans", trans, "n")
    f.check(trans in ("n", "t"), "trans=='N'||trans=='T'", "trans", trans)
    f.check(ka == (k if trans == "n" else n), "ka==(trans=='N'?k:n)", "ka", ka)
    f.check(nt == (n * (n + 1) // 2), "nt==(n*(n+1)/2)", "nt", nt)
    return f.run([n, k, transr, uplo, trans], [alpha, beta], [a, c])


def stebz(f, d, e, range, vl, vu, il, iu, tol, order):
    """``(m, w, iblock, isplit, info)``: eigenvalues of a tridiagonal matrix by bisection."""
    d, n = f.vector("d", d)
    vl = f.real("vl", vl)
    vu = f.real("vu", vu)
    order = f.letter("order", order)
    il = f.whole("il", il)
    iu = f.whole("iu", iu)
    tol = f.real("tol", tol)
    range = f.whole("range", range)
    f.check(n > 0, "n>0", "n", n)
    e = f.vector("e", e, n - 1)[0]
    return f.run([range, il, iu, order], [vl, vu, tol], [d, e])


def stein(f, d, e, w, iblock, isplit):
    """``(z, info)``: eigenvectors of a tridiagonal matrix for the result of ``stebz``."""
    d, n = f.vector("d", d)
    w = f.vector("w", w)[0]
    f.check(n > 0, "n>0", "n", n)
    iblock = f.vector("iblock", iblock, n)[0]
    isplit = f.vector("isplit", isplit, n)[0]
    e = f.vector("e", e, n - 1)[0]
    return f.run([], [], [d, e, w, iblock, isplit])


def stemr(f, d, e, range, vl, vu, il, iu, compute_v=1, lwork=None, liwork=None, overwrite_d=0):
    """``(m, w, z, info)``: eigenvalues and vectors of a tridiagonal matrix."""
    d, n = f.vector("d", d)
    range = f.whole("range", range)
    vl = f.real("vl", vl)
    vu = f.real("vu", vu)
    il = f.whole("il", il)
    iu = f.whole("iu", iu)
    compute_v = f.whole("compute_v", compute_v, 1)
    f.check(n > 0, "n>0", "n", n)
    lwork = f.whole("lwork", lwork, max(((18 * n if compute_v else 12 * n)), 1))
    f.check(lwork >= (18 * n if compute_v else 12 * n), "lwork>=(compute_v?18*n:12*n)", "lwork", lwork)
    e = f.vector("e", e, n)[0]
    return f.run([range, il, iu, compute_v], [vl, vu], [d, e])


def stemr_lwork(f, d, e, range, vl, vu, il, iu, compute_v=1, overwrite_d=0, overwrite_e=0):
    """The sizes of the work arrays of ``stemr``, and ``info``."""
    d, n = f.vector("d", d)
    range = f.whole("range", range)
    vl = f.real("vl", vl)
    vu = f.real("vu", vu)
    il = f.whole("il", il)
    iu = f.whole("iu", iu)
    compute_v = f.whole("compute_v", compute_v, 1)
    f.check(n > 0, "n>0", "n", n)
    e = f.vector("e", e, n)[0]
    return f.sizes(work=18 * n, iwork=10 * n)


def sterf(f, d, e, overwrite_d=0, overwrite_e=0):
    """``(vals, info)``: the eigenvalues of a tridiagonal matrix."""
    d, n = f.vector("d", d)
    e = f.vector("e", e, n - 1)[0]
    return f.run([], [], [d, e])


def stev(f, d, e, compute_v=1, overwrite_d=0, overwrite_e=0):
    """``(vals, z, info)``: eigenvalues and vectors of a tridiagonal matrix."""
    compute_v = f.whole("compute_v", compute_v, 1)
    d, n = f.vector("d", d)
    f.check(n > 0, "n>0", "n", n)
    e = f.vector("e", e, max(n - 1, 1))[0]
    return f.run([compute_v], [], [d, e])


def stevd(f, d, e, compute_v=1, lwork=None, liwork=None, overwrite_d=0, overwrite_e=0):
    """``(vals, z, info)``: eigenvalues and vectors of a tridiagonal matrix."""
    compute_v = f.whole("compute_v", compute_v, 1)
    d, n = f.vector("d", d)
    f.check(n > 0, "n>0", "n", n)
    e = f.vector("e", e, max(n - 1, 1))[0]
    lwork = f.whole("lwork", lwork, 1 + 4 * n + n * n if compute_v else 1)
    f.check(lwork >= (1 + 4 * n + n * n if compute_v else 1), "lwork>=(compute_v?1+4*n+n*n:1)", "lwork", lwork)
    return f.run([compute_v], [], [d, e])


def sycon(f, a, ipiv, anorm, lower=0):
    """``(rcond, info)``: the reciprocal condition number from the result of ``sytrf``."""
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    anorm = f.real("anorm", anorm)
    ipiv = f.vector("ipiv", ipiv, n)[0]
    return f.run([lower], [anorm], [a, ipiv])


def syconv(f, a, ipiv, lower=0, way=0, overwrite_a=0):
    """``(a, e, info)``: the result of ``sytrf`` with the parts of its 2 by 2 blocks that are off the diagonal in ``e``."""
    lower = f.flag("lower", lower)
    way = f.flag("way", way)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    ipiv = f.vector("ipiv", ipiv, n)[0]
    return f.run([lower, way], [], [a, ipiv])


def syequb(f, a, lower=0):
    """``(s, scond, amax, info)``: powers of 2 that scale a symmetric matrix."""
    lower = f.flag("lower", lower)
    a, a_rows, n = f.matrix("a", a)
    f.check(a_rows == n, "shape(a,0)==shape(a,1)", "a")
    return f.run([lower], [], [a])


def syev(f, a, compute_v=1, lower=0, lwork=None, overwrite_a=0):
    """``(w, v, info)``: eigenvalues and vectors of a symmetric matrix."""
    compute_v = f.flag("compute_v", compute_v, 1)
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    lwork = f.whole("lwork", lwork, max(3 * n - 1, 1))
    f.check(lwork >= 3 * n - 1, "lwork>=3*n-1", "lwork", lwork)
    return f.run([compute_v, lower], [], [a])


def syev_lwork(f, n, lower=0):
    """The sizes of the work arrays of ``syev``, and ``info``."""
    n = f.whole("n", n)
    lower = f.flag("lower", lower)
    return f.sizes(work=34 * n)


def syevd(f, a, compute_v=1, lower=0, lwork=None, liwork=None, overwrite_a=0):
    """``(w, v, info)``: eigenvalues and vectors of a symmetric matrix."""
    compute_v = f.flag("compute_v", compute_v, 1)
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    lwork = f.whole("lwork", lwork, max(((1 + 6 * n + 2 * n * n if compute_v else 2 * n + 1)), 1))
    f.check((lwork >= (1 + 6 * n + 2 * n * n if compute_v else 2 * n + 1)) or ((n == 1) and (lwork >= 1)),
            "(lwork>=((compute_v?1+6*n+2*n*n:2*n+1)))||((n==1)&&(lwork>=1))", "lwork", lwork)
    return f.run([compute_v, lower], [], [a])


def syevd_lwork(f, n, compute_v=1, lower=0):
    """The sizes of the work arrays of ``syevd``, and ``info``."""
    n = f.whole("n", n)
    lower = f.flag("lower", lower)
    compute_v = f.flag("compute_v", compute_v, 1)
    return f.sizes(work=max(34 * n, 1 + 6 * n + 2 * n * n) if compute_v else 34 * n, iwork=3 + 5 * n if compute_v else
                   1)


def syevr(f, a, compute_v=1, range="A", lower=0, vl=0.0, vu=1.0, il=1, iu=None, abstol=0.0, lwork=None, liwork=None,
          overwrite_a=0):
    """``(w, z, m, isuppz, info)``: some or all eigenvalues and vectors of a symmetric matrix."""
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    compute_v = f.flag("compute_v", compute_v, 1)
    lower = f.flag("lower", lower)
    vl = f.real("vl", vl, 0.0)
    abstol = f.real("abstol", abstol, 0.0)
    range = f.letter("range", range, "a")
    f.check(range in ("a", "v", "i"), "range=='A'||range=='V'||range=='I'", "range", range)
    vu = f.real("vu", vu, 1.0)
    f.check(vu >= vl, "vu>=vl", "vu", vu)
    il = f.whole("il", il, 1)
    f.check(il >= 1 and il <= n, "il>=1&&il<=n", "il", il)
    iu = f.whole("iu", iu, n)
    f.check(n >= iu >= il, "n>=iu&&iu>=il", "iu", iu)
    lwork = f.whole("lwork", lwork, max(26 * n, 1))
    f.check(lwork >= (1 if n <= 1 else max(1, 26 * n)) or lwork == -1, "lwork>=(n<=1?1:max(1,26*n))||lwork==-1",
            "lwork", lwork)
    return f.run([compute_v, range, lower, il, iu], [vl, vu, abstol], [a])


def syevr_lwork(f, n, lower=0):
    """The sizes of the work arrays of ``syevr``, and ``info``."""
    n = f.whole("n", n)
    lower = f.flag("lower", lower)
    return f.sizes(work=38 * n, iwork=10 * n)


def syevx(f, a, compute_v=1, range="A", lower=0, vl=0.0, vu=1.0, il=1, iu=None, abstol=0.0, lwork=None,
          overwrite_a=0):
    """``(w, z, m, ifail, info)``: some or all eigenvalues and vectors of a symmetric matrix."""
    compute_v = f.flag("compute_v", compute_v, 1)
    lower = f.flag("lower", lower)
    vl = f.real("vl", vl, 0.0)
    abstol = f.real("abstol", abstol, 0.0)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    range = f.letter("range", range, "a")
    f.check(range in ("a", "v", "i"), "range=='A'||range=='V'||range=='I'", "range", range)
    il = f.whole("il", il, 1)
    f.check(il >= 1 and il <= n, "il>=1&&il<=n", "il", il)
    iu = f.whole("iu", iu, n)
    f.check(n >= iu >= il, "n>=iu&&iu>=il", "iu", iu)
    vu = f.real("vu", vu, 1.0)
    f.check(vu > vl, "vu>vl", "vu", vu)
    lwork = f.whole("lwork", lwork, max(8 * n, 1))
    f.check(lwork >= 1 or lwork == -1, "lwork>=1||lwork==-1", "lwork", lwork)
    return f.run([compute_v, range, lower, il, iu], [vl, vu, abstol], [a])


def syevx_lwork(f, n, lower=0):
    """The sizes of the work arrays of ``syevx``, and ``info``."""
    n = f.whole("n", n)
    lower = f.flag("lower", lower)
    return f.sizes(work=35 * n)


def sygst(f, a, b, itype=1, lower=0, overwrite_a=0):
    """``(c, info)``: the standard form of a symmetric eigenproblem with the Cholesky factor ``b``."""
    itype = f.whole("itype", itype, 1)
    f.check(itype in (1, 2, 3), "itype==1||itype==2||itype==3", "itype", itype)
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    b = f.matrix("b", b, n, n)[0]
    f.check(a_cols == n, "shape(a,1)==n", "a")
    return f.run([itype, lower], [], [a, b])


def sygv(f, a, b, itype=1, jobz="V", uplo="L", lwork=None, overwrite_a=0, overwrite_b=0):
    """``(w, v, info)``: eigenvalues and vectors of a symmetric pencil."""
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    itype = f.whole("itype", itype, 1)
    f.check(itype > 0 or itype < 4, "itype>0||itype<4", "itype", itype)
    jobz = f.letter("jobz", jobz, "v")
    f.check(jobz in ("n", "v"), "jobz=='N'||jobz=='V'", "jobz", jobz)
    uplo = f.letter("uplo", uplo, "l")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    b, b_rows, b_cols = f.matrix("b", b, n, n)
    f.check(b_rows == n, "shape(b,0)==n", "b")
    f.check(b_rows == b_cols, "shape(b,0)==shape(b,1)", "b")
    lwork = f.whole("lwork", lwork, max(3 * n - 1, 1))
    f.check(lwork > 0 or lwork == -1, "lwork>0||lwork==-1", "lwork", lwork)
    return f.run([itype, jobz, uplo], [], [a, b])


def sygv_lwork(f, n, uplo="L"):
    """The sizes of the work arrays of ``sygv``, and ``info``."""
    n = f.whole("n", n)
    uplo = f.letter("uplo", uplo, "l")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    return f.sizes(work=34 * n)


def sygvd(f, a, b, itype=1, jobz="V", uplo="L", lwork=None, liwork=None, overwrite_a=0, overwrite_b=0):
    """``(w, v, info)``: eigenvalues and vectors of a symmetric pencil."""
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    itype = f.whole("itype", itype, 1)
    f.check(itype > 0 or itype < 4, "itype>0||itype<4", "itype", itype)
    jobz = f.letter("jobz", jobz, "v")
    f.check(jobz in ("n", "v"), "jobz=='N'||jobz=='V'", "jobz", jobz)
    uplo = f.letter("uplo", uplo, "l")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    b, b_rows, b_cols = f.matrix("b", b, n, n)
    f.check(b_rows == n, "shape(b,0)==n", "b")
    f.check(b_rows == b_cols, "shape(b,0)==shape(b,1)", "b")
    lwork = f.whole("lwork", lwork, 2 * n + 1 if jobz == "n" else 1 + 6 * n + 2 * n * n)
    f.check(lwork > 0 or lwork == -1, "lwork>0||lwork==-1", "lwork", lwork)
    return f.run([itype, jobz, uplo], [], [a, b])


def sygvx(f, a, b, itype=1, jobz="V", range="A", uplo="L", vl=0.0, vu=1.0, il=1, iu=None, abstol=0.0, lwork=None,
          overwrite_a=0, overwrite_b=0):
    """``(w, z, m, ifail, info)``: some or all eigenvalues and vectors of a symmetric pencil."""
    itype = f.whole("itype", itype, 1)
    f.check(itype > 0 or itype < 4, "itype>0||itype<4", "itype", itype)
    jobz = f.letter("jobz", jobz, "v")
    f.check(jobz in ("n", "v"), "jobz=='N'||jobz=='V'", "jobz", jobz)
    uplo = f.letter("uplo", uplo, "l")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    il = f.whole("il", il, 1)
    vl = f.real("vl", vl, 0.0)
    abstol = f.real("abstol", abstol, 0.0)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    range = f.letter("range", range, "a")
    f.check(range in ("a", "v", "i"), "range=='A'||range=='V'||range=='I'", "range", range)
    iu = f.whole("iu", iu, n)
    vu = f.real("vu", vu, 1.0)
    f.check(vu > vl, "vu>vl", "vu", vu)
    lwork = f.whole("lwork", lwork, max(8 * n, 1))
    f.check(lwork >= 1 or lwork == -1, "lwork>=1||lwork==-1", "lwork", lwork)
    b, b_rows, b_cols = f.matrix("b", b, n, n)
    f.check(b_rows == n, "shape(b,0)==n", "b")
    f.check(b_rows == b_cols, "shape(b,0)==shape(b,1)", "b")
    return f.run([itype, jobz, range, uplo, il, iu], [vl, vu, abstol], [a, b])


def sygvx_lwork(f, n, uplo="L"):
    """The sizes of the work arrays of ``sygvx``, and ``info``."""
    n = f.whole("n", n)
    uplo = f.letter("uplo", uplo, "l")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    return f.sizes(work=35 * n)


def sysv(f, a, b, lwork=None, lower=0, overwrite_a=0, overwrite_b=0):
    """The factorization, ``ipiv``, the solution for a symmetric matrix, and ``info``."""
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    b, b_rows, _ = f.matrix("b", b, n)
    f.check(b_rows == n, "shape(b,0)==n", "b")
    lwork = f.whole("lwork", lwork, max(n, 1))
    f.check(lwork >= 1 or lwork == -1, "lwork>=1||lwork==-1", "lwork", lwork)
    return f.run([lower], [], [a, b])


def sysv_lwork(f, n, lower=0):
    """The sizes of the work arrays of ``sysv``, and ``info``."""
    n = f.whole("n", n)
    lower = f.flag("lower", lower)
    return f.sizes(work=32 * n)


def sysvx(f, a, b, af=None, ipiv=None, lwork=None, factored=0, lower=0, overwrite_a=0, overwrite_b=0):
    """``sysv`` with condition number and error bounds."""
    factored = f.flag("factored", factored)
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    af = f.maybe("af", af, n, n)
    ipiv = f.maybe("ipiv", ipiv, n)
    b = f.matrix("b", b, n)[0]
    lwork = f.whole("lwork", lwork, max(3 * n, 1))
    if f.is_real:
        f.check(lwork >= 3 * n or lwork == -1, "lwork>=3*n||lwork==-1", "lwork", lwork)
    else:
        f.check(lwork >= 2 * n or lwork == -1, "lwork>=2*n||lwork==-1", "lwork", lwork)
    return f.run([factored, lower], [], [a, b, af, ipiv])


def sysvx_lwork(f, n, lower=0):
    """The sizes of the work arrays of ``sysvx``, and ``info``."""
    n = f.whole("n", n)
    lower = f.flag("lower", lower)
    return f.sizes(work=32 * n)


def sytf2(f, a, lower=0, overwrite_a=0):
    """``sytrf``."""
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    f.check(a_cols == n, "shape(a,1)==n", "a")
    return f.run([lower], [], [a])


def sytrd(f, a, lower=0, lwork=None, overwrite_a=0):
    """``(c, d, e, tau, info)``: the tridiagonal form, and the reflectors that lead to it."""
    lower = f.flag("lower", lower)
    a, a_rows, n = f.matrix("a", a)
    f.check(a_rows == n, "shape(a,0)==shape(a,1)", "a")
    if n == 0:
        raise ValueError("a: an empty matrix has no tridiagonal form, whose e would have the size -1")
    lwork = f.whole("lwork", lwork, max(n, 1))
    f.check(lwork >= 1 or lwork == -1, "lwork>=1||lwork==-1", "lwork", lwork)
    return f.run([lower], [], [a])


def sytrd_lwork(f, n, lower=0):
    """The sizes of the work arrays of ``sytrd``, and ``info``."""
    n = f.whole("n", n)
    lower = f.flag("lower", lower)
    return f.sizes(work=32 * n)


def sytrf(f, a, lower=0, lwork=None, overwrite_a=0):
    """``(ldu, ipiv, info)``: the factorization of a symmetric matrix with 1 by 1 and 2 by 2 pivots."""
    lower = f.flag("lower", lower)
    a, n, a_cols = f.matrix("a", a)
    lwork = f.whole("lwork", lwork, max(n, 1))
    f.check(lwork >= n or lwork == -1, "lwork>=n||lwork==-1", "lwork", lwork)
    f.check(a_cols == n, "shape(a,1)==n", "a")
    return f.run([lower], [], [a])


def sytrf_lwork(f, n, lower=0):
    """The sizes of the work arrays of ``sytrf``, and ``info``."""
    n = f.whole("n", n)
    lower = f.flag("lower", lower)
    return f.sizes(work=32 * n)


def sytri(f, a, ipiv, lower=0, overwrite_a=0):
    """``(inv_a, info)``: the inverse from the result of ``sytrf``."""
    lower = f.flag("lower", lower)
    a, _, n = f.matrix("a", a)
    ipiv = f.vector("ipiv", ipiv, n)[0]
    return f.run([lower], [], [a, ipiv])


def sytrs(f, a, ipiv, b, lower=0, overwrite_b=0):
    """``(x, info)``: the solution from the result of ``sytrf``."""
    a, a_rows, n = f.matrix("a", a)
    f.check((max(1, a_rows) >= n >= 0), "(lda>=n)&&(n>=0)", "a")
    b, b_rows, _ = f.matrix("b", b)
    lower = f.flag("lower", lower)
    f.check(n >= 0, "n>=0", "n", n)
    ldb = max(1, b_rows)
    f.check(ldb >= n, "ldb>=n", "ldb", ldb)
    ipiv = f.vector("ipiv", ipiv, n)[0]
    return f.run([lower], [], [a, ipiv, b])


def tbtrs(f, ab, b, uplo="U", trans="N", diag="N", overwrite_b=0):
    """``(x, info)``: the solution of ``op(a)@x = b`` for a triangular band matrix."""
    ab, _, ab_cols = f.matrix("ab", ab)
    b, b_rows, b_cols = f.matrix("b", b)
    uplo = f.letter("uplo", uplo, "u")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    n = max(1, ab_cols)
    ldb = max(1, b_rows)
    f.check(ldb >= n, "ldb>=n", "ldb", ldb)
    nrhs = max(1, b_cols)
    trans = f.letter("trans", trans, "n")
    f.check(trans in ("n", "t", "c"), "trans=='N'||trans=='T'||trans=='C'", "trans", trans)
    diag = f.letter("diag", diag, "n")
    f.check(diag in ("n", "u"), "diag=='N'||diag=='U'", "diag", diag)
    f.check(ab_cols == n, "shape(ab,1)==n", "ab")
    f.check(b_cols == nrhs, "shape(b,1)==nrhs", "b")
    return f.run([uplo, trans, diag], [], [ab, b])


def tfsm(f, alpha, a, b, transr="N", side="L", uplo="U", trans="N", diag="N", overwrite_b=0):
    """``trsm`` for a triangle in rectangular full packed storage."""
    side = f.letter("side", side, "l")
    f.check(side in ("l", "r"), "side=='L'||side=='R'", "side", side)
    uplo = f.letter("uplo", uplo, "u")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    alpha = f.number("alpha", alpha)
    a, nt = f.vector("a", a)
    b, m, n = f.matrix("b", b)
    f.check(nt == (m * (m + 1) // 2) if side == "l" else nt == (n * (n + 1) // 2),
            "side=='L'?nt==(m*(m+1)/2):nt==(n*(n+1)/2)", "nt", nt)
    transr = f.letter("transr", transr, "n")
    f.check(transr in ("n", f.adjoint), f"transr=='N'||transr=='{f.adjoint.upper()}'", "transr", transr)
    trans = f.letter("trans", trans, "n")
    f.check(trans in ("n", f.adjoint), f"trans=='N'||trans=='{f.adjoint.upper()}'", "trans", trans)
    diag = f.letter("diag", diag, "n")
    f.check(diag in ("u", "n"), "diag=='U'||diag=='N'", "diag", diag)
    return f.run([transr, side, uplo, trans, diag], [alpha], [a, b])


def tfttp(f, n, arf, transr="N", uplo="U"):
    """``(ap, info)``: from rectangular full packed to packed storage."""
    uplo = f.letter("uplo", uplo, "u")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    arf, nt = f.vector("arf", arf)
    transr = f.letter("transr", transr, "n")
    f.check(transr in ("n", f.adjoint), f"transr=='N'||transr=='{f.adjoint.upper()}'", "transr", transr)
    f.check(nt == (n * (n + 1) // 2), "nt==(n*(n+1)/2)", "nt", nt)
    return f.run([n, transr, uplo], [], [arf])


def tfttr(f, n, arf, transr="N", uplo="U"):
    """``(a, info)``: from rectangular full packed to full storage."""
    uplo = f.letter("uplo", uplo, "u")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    arf, nt = f.vector("arf", arf)
    transr = f.letter("transr", transr, "n")
    f.check(transr in ("n", f.adjoint), f"transr=='N'||transr=='{f.adjoint.upper()}'", "transr", transr)
    f.check(nt == (n * (n + 1) // 2), "nt==(n*(n+1)/2)", "nt", nt)
    return f.run([n, transr, uplo], [], [arf])


def tgexc(f, a, b, q, z, ifst, ilst, wantq=1, wantz=1, lwork=None, overwrite_a=0, overwrite_b=0, overwrite_q=0,
          overwrite_z=0):
    """A pencil in Schur form with the eigenvalue at ``ifst`` moved to ``ilst``."""
    wantq = f.flag("wantq", wantq, 1)
    wantz = f.flag("wantz", wantz, 1)
    a, _, n = f.matrix("a", a)
    ifst = f.whole("ifst", ifst)
    ilst = f.whole("ilst", ilst)
    b = f.matrix("b", b, None, n)[0]
    q = f.matrix("q", q, None, n)[0]
    z = f.matrix("z", z, None, n)[0]
    lwork = f.whole("lwork", lwork, max(4 * n + 16, 1))
    f.check(lwork == -1 or lwork >= 4 * n + 16, "lwork==-1||lwork>=4*n+16", "lwork", lwork)
    return f.run([ifst, ilst, wantq, wantz], [], [a, b, q, z], (lwork, 4 * n + 16, 4, 6))


def tgexc_complex(f, a, b, q, z, ifst, ilst, wantq=1, wantz=1, overwrite_a=0, overwrite_b=0, overwrite_q=0, overwrite_z=0):
    """A pencil in Schur form with the eigenvalue at ``ifst`` moved to ``ilst``."""
    wantq = f.flag("wantq", wantq, 1)
    wantz = f.flag("wantz", wantz, 1)
    a, _, n = f.matrix("a", a)
    ifst = f.whole("ifst", ifst)
    ilst = f.whole("ilst", ilst)
    b = f.matrix("b", b, None, n)[0]
    q = f.matrix("q", q, None, n)[0]
    z = f.matrix("z", z, None, n)[0]
    return f.run([ifst, ilst, wantq, wantz], [], [a, b, q, z])


def tgsen(f, select, a, b, q, z, ijob=4, wantq=1, wantz=1, lwork=None, liwork=None, overwrite_a=0, overwrite_b=0,
          overwrite_q=0, overwrite_z=0):
    """A pencil in Schur form with the selected eigenvalues first, and how well they are separated."""
    ijob = f.whole("ijob", ijob, 4)
    f.check(ijob >= 0 and ijob <= 5, "ijob>=0&&ijob<=5", "ijob", ijob)
    wantq = f.flag("wantq", wantq, 1)
    wantz = f.flag("wantz", wantz, 1)
    a, n, a_cols = f.matrix("a", a)
    b = f.matrix("b", b, n, n)[0]
    q = f.matrix("q", q, n, n)[0]
    z = f.matrix("z", z, n, n)[0]
    if f.is_real:
        lwork = f.whole("lwork", lwork, 4 * n + 16)
    else:
        lwork = f.whole("lwork", lwork, 1 if ijob == 0 else n + 2)
    f.check(lwork == -1 or lwork >= 1, "lwork==-1||lwork>=1", "lwork", lwork)
    select = f.vector("select", select, n)[0]
    f.check(a_cols == n, "shape(a,1)==n", "a")
    return f.run([ijob, wantq, wantz], [], [select, a, b, q, z])


def tgsen_lwork(f, select, a, ijob=4):
    """The sizes of the work arrays of ``tgsen``, and ``info``."""
    ijob = f.whole("ijob", ijob, 4)
    f.check(ijob >= 0 and ijob <= 5, "ijob>=0&&ijob<=5", "ijob", ijob)
    _, _, n = f.matrix("a", a)
    m = f.selected("select", select, n)
    pairs = 2 * m * (n - m) * (2 if ijob in (3, 5) else 1) if ijob else 0
    return f.sizes(work=max(1, 4 * n + 16 if f.is_real else 1, pairs), iwork=max(1, n + 6 if f.is_real else n + 2, pairs))


def tgsen_lwork_complex(f, select, a, b, ijob=4):
    """The sizes of the work arrays of ``tgsen``, and ``info``."""
    return tgsen_lwork(f, select, a, ijob)


def tgsyl(this, a, b, c, d, e, f, trans="N", ijob=0, lwork=None, overwrite_c=0, overwrite_f=0):
    """``(r, l, scale, dif, info)``: the solution of ``a@r - l@b = scale*c`` and ``d@r - l@e = scale*f``."""
    ijob = this.whole("ijob", ijob, 0)
    this.check(ijob >= 0 and ijob <= 4, "ijob>=0&&ijob<=4", "ijob", ijob)
    a, a_rows, m = this.matrix("a", a)
    b, b_rows, n = this.matrix("b", b)
    c = this.matrix("c", c, m, n)[0]
    d = this.matrix("d", d, m, m)[0]
    e = this.matrix("e", e, n, n)[0]
    f = this.matrix("f", f, m, n)[0]
    trans = this.letter("trans", trans, "n")
    this.check(trans in ("n", "t"), "(trans=='N')||(trans=='T')", "trans", trans)
    lwork = this.whole("lwork", lwork, max(1, 2 * m * n))
    this.check(lwork >= max(1, 2 * m * n) if (ijob in (1, 2) and (trans == "n")) else (lwork >= n or lwork == -1),
            "((ijob==1||ijob==2)&&(trans=='N'))?lwork>=max(1,2*m*n):(lwork>=n||lwork==-1)", "lwork", lwork)
    this.check(a_rows == m, "shape(a,0)==m", "a")
    this.check(b_rows == n, "shape(b,0)==n", "b")
    return this.run([trans, ijob], [], [a, b, c, d, e, f])


def tpmqrt(f, l, v, t, a, b, side="L", trans="N", overwrite_a=0, overwrite_b=0):
    """``(a, b, info)``: ``a`` over ``b``, or beside it, multiplied by the unitary matrix of ``tpqrt``."""
    t, nb, k = f.matrix("t", t)
    b, m, n = f.matrix("b", b)
    l = f.whole("l", l)
    f.check(k >= l >= 0, "k>=l&&l>=0", "l", l)
    f.check(k >= nb >= 1, "k>=nb&&nb>=1", "nb", nb)
    side = f.letter("side", side, "l")
    f.check(side in ("l", "r"), "side=='L'||side=='R'", "side", side)
    trans = f.letter("trans", trans, "n")
    f.check(trans in ("n", f.adjoint), f"trans=='N'||trans=='{f.adjoint.upper()}'", "trans", trans)
    v = f.matrix("v", v, m if side == "l" else n, k)[0]
    a = f.matrix("a", a, k if side == "l" else m, n if side == "l" else k)[0]
    return f.run([l, side, trans], [], [v, t, a, b])


def tpqrt(f, l, nb, a, b, overwrite_a=0, overwrite_b=0):
    """``(a, b, t, info)``: the QR factorization of a triangle over a trapezoid."""
    b, m, n = f.matrix("b", b)
    l = f.whole("l", l)
    f.check(min(m, n) >= l >= 0, "MIN(m,n)>=l&&l>=0", "l", l)
    nb = f.whole("nb", nb)
    f.check(n >= nb >= 1, "n>=nb&&nb>=1", "nb", nb)
    a = f.matrix("a", a, n, n)[0]
    return f.run([l, nb], [], [a, b])


def tpttf(f, n, ap, transr="N", uplo="U"):
    """``(arf, info)``: from packed to rectangular full packed storage."""
    uplo = f.letter("uplo", uplo, "u")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    ap, nt = f.vector("ap", ap)
    transr = f.letter("transr", transr, "n")
    f.check(transr in ("n", f.adjoint), f"transr=='N'||transr=='{f.adjoint.upper()}'", "transr", transr)
    f.check(nt == (n * (n + 1) // 2), "nt==(n*(n+1)/2)", "nt", nt)
    return f.run([n, transr, uplo], [], [ap])


def tpttr(f, n, ap, uplo="U"):
    """``(a, info)``: from packed to full storage."""
    uplo = f.letter("uplo", uplo, "u")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    n = f.whole("n", n)
    f.check(n >= 0, "n>=0", "n", n)
    ap, nt = f.vector("ap", ap)
    f.check(nt == (n * (n + 1) // 2), "nt==(n*(n+1)/2)", "nt", nt)
    return f.run([n, uplo], [], [ap])


def trcon(f, a, norm="1", uplo="U", diag="N"):
    """``(rcond, info)``: the reciprocal condition number of a triangular matrix."""
    norm = f.letter("norm", norm, "1")
    f.check(norm in ("1", "i", "o"), "norm=='1'||norm=='I'||norm=='O'", "norm", norm)
    uplo = f.letter("uplo", uplo, "u")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    a = f.matrix("a", a)[0]
    diag = f.letter("diag", diag, "n")
    f.check(diag in ("n", "u"), "diag=='N'||diag=='U'", "diag", diag)
    return f.run([norm, uplo, diag], [], [a])


def trexc(f, a, q, ifst, ilst, wantq=1, overwrite_a=0, overwrite_q=0):
    """``(a, q, info)``: a Schur form with the eigenvalue at ``ifst`` moved to ``ilst``."""
    wantq = f.flag("wantq", wantq, 1)
    a, _, n = f.matrix("a", a)
    ifst = f.whole("ifst", ifst)
    ilst = f.whole("ilst", ilst)
    q = f.matrix("q", q, None, n)[0]
    return f.run([ifst, ilst, wantq], [], [a, q])


def trsen(f, select, t, q, job="B", wantq=1, lwork=None, liwork=1, overwrite_t=0, overwrite_q=0):
    """A Schur form with the selected eigenvalues first, and how well they are separated."""
    job = f.letter("job", job, "b")
    f.check(job in ("n", "e", "v", "b"), "job=='N'||job=='E'||job=='V'||job=='B'", "job", job)
    wantq = f.flag("wantq", wantq, 1)
    t, n, t_cols = f.matrix("t", t)
    q = f.matrix("q", q, n, n)[0]
    lwork = f.whole("lwork", lwork, max(1, n))
    f.check(lwork == -1 or lwork >= 1, "lwork==-1||lwork>=1", "lwork", lwork)
    select = f.vector("select", select, n)[0]
    f.check(t_cols == n, "shape(t,1)==n", "t")
    return f.run([job, wantq], [], [select, t, q])


def trsen_complex(f, select, t, q, job="B", wantq=1, lwork=None, overwrite_t=0, overwrite_q=0):
    """A Schur form with the selected eigenvalues first, and how well they are separated."""
    job = f.letter("job", job, "b")
    f.check(job in ("n", "e", "v", "b"), "job=='N'||job=='E'||job=='V'||job=='B'", "job", job)
    wantq = f.flag("wantq", wantq, 1)
    t, n, t_cols = f.matrix("t", t)
    q = f.matrix("q", q, n, n)[0]
    lwork = f.whole("lwork", lwork, max(1, n))
    f.check(lwork == -1 or lwork >= 1, "lwork==-1||lwork>=1", "lwork", lwork)
    select = f.vector("select", select, n)[0]
    f.check(t_cols == n, "shape(t,1)==n", "t")
    return f.run([job, wantq], [], [select, t, q])


def trsen_lwork(f, select, t, job="B"):
    """The sizes of the work arrays of ``trsen``, and ``info``."""
    job = f.letter("job", job, "b")
    f.check(job in ("n", "e", "v", "b"), "job=='N'||job=='E'||job=='V'||job=='B'", "job", job)
    _, _, n = f.matrix("t", t)
    m = f.selected("select", select, n)
    size = max(1, n, m * (n - m) if job == "e" else 2 * m * (n - m) if job in ("v", "b") else 0)
    if f.is_real:
        return f.sizes(work=size, iwork=max(1, m * (n - m) if job in ("v", "b") else 0))
    return f.sizes(work=size)


def trsyl(f, a, b, c, trana="N", tranb="N", isgn=1, overwrite_c=0):
    """``(x, scale, info)``: the solution of ``op(a)@x + isgn*x@op(b) = scale*c`` for Schur forms."""
    isgn = f.whole("isgn", isgn, 1)
    f.check(isgn in (1, -1), "isgn==1||isgn==-1", "isgn", isgn)
    a, m, a_cols = f.matrix("a", a)
    f.check(m == a_cols, "shape(a,0)==shape(a,1)", "a")
    b, n, b_cols = f.matrix("b", b)
    f.check(n == b_cols, "shape(b,0)==shape(b,1)", "b")
    c = f.matrix("c", c, m, n)[0]
    trana = f.letter("trana", trana, "n")
    f.check(trana in ("n", "t", "c"), "trana=='N'||trana=='T'||trana=='C'", "trana", trana)
    tranb = f.letter("tranb", tranb, "n")
    f.check(tranb in ("n", "t", "c"), "tranb=='N'||tranb=='T'||tranb=='C'", "tranb", tranb)
    return f.run([trana, tranb, isgn], [], [a, b, c])


def trtri(f, c, lower=0, unitdiag=0, overwrite_c=0):
    """``(inv_c, info)``: the inverse of a triangular matrix."""
    lower = f.flag("lower", lower)
    unitdiag = f.flag("unitdiag", unitdiag)
    c, n, c_cols = f.matrix("c", c)
    f.check(n == c_cols, "shape(c,0)==shape(c,1)", "c")
    return f.run([lower, unitdiag], [], [c])


def trtrs(f, a, b, lower=0, trans=0, unitdiag=0, lda=None, overwrite_b=0):
    """``(x, info)``: the solution of ``op(a)@x = b`` for a triangular matrix."""
    lower = f.flag("lower", lower)
    trans = f.whole("trans", trans, 0)
    f.check(trans >= 0 and trans <= 2, "trans>=0&&trans<=2", "trans", trans)
    unitdiag = f.flag("unitdiag", unitdiag)
    b = f.matrix("b", b)[0]
    a, a_rows, _ = f.matrix("a", a)
    lda = f.whole("lda", lda, a_rows)
    f.check(a_rows == lda, "shape(a,0)==lda", "lda", lda)
    return f.run([lower, trans, unitdiag], [], [a, b])


def trttf(f, a, transr="N", uplo="U"):
    """``(arf, info)``: from full to rectangular full packed storage."""
    uplo = f.letter("uplo", uplo, "u")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    a, a_rows, n = f.matrix("a", a)
    f.check(a_rows == n, "shape(a,0)==shape(a,1)", "a")
    transr = f.letter("transr", transr, "n")
    f.check(transr in ("n", f.adjoint), f"transr=='N'||transr=='{f.adjoint.upper()}'", "transr", transr)
    return f.run([transr, uplo], [], [a])


def trttp(f, a, uplo="U"):
    """``(ap, info)``: from full to packed storage."""
    uplo = f.letter("uplo", uplo, "u")
    f.check(uplo in ("u", "l"), "uplo=='U'||uplo=='L'", "uplo", uplo)
    a, a_rows, n = f.matrix("a", a)
    f.check(a_rows == n, "shape(a,0)==shape(a,1)", "a")
    return f.run([uplo], [], [a])


def tzrzf(f, a, lwork=None, overwrite_a=0):
    """``(rz, tau, info)``: the RZ factorization of an upper trapezoidal matrix."""
    a, m, n = f.matrix("a", a)
    f.check(n >= m, "shape(a,1)>=shape(a,0)", "a")
    lwork = f.whole("lwork", lwork, max(m, 1))
    f.check(lwork >= m, "lwork>=m", "lwork", lwork)
    return f.run([], [], [a])


def tzrzf_lwork(f, m, n):
    """The sizes of the work arrays of ``tzrzf``, and ``info``."""
    m = f.whole("m", m)
    n = f.whole("n", n)
    return f.sizes(work=32 * m)


def uncsd(f, x11, x12, x21, x22, compute_u1=1, compute_u2=1, compute_v1t=1, compute_v2t=1, trans=0, signs=0,
          lwork=None, lrwork=None, overwrite_x11=0, overwrite_x12=0, overwrite_x21=0, overwrite_x22=0):
    """The CS decomposition of a unitary matrix in four blocks."""
    compute_u1 = f.flag("compute_u1", compute_u1, 1)
    compute_u2 = f.flag("compute_u2", compute_u2, 1)
    compute_v1t = f.flag("compute_v1t", compute_v1t, 1)
    compute_v2t = f.flag("compute_v2t", compute_v2t, 1)
    trans = f.flag("trans", trans)
    signs = f.flag("signs", signs)
    x11, p, q = f.matrix("x11", x11)
    x22, mmp, mmq = f.matrix("x22", x22)
    m = p + mmp
    f.check(p + mmp == q + mmq, "p+mmp==q+mmq", "m", m)
    x12, x12_rows, x12_cols = f.matrix("x12", x12, p, mmq)
    f.check(mmq == x12_cols or p == x12_rows, "mmq==shape(x12,1)||p==shape(x12,0)", "x12")
    x21, x21_rows, x21_cols = f.matrix("x21", x21, mmp, q)
    f.check(mmp == x21_rows or q == x21_cols, "mmp==shape(x21,0)||q==shape(x21,1)", "x21")
    lwork = f.whole("lwork", lwork, 2 * m + max(1, max(mmp, mmq)) + 1)
    f.check(lwork == -1 or lwork > 0, "lwork==-1||lwork>0", "lwork", lwork)
    return f.run([compute_u1, compute_u2, compute_v1t, compute_v2t, trans, signs], [], [x11, x12, x21, x22])


def uncsd_lwork(f, m, p, q):
    """The sizes of the work arrays of ``uncsd``, and ``info``."""
    m = f.whole("m", m)
    p = f.whole("p", p)
    q = f.whole("q", q)
    return f.sizes(work=2 + 32 * m, rwork=17 * max(1, q) + 5 * max(1, q - 1) + 1)


def unghr(f, a, tau, lo=0, hi=None, lwork=None, overwrite_a=0):
    """``(ht, info)``: the unitary matrix from the result of ``gehrd``."""
    a, n, a_cols = f.matrix("a", a)
    f.check(n == a_cols, "shape(a,0)==shape(a,1)", "a")
    lo = f.whole("lo", lo, 0)
    hi = f.whole("hi", hi, n - 1)
    tau = f.vector("tau", tau, n - 1)[0]
    lwork = f.whole("lwork", lwork, max(hi - lo, 1))
    f.check(lwork >= hi - lo, "lwork>=hi-lo", "lwork", lwork)
    return f.run([lo, hi], [], [a, tau])


def unghr_lwork(f, n, lo=0, hi=None):
    """The sizes of the work arrays of ``unghr``, and ``info``."""
    n = f.whole("n", n)
    lo = f.whole("lo", lo, 0)
    hi = f.whole("hi", hi, n - 1)
    return f.sizes(work=32 * max(1, hi - lo))


def ungqr(f, a, tau, lwork=None, overwrite_a=0):
    """``(q, work, info)``: columns of the unitary matrix from the result of ``geqrf``."""
    a, _, n = f.matrix("a", a)
    tau = f.vector("tau", tau)[0]
    lwork = f.whole("lwork", lwork, max(3 * n, 1))
    f.check(lwork >= n or lwork == -1, "lwork>=n||lwork==-1", "lwork", lwork)
    return f.run([], [], [a, tau], (lwork, 32 * n, 1, 3))


def ungrq(f, a, tau, lwork=None, overwrite_a=0):
    """``(q, work, info)``: rows of the unitary matrix from the result of ``gerqf``."""
    a, m, _ = f.matrix("a", a)
    tau = f.vector("tau", tau)[0]
    lwork = f.whole("lwork", lwork, max(3 * m, 1))
    f.check(lwork >= m or lwork == -1, "lwork>=m||lwork==-1", "lwork", lwork)
    return f.run([], [], [a, tau], (lwork, 32 * m, 1, 3))


def unmqr(f, side, trans, a, tau, c, lwork, overwrite_c=0):
    """``(cq, work, info)``: a matrix multiplied by the unitary matrix of ``geqrf``."""
    side = f.letter("side", side)
    f.check(side in ("l", "r"), "side=='L'||side=='R'", "side", side)
    trans = f.letter("trans", trans)
    f.check(trans in ("n", "c"), "trans=='N'||trans=='C'", "trans", trans)
    a, _, k = f.matrix("a", a)
    c, _, n = f.matrix("c", c)
    lwork = f.whole("lwork", lwork)
    tau = f.vector("tau", tau, k)[0]
    return f.run([side, trans], [], [a, tau, c], (lwork, 32 * max(k, n), 1, 3))


def unmrz(f, a, tau, c, side="L", trans="N", lwork=None, overwrite_c=0):
    """``(cq, info)``: a matrix multiplied by the unitary matrix of ``tzrzf``."""
    a, k, nt = f.matrix("a", a)
    f.check(nt >= k, "shape(a,1)>=shape(a,0)", "a")
    c, m, n = f.matrix("c", c)
    f.check(m >= 0, "m>=0", "m", m)
    f.check(n >= 0, "n>=0", "n", n)
    tau = f.vector("tau", tau, k)[0]
    side = f.letter("side", side, "l")
    f.check(side in ("l", "r"), "side=='L'||side=='R'", "side", side)
    trans = f.letter("trans", trans, "n")
    f.check(trans in ("n", "c"), "trans=='N'||trans=='C'", "trans", trans)
    f.check((m if side == "l" else n) == nt, "(side=='L'?m:n)==nt", "nt", nt)
    lwork = f.whole("lwork", lwork, max(((n if side == "l" else m)), 1))
    f.check(lwork >= (n if side == "l" else m) or lwork == -1, "lwork>=(side=='L'?n:m)||lwork==-1", "lwork", lwork)
    return f.run([side, trans], [], [a, tau, c])


def unmrz_lwork(f, m, n, side="L", trans="N"):
    """The sizes of the work arrays of ``unmrz``, and ``info``."""
    m = f.whole("m", m)
    n = f.whole("n", n)
    side = f.letter("side", side, "l")
    f.check(side in ("l", "r"), "side=='L'||side=='R'", "side", side)
    trans = f.letter("trans", trans, "n")
    f.check(trans in ("n", "c"), "trans=='N'||trans=='C'", "trans", trans)
    return f.sizes(work=32 * (n if side == "l" else m))
