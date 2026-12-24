"""Sparse factorizations and direct solvers."""

from warnings import catch_warnings, simplefilter, warn

import numers as np

from ..._sciers import _sparse_direct as _d
from .._base import SparseEfficiencyWarning, issparse
from .._construct import eye_array
from .._csc import csc_array
from .._csr import csr_array
from .._sputils import get_index_dtype

__all__ = [
    "MatrixRankWarning",
    "SuperLU",
    "factorized",
    "inv",
    "is_sptriangular",
    "spbandwidth",
    "spilu",
    "splu",
    "spsolve",
    "spsolve_triangular",
    "use_solver",
]


class MatrixRankWarning(UserWarning):
    """Warning for exactly singular matrices."""


def use_solver(**kwargs):
    """Select the sparse direct solver. There is one, so both values of ``useUmfpack`` use it."""


# The options of SuperLU: their names, and the values that those which are names can have.
_NAMES = {
    "ColPerm": ("NATURAL", "MMD_ATA", "MMD_AT_PLUS_A", "COLAMD", "METIS_AT_PLUS_A", "PARMETIS", "METIS_ATA", "ZOLTAN",
                "MY_PERMC"),
    "Fact": ("DOFACT", "SamePattern", "SamePattern_SameRowPerm", "FACTORED"),
    "Trans": ("NOTRANS", "TRANS", "CONJ"),
    "IterRefine": ("NOREFINE", "SINGLE", "DOUBLE", "EXTRA"),
    "RowPerm": ("NOROWPERM", "LargeDiag_MC64", "LargeDiag_HWPM", "MY_PERMR"),
    "ILU_Norm": ("ONE_NORM", "TWO_NORM", "INF_NORM"),
    "ILU_MILU": ("SILU", "SMILU_1", "SMILU_2", "SMILU_3"),
}
_BOOLEANS = ("Equil", "PivotGrowth", "ConditionNumber", "SymmetricMode", "PrintStat", "ReplaceTinyPivot",
             "SolveInitialized", "RefineInitialized")
_NUMBERS = ("DiagPivotThresh", "ILU_DropTol", "ILU_FillTol", "ILU_FillFactor", "PanelSize", "Relax")
_DROP_RULES = {"BASIC": 0x1, "PROWS": 0x2, "COLUMN": 0x4, "AREA": 0x8, "SECONDARY": 0xE, "DYNAMIC": 0x10,
               "INTERP": 0x100}


def _plain(name):
    """Names are compared without case, underscores and spaces."""
    if isinstance(name, bytes):
        name = name.decode("ascii")
    return "".join(name.split()).replace("_", "").lower()


def _name(option, value):
    names = _NAMES[option]
    if isinstance(value, int):
        if 0 <= value < len(names):
            return names[value]
    elif isinstance(value, str | bytes):
        for name in names:
            if _plain(name) == _plain(value):
                return name
    raise ValueError(f"invalid value for '{option}' parameter")


def _drop_rule(value):
    if isinstance(value, int):
        return value
    if isinstance(value, str | bytes):
        value = value.split("," if isinstance(value, str) else b",")
    rule = 0
    for item in value:
        found = [bit for name, bit in _DROP_RULES.items() if _plain(name) == _plain(item)]
        if not found:
            raise ValueError("invalid value for 'ILU_DropRule' parameter")
        rule |= found[0]
    return rule


def _factorize(A, ilu, options):
    """The factors of the matrix whose compressed columns are the arrays of ``A``, which is CSC, or CSR for those of
    its transpose.
    """
    used = {"ColPerm": "COLAMD", "DiagPivotThresh": 0.1 if ilu else 1.0, "ILU_DropRule": 0x9, "ILU_DropTol": 1e-4,
            "ILU_FillFactor": 10.0, "ILU_MILU": "SILU"}
    for key, value in options.items():
        if key not in (*_NAMES, *_BOOLEANS, *_NUMBERS, "ILU_DropRule"):
            raise TypeError(f"'{key}' is an invalid keyword argument for this function")
        if value is None:
            continue
        if key in _NAMES:
            value = _name(key, value)
        elif key in _BOOLEANS:
            if not isinstance(value, bool):
                raise ValueError("value not a boolean")
        elif key == "ILU_DropRule":
            value = _drop_rule(value)
        else:
            value = float(value)
        used[key] = value
    column_order = used["ColPerm"]
    if column_order not in ("NATURAL", "MMD_ATA", "MMD_AT_PLUS_A", "COLAMD"):
        raise NotImplementedError(f"ColPerm={column_order!r} is not supported")
    drop = None
    if ilu:
        rule = used["ILU_DropRule"]
        if rule & ~(0x1 | 0x4 | 0x8):
            raise NotImplementedError("of the drop rules only 'basic', 'column' and 'area' are supported")
        if used["ILU_MILU"] != "SILU":
            raise NotImplementedError("modified ILU (ILU_MILU) is not supported")
        tol = used["ILU_DropTol"] if rule & 0x1 else 0.0
        drop = (tol, used["ILU_FillFactor"], bool(rule & 0x4), bool(rule & 0x8))
    return _d.splu(A.shape[0], A.indptr, A.indices, A.data, column_order, used["DiagPivotThresh"], drop)


class SuperLU:
    """The LU factorization ``Pr A Pc = L U`` of a sparse matrix, as `splu` and `spilu` return it."""

    def __init__(self, lu, shape, dtype):
        self._lu, self._shape, self._dtype = lu, shape, dtype
        self._factors = {}

    @property
    def shape(self):
        return self._shape

    @property
    def nnz(self):
        """The stored entries of ``L`` and ``U``."""
        return self._lu.nnz

    @property
    def perm_r(self):
        """Row ``i`` of ``A`` is row ``perm_r[i]`` of ``L U``."""
        return self._lu.perm_r()

    @property
    def perm_c(self):
        """Column ``j`` of ``A`` is column ``perm_c[j]`` of ``L U``."""
        return self._lu.perm_c()

    def _factor(self, name):
        if name not in self._factors:
            indptr, indices, data = getattr(self._lu, name)()
            self._factors[name] = csc_array((data, indices, indptr), shape=self._shape)
        return self._factors[name]

    @property
    def L(self):
        """The unit lower triangular factor."""
        return self._factor("l")

    @property
    def U(self):
        """The upper triangular factor."""
        return self._factor("u")

    def solve(self, rhs, trans="N"):
        """Solve ``A x = rhs``, or with ``trans`` 'T' or 'H' the system of the transpose or of its conjugate."""
        b = np.asarray(rhs)
        if not isinstance(trans, str) or trans.upper() not in ("N", "T", "H"):
            raise ValueError("trans must be N, T, or H")
        if not np.can_cast(b.dtype, self._dtype, "safe"):
            raise TypeError(f"Cannot cast array data from {b.dtype!r} to {self._dtype!r} according to the rule 'safe'")
        if b.ndim == 0:
            raise ValueError("object of too small depth for desired array")
        if b.ndim > 2:
            raise ValueError("object too deep for desired array")
        return self._lu.solve(b.astype(self._dtype, copy=False), trans)


def _as_csc(A, name):
    """``A`` in CSC format, in a floating point type and without duplicates."""
    if not (issparse(A) and A.format == "csc"):
        A = csc_array(A)
        warn(f"{name} converted its input to CSC format", SparseEfficiencyWarning, stacklevel=3)
    A.sum_duplicates()
    A = A._asfptype()
    M, N = A.shape
    if M != N:
        raise ValueError("can only factor square matrices")
    return A


def splu(A, permc_spec=None, diag_pivot_thresh=None, relax=None, panel_size=None, options=None):
    """The LU decomposition of a sparse, square matrix.

    Parameters
    ----------
    A : sparse array or matrix
        The matrix, best in CSC format.
    permc_spec : str, optional
        How the columns are ordered to keep the factors sparse: ``NATURAL``, ``MMD_ATA``, ``MMD_AT_PLUS_A`` or
        ``COLAMD`` (the default).
    diag_pivot_thresh : float, optional
        The diagonal entry is the pivot if it is at least this times the largest of its column. Default 1.
    relax, panel_size : int, optional
        Tuning of SuperLU, which change nothing here.
    options : dict, optional
        Options of SuperLU by name.

    Returns
    -------
    SuperLU
    """
    A = _as_csc(A, "splu")
    given = {"DiagPivotThresh": diag_pivot_thresh, "ColPerm": permc_spec, "PanelSize": panel_size, "Relax": relax}
    given.update(options or {})
    return SuperLU(_factorize(A, False, given), A.shape, A.dtype)


def spilu(A, drop_tol=None, fill_factor=None, drop_rule=None, permc_spec=None, diag_pivot_thresh=None, relax=None,
          panel_size=None, options=None):
    """An incomplete LU decomposition of a sparse, square matrix, whose inverse approximates that of ``A``.

    Parameters
    ----------
    A : sparse array or matrix
        The matrix, best in CSC format.
    drop_tol : float, optional
        Entries smaller than this, relative to their column, are dropped. Default 1e-4.
    fill_factor : float, optional
        How many times the entries of ``A`` the factors may have. Default 10.
    drop_rule : str, optional
        Comma-separated: ``basic`` (drop by ``drop_tol``), ``column`` (``fill_factor`` bounds each column) and ``area``
        (it bounds the columns so far together). Default ``basic,area``.
    permc_spec, diag_pivot_thresh, relax, panel_size, options
        As in `splu`; ``diag_pivot_thresh`` is 0.1 by default.

    Returns
    -------
    SuperLU
    """
    A = _as_csc(A, "spilu")
    given = {"ILU_DropRule": drop_rule, "ILU_DropTol": drop_tol, "ILU_FillFactor": fill_factor,
             "DiagPivotThresh": diag_pivot_thresh, "ColPerm": permc_spec, "PanelSize": panel_size, "Relax": relax}
    given.update(options or {})
    return SuperLU(_factorize(A, True, given), A.shape, A.dtype)


def factorized(A):
    """A function that solves ``A x = b`` for a vector ``b``, with ``A`` factorized once."""
    return splu(A).solve


def spsolve(A, b, permc_spec=None, use_umfpack=True):
    """Solve the sparse linear system ``A x = b``, where ``b`` may be a vector or a matrix.

    Parameters
    ----------
    A : sparse array or matrix
        The square matrix, best in CSC or CSR format.
    b : array_like or sparse array or matrix
        The right-hand side. A matrix of one column counts as a vector.
    permc_spec : str, optional
        How the columns are ordered, as in `splu`. Only read if ``b`` is dense.
    use_umfpack : bool, optional
        Ignored: UMFPACK is not used.

    Returns
    -------
    x : ndarray or sparse array or matrix
        Sparse if ``b`` is a sparse matrix of more than one column.
    """
    if not (issparse(A) and A.format in ("csc", "csr")):
        A = csc_array(A)
        warn("spsolve requires A be CSC or CSR matrix format", SparseEfficiencyWarning, stacklevel=2)
    b_is_sparse = issparse(b)
    if not b_is_sparse:
        b = np.asarray(b)
    b_is_vector = b.ndim == 1 or (b.ndim == 2 and b.shape[1] == 1)

    A.sum_duplicates()
    A = A._asfptype()
    result_dtype = np.promote_types(A.dtype, b.dtype)
    if A.dtype != result_dtype:
        A = A.astype(result_dtype)
    if b.dtype != result_dtype:
        b = b.astype(result_dtype)

    M, N = A.shape
    if M != N:
        raise ValueError(f"matrix must be square (has shape {(M, N)})")
    if M != b.shape[0]:
        raise ValueError(f"matrix - rhs dimension mismatch ({A.shape} - {b.shape[0]})")

    if b_is_vector and b_is_sparse:
        b = b.toarray()
        b_is_sparse = False

    if not b_is_sparse:
        if b.ndim > 2:
            raise ValueError("object too deep for desired array")
        # The arrays of a CSR matrix are its transpose in compressed columns: factorize that, and solve transposed.
        try:
            lu = _factorize(A, False, {"ColPerm": permc_spec})
        except RuntimeError as error:
            if "singular" not in str(error):
                raise
            warn("Matrix is exactly singular", MatrixRankWarning, stacklevel=2)
            x = np.full(b.shape, np.nan, dtype=result_dtype)
        else:
            x = lu.solve(b, "N" if A.format == "csc" else "T")
        return x.ravel() if b_is_vector else x

    solve = factorized(A)
    if b.format != "csc":
        warn("spsolve is more efficient when sparse b is in the CSC matrix format", SparseEfficiencyWarning,
             stacklevel=2)
        b = csc_array(b)
    # The columns of x, a few at a time, without their zeros.
    data, rows, cols = [np.zeros(0, dtype=A.dtype)], [np.zeros(0, dtype=int)], [np.zeros(0, dtype=int)]
    for start in range(0, b.shape[1], 32):
        x = solve(b[:, start:start + 32].toarray())
        col, row = np.nonzero(x.T)
        data.append(x[row, col])
        rows.append(row)
        cols.append(col + start)
    index = get_index_dtype(maxval=max(b.shape))
    coords = np.concatenate(rows).astype(index), np.concatenate(cols).astype(index)
    return A.__class__((np.concatenate(data), coords), shape=b.shape, dtype=A.dtype)


def spsolve_triangular(A, b, lower=True, overwrite_A=False, overwrite_b=False, unit_diagonal=False):
    """Solve ``A x = b`` for a sparse triangular matrix ``A``.

    Parameters
    ----------
    A : sparse array or matrix
        The square matrix, best in CSR or CSC format. Only the triangle that ``lower`` says is read.
    b : array_like
        The right-hand side, a vector or a matrix.
    lower : bool, optional
        Whether ``A`` is lower or upper triangular.
    overwrite_A, overwrite_b : bool, optional
        Ignored: neither is changed.
    unit_diagonal : bool, optional
        Take the diagonal of ``A`` to be ones.
    """
    # The arrays of a CSC matrix are those of its transpose in compressed rows.
    transpose = not (issparse(A) and A.format == "csr")
    if transpose and not (issparse(A) and A.format == "csc"):
        warn("CSC or CSR matrix format is required. Converting to CSC matrix.", SparseEfficiencyWarning, stacklevel=2)
        A = csc_array(A)
    M, N = A.shape
    if M != N:
        raise ValueError(f"A must be a square matrix but its shape is {A.shape}.")
    b = np.asarray(b)
    if b.ndim not in [1, 2]:
        raise ValueError(f"b must have 1 or 2 dims but its shape is {b.shape}.")
    if M != b.shape[0]:
        raise ValueError("The size of the dimensions of A must be equal to the size of the first dimension of b but the "
                         f"shape of A is {A.shape} and the shape of b is {b.shape}.")
    result_dtype = np.promote_types(np.promote_types(A.dtype, np.float32), b.dtype)
    return _d.triangular(N, A.indptr, A.indices, A.data.astype(result_dtype, copy=False),
                         b.astype(result_dtype, copy=False), transpose, lower, unit_diagonal)


def inv(A):
    """The inverse of a sparse matrix, which is often dense."""
    if not issparse(A):
        raise TypeError("Input must be a sparse arrays")
    identity = eye_array(*A.shape, dtype=A.dtype).asformat(A.format)
    return spsolve(A, identity)


def is_sptriangular(A):
    """Whether the stored entries of a sparse matrix are all in the lower, and all in the upper, triangle."""
    if not (issparse(A) and A.format in ("csc", "csr", "coo", "dia", "dok", "lil")):
        warn("is_sptriangular needs sparse and not BSR format. Converting to CSR.", SparseEfficiencyWarning,
             stacklevel=2)
        A = csr_array(A)
    below, above = _bandwidth(A)
    return above <= 0, below <= 0


def spbandwidth(A):
    """How far below and above the main diagonal the stored entries of a sparse matrix reach."""
    if not (issparse(A) and A.format in ("csc", "csr", "coo", "dia", "dok")):
        warn("spbandwidth needs sparse format not LIL and BSR. Converting to CSR.", SparseEfficiencyWarning,
             stacklevel=2)
        A = csr_array(A)
    below, above = _bandwidth(A)
    return max(below, 0), max(above, 0)


def _bandwidth(A):
    """The largest ``i - j`` and ``j - i`` of the entries."""
    with catch_warnings():
        simplefilter("ignore", SparseEfficiencyWarning)
        if A.format == "dia":
            gap = A.offsets
        else:
            A = A.tocoo()
            gap = A.col.astype(np.int64) - A.row
    return (-int(gap.min()), int(gap.max())) if gap.size else (0, 0)
