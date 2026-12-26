"""Matrix Market files: :mod:`sciers._sciers._io` reads and writes the text."""

import io
import os
import warnings

import numers as _nm

from .._sciers import _io
from ..sparse import coo_array, coo_matrix, issparse

__all__ = ["mminfo", "mmread", "mmwrite"]

_DTYPES = {"integer": "int64", "unsigned-integer": "uint64", "real": "float64", "complex": "complex128"}
_SYMMETRIES = "general", "symmetric", "skew-symmetric", "hermitian"


def spmatrix_warning():
    """SciPy's warning for functions that give a sparse matrix unless they are asked for an array."""
    warnings.warn("The default value for `spmatrix` will change to False, as in SciPy 1.20: the result will be a sparse "
                  "array, not a matrix.",
                  DeprecationWarning, skip_file_prefixes=(os.path.dirname(__file__),))


def _open(source):
    """``source`` as a file to read, and whether it was opened here."""
    try:
        path = os.fspath(source)
    except TypeError:
        if hasattr(source, "read"):
            return source, False
        raise TypeError("Unknown source type") from None
    path = os.fsdecode(path)
    if path.endswith(".gz"):
        import gzip
        return gzip.open(path), True
    if path.endswith(".bz2"):
        import bz2
        return bz2.open(path), True
    if not os.path.exists(path):
        raise FileNotFoundError(f"The source file does not exist: {path}")
    return open(path, "rb"), True


def _encoded(text):
    return text.encode() if isinstance(text, str) else bytes(text)


def mminfo(source):
    """What the header of a Matrix Market file says.

    Parameters
    ----------
    source : str, path or file-like
        The file, which can be compressed if its name ends in ``.gz`` or ``.bz2``.

    Returns
    -------
    rows, cols, entries : int
        The shape of the matrix, and how many entries a sparse one has; ``rows * cols`` for a dense one.
    format : str
        ``"coordinate"`` or ``"array"``.
    field : str
        ``"real"``, ``"complex"``, ``"pattern"``, ``"integer"`` or ``"unsigned-integer"``.
    symmetry : str
        ``"general"``, ``"symmetric"``, ``"skew-symmetric"`` or ``"hermitian"``.
    """
    f, ours = _open(source)
    try:
        if not hasattr(f, "readline"):
            return _io.mm_header(_encoded(f.read()))
        # Up to the first line after the banner that is no comment.
        lines = [_encoded(f.readline())]
        while line := _encoded(f.readline()):
            lines.append(line)
            if (text := line.strip()) and not text.startswith(b"%"):
                break
        return _io.mm_header(b"".join(lines))
    finally:
        if ours:
            f.close()


def mmread(source, *, spmatrix=None):
    """The matrix in a Matrix Market file.

    Parameters
    ----------
    source : str, path or file-like
        The file, which can be compressed if its name ends in ``.gz`` or ``.bz2``.
    spmatrix : bool, optional
        Whether a sparse matrix is a ``coo_matrix`` or a ``coo_array``. It is a matrix with a ``DeprecationWarning`` if
        this is not given, as in SciPy.

    Returns
    -------
    Array, coo_array or coo_matrix
        Dense or sparse as the file is. If the file says that a matrix is symmetric, both sides of the diagonal are given.
    """
    f, ours = _open(source)
    try:
        text = _encoded(f.read())
    finally:
        if ours:
            f.close()
    (rows, cols, *_), arrays = _io.mm_read(text)
    if len(arrays) == 1:
        return arrays[0]
    if spmatrix is None:
        spmatrix_warning()
        spmatrix = True
    row, col, data = arrays
    return (coo_matrix if spmatrix else coo_array)((data, (row, col)), shape=(rows, cols))


def _symmetry(a):
    """The symmetry that the elements of ``a`` have."""
    rows, cols = a.shape
    if rows != cols:
        return "general"
    if a.dtype.kind == "b":
        a = a.astype("int8")
    if issparse(a):
        a = a.tocsr()
        other, same = a.T.tocsr(), lambda b: (a != b).nnz == 0
    else:
        other, same = a.T, lambda b: bool((a == b).all())
    if same(other):
        return "symmetric"
    if a.dtype.kind != "u" and same(-other) and not a.diagonal().any():
        return "skew-symmetric"
    if a.dtype.kind == "c" and same(other.conj()):
        return "hermitian"
    return "general"


def mmwrite(target, a, comment=None, field=None, precision=None, symmetry="AUTO"):
    """Writes a matrix to a Matrix Market file.

    Parameters
    ----------
    target : str, path or file-like
        The file. A name gets the ending ``.mtx`` if it has not got it.
    a : array_like or sparse array
        A dense matrix is written element by element, a sparse one by the positions of its entries.
    comment : str, optional
        Lines for the top of the file.
    field : {"real", "complex", "integer", "unsigned-integer", "pattern"}, optional
        What to convert the elements to. A ``"pattern"`` has only the positions of the entries of a sparse matrix.
    precision : int, optional
        The number of significant digits. As many as it takes to read the same numbers back if it is not given.
    symmetry : {"AUTO", "general", "symmetric", "skew-symmetric", "hermitian"} or None, optional
        If the matrix is not ``"general"``, only the elements on and below its diagonal are written. ``None`` looks at the
        elements, ``"AUTO"`` only at those of matrices with less than 100 rows and columns.
    """
    if isinstance(a, (list, tuple)) or (hasattr(a, "__array__") and not issparse(a)):
        a = _nm.asarray(a)
    if not issparse(a) and not isinstance(a, _nm.ndarray):
        raise ValueError(f"unknown matrix type: {type(a)}")
    if len(a.shape) != 2:
        raise ValueError("Only 2D arrays supported.")
    if a.dtype.kind not in "biufc":
        raise TypeError(f"Matrix Market files cannot hold elements of type {a.dtype}")
    if symmetry == "AUTO":
        symmetry = None if max(a.shape) < 100 else "general"
    symmetry = _symmetry(a) if symmetry is None else str(symmetry).lower()
    if symmetry not in _SYMMETRIES:
        raise ValueError("Invalid symmetry. Must be one of: " + ", ".join(_SYMMETRIES))
    if field not in (None, "pattern", *_DTYPES):
        raise ValueError("Invalid field.")
    if issparse(a):
        a = a.tocoo()
        data, coordinates = a.data, (a.shape, a.row, a.col)
    else:
        data, coordinates = a, None
    if field in _DTYPES:
        data = data.astype(_DTYPES[field])

    try:
        path = os.fsdecode(target)
    except TypeError:
        path = None
        if not hasattr(target, "write"):
            raise TypeError("Unknown source object") from None
        if isinstance(target, io.TextIOBase):
            raise TypeError("target stream must be open in binary mode.") from None
    digits = None if precision is None or precision < 0 else precision
    text = _io.mm_write(data, coordinates, symmetry, comment or "", digits, field == "pattern")
    if path is None:
        target.write(text)
        return
    with open(path if path.endswith(".mtx") else path + ".mtx", "wb") as f:
        f.write(text)
