"""Harwell-Boeing files: sparse matrices by columns, as text in the formats of Fortran."""

import re

import numers as _nm

from ..sparse import csc_array, csc_matrix
from ._matrix_market import spmatrix_warning

__all__ = ["hb_read", "hb_write"]


def _integer(text):
    try:
        return int(text)
    except ValueError:
        raise ValueError(f"Expected an int, got {text}") from None


def _header(f):
    """The lines of pointers, indices and values, the shape, and the dtype of the values."""
    lines = [f.readline().strip("\n") for _ in range(4)]
    if len(lines[0]) <= 72:
        raise ValueError(f"Expected at least 72 characters for first line, got: \n{lines[0]}")
    if len(lines[1].rstrip()) < 56:
        raise ValueError(f"Expected at least 56 characters for second line, got: \n{lines[1]}")
    counts = [_integer(lines[1][k:k + 14]) for k in range(14, 56, 14)]
    if _integer(lines[1][56:72].strip() or 0):
        raise ValueError("Only files without right hand side supported for now.")
    if len(lines[2]) < 70:
        raise ValueError(f"Expected at least 72 character for third line, got:\n{lines[2]}")
    kind = lines[2][:3].upper()
    if not re.fullmatch("[RCPI][SUHZR][AE]", kind):
        raise ValueError(f"Unrecognized format {kind}")
    if kind not in ("RUA", "IUA"):
        raise ValueError(f"Only real or integer, unsymmetric and assembled matrices supported for now (detected {kind})")
    if lines[2][3:14].strip():
        raise ValueError(f"Malformed data for third line: {lines[2]}")
    rows, cols, entries, elements = (_integer(lines[2][k:k + 14]) for k in range(14, 70, 14))
    if elements:
        raise ValueError(f"Unexpected value {elements} for nltvl (last entry of line 3)")
    if min(rows, cols, entries, *counts) < 0:
        raise ValueError("The header has a negative size.")
    formats = lines[3].split()
    if len(formats) != 3:
        raise ValueError(f"Expected 3 formats, got {formats}")
    # Only their letters matter, as the numbers of all files that SciPy reads have spaces between them.
    for text, codes in zip(formats, ("I", "I", "E" if kind[0] == "R" else "I"), strict=True):
        found = re.fullmatch(r"\(\d*(?:(I)\d+(?:\.\d+)?|(E)\d+\.\d+(?:E\d+)?)\)", text)
        if not found or (found[1] or found[2]) != codes:
            raise ValueError(f"Expected a format with {codes}, got {text}")
    return counts, (rows, cols), "float64" if kind[0] == "R" else "int64"


def _numbers(f, lines, dtype):
    text = []
    for _ in range(lines):
        text.append(f.readline())
        if not text[-1]:
            raise ValueError("Truncated file.")
    return _nm.fromstring("".join(text), dtype, sep=" ")


def hb_read(path_or_open_file, *, spmatrix=None):
    """The matrix in a Harwell-Boeing file.

    Only real and integer matrices that are assembled and not symmetric can be read, without right-hand sides.

    Parameters
    ----------
    path_or_open_file : str, path or file-like
        The file; one that is open must be open as text.
    spmatrix : bool, optional
        Whether the result is a ``csc_matrix`` or a ``csc_array``. It is a matrix with a ``DeprecationWarning`` if this
        is not given, as in SciPy.

    Returns
    -------
    csc_array or csc_matrix
        The matrix.
    """
    if not hasattr(path_or_open_file, "read"):
        with open(path_or_open_file) as f:
            return hb_read(f, spmatrix=spmatrix)
    f = path_or_open_file
    lines, shape, dtype = _header(f)
    indptr, indices, data = (_numbers(f, n, d) for n, d in zip(lines, ("int64", "int64", dtype), strict=True))
    if len(indptr) != shape[1] + 1:
        raise ValueError(f"The file has {len(indptr)} pointers for {shape[1]} columns.")
    a = csc_array((data, indices - 1, indptr - 1), shape=shape)
    a.check_format()  # the positions are in range
    if spmatrix is None:
        spmatrix_warning()
        spmatrix = True
    return csc_matrix(a) if spmatrix else a


def _format(x):
    """How many numbers a line has, its format in Fortran and that of a number in Python."""
    if x.dtype.kind == "f":
        digits = _nm.finfo(x.dtype).precision + 1
        width = digits + (9 if x.dtype.itemsize > 4 else 8)
        return 80 // width, f"({80 // width}E{width}.{digits})", f"%{width}.{digits}E"
    width = max(len(str(int(n))) for n in (x.max(initial=1), x.min(initial=0))) + 1
    return 80 // width, f"({80 // width}I{width})", f"%{width}d"


def hb_write(path_or_open_file, m, hb_info=None):
    """Writes a sparse matrix to a Harwell-Boeing file.

    Parameters
    ----------
    path_or_open_file : str, path or file-like
        The file; one that is open must be open as text.
    m : sparse array or matrix
        The matrix, of real numbers or integers.
    hb_info : None
        The formats and names in the header cannot be chosen: sciers has no public class for them, as SciPy has not.
    """
    if hb_info is not None:
        raise NotImplementedError("hb_info is not supported.")
    if not hasattr(path_or_open_file, "write"):
        with open(path_or_open_file, "w") as f:
            hb_write(f, m)
        return
    m = m.tocsc()
    if m.dtype.kind == "c":
        raise ValueError("Complex values not supported yet")
    if m.dtype.kind not in "iuf":
        raise NotImplementedError(f"type {m.dtype.kind} not implemented yet")
    values = m.data.astype("f4") if m.dtype.char == "e" else m.data
    parts, formats = [], []
    for x in m.indptr + 1, m.indices + 1, values:
        count, fortran, python = _format(x)
        numbers = x.tolist()
        lines = [numbers[k:k + count] for k in range(0, len(numbers), count)]
        parts.append([python * len(line) % tuple(line) + "\n" for line in lines])
        formats.append(fortran)
    counts = [len(part) for part in parts]
    kind = "RUA" if m.dtype.kind == "f" else "IUA"
    path_or_open_file.write(
        f"{'Default title':72}{0:<8}\n"
        + "".join(f"{n:14d}" for n in (sum(counts), *counts)) + "\n"
        + f"{kind:14}" + "".join(f"{n:14d}" for n in (*m.shape, m.nnz, 0)) + "\n"
        + f"{formats[0]:16}{formats[1]:16}{formats[2]:20}\n")
    for part in parts:
        path_or_open_file.writelines(part)
