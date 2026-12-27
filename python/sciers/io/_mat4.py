"""MAT-files of version 4: matrices one after the other, each with a header of five integers and a name."""

import math
import struct
import warnings

import numers as _nm

from ..sparse import coo_array, issparse
from ._objects import ObjectArray, as_objects
from ._read import read_exactly

__all__ = ["byte_order", "listed", "variables", "write"]

_DTYPES = "f8", "f4", "i4", "i2", "u2", "u1"
_CODES = {"f8": 0, "c16": 0, "f4": 1, "c8": 1, "i4": 2, "i2": 3, "u2": 4, "u1": 5}
_FULL, _CHAR, _SPARSE = range(3)
_CLASSES = {_FULL: "double", _CHAR: "char", _SPARSE: "sparse"}
_ORDERS = {2: "VAX D-float", 3: "VAX G-float", 4: "Cray"}


def byte_order(head):
    """The order of the bytes of a file that starts with the four bytes ``head``."""
    return "<" if 0 <= struct.unpack("<i", head)[0] <= 5000 else ">"


def _headers(f, order):
    """The name, dtype, class, shape and whether it is complex of each matrix, with ``f`` at its elements."""
    position = 0
    while True:
        f.seek(position)
        if not f.read(1):
            return
        f.seek(position)
        kind, rows, cols, imaginary, length = struct.unpack(order + "5i", read_exactly(f, 20))
        if not 0 <= kind <= 5000:
            raise ValueError("Mat 4 mopt wrong format, byteswapping problem?")
        machine, zero, code, kind = kind // 1000, kind // 100 % 10, kind // 10 % 10, kind % 10
        if machine > 1:
            warnings.warn(f"We do not support byte ordering '{_ORDERS.get(machine, machine)}'; returned data may be "
                          "corrupt", UserWarning, skip_file_prefixes=(__file__.rpartition("/")[0],))
        if zero:
            raise ValueError("O in MOPT integer should be 0, wrong format?")
        if code >= len(_DTYPES) or rows < 0 or cols < 0:
            raise ValueError("The header of a matrix is not that of a MAT-file of version 4.")
        name = bytes(read_exactly(f, length)).strip(b"\0").decode("latin1")
        dtype = _nm.dtype(order + _DTYPES[code])
        # The third column of a complex sparse matrix is not in ``imaginary``, but in the shape.
        is_complex = imaginary == 1 and kind != _SPARSE
        yield name, dtype, kind, (rows, cols), is_complex
        position += 20 + length + rows * cols * dtype.itemsize * (1 + is_complex)


def _numbers(f, dtype, shape, name):
    try:
        data = read_exactly(f, math.prod(shape) * dtype.itemsize)
    except OSError:
        raise ValueError(f"Not enough bytes to read matrix '{name}'; is this a badly-formed file? Consider listing "
                         "matrices with `whosmat` and loading named matrices with `variable_names` kwarg to "
                         "`loadmat`") from None
    return _nm.frombuffer(data, dtype).reshape(shape[::-1]).T


def _sparse(table):
    """The matrix of a table with the row, column and value of each entry, and the shape in the last row."""
    if table.shape[1] not in (3, 4) or not table.shape[0]:
        raise ValueError(f"A sparse matrix has the wrong shape, {table.shape}.")
    shape = int(table[-1, 0]), int(table[-1, 1])
    row, col = (table[:-1, k].astype("int32") - 1 for k in (0, 1))
    data = table[:-1, 2].astype("float64")
    if table.shape[1] == 4:
        data = data + 1j * table[:-1, 3]
    return coo_array((data, (row, col)), shape)


def variables(f, options, names):
    """The matrices of ``f`` with the names in the list ``names``, or all if it is ``None``."""
    found = {}
    for name, dtype, kind, shape, is_complex in _headers(f, options.byte_order):
        if names is not None and name not in names:
            continue
        if kind not in _CLASSES:
            raise TypeError(f"No reader for class code {kind}")
        x = _numbers(f, dtype, shape, name)
        if kind == _SPARSE:
            x = _sparse(x)
        else:
            if is_complex:
                x = x + 1j * _numbers(f, dtype, shape, name)
            if kind == _CHAR:
                x = _nm.ascontiguousarray(x.astype("u1").astype("u4")).view("U1")
                x = options.strings(x)
            x = options.squeezed(x)
        found[name] = x
        if names is not None:
            names.remove(name)
            if not names:
                break
    return found


def listed(f, options):
    """The name, shape and class of each matrix."""
    found = []
    for name, dtype, kind, shape, _ in _headers(f, options.byte_order):
        if kind not in _CLASSES:
            raise TypeError(f"No reader for class code {kind}")
        if kind == _CHAR and options.chars_as_strings:
            shape = shape[:-1]
        elif kind == _SPARSE:
            rows, cols = shape
            if rows and cols:
                f.seek((rows - 1) * dtype.itemsize, 1)
                last = [read_exactly(f, dtype.itemsize)]
                f.seek((rows - 1) * dtype.itemsize, 1)
                last.append(read_exactly(f, dtype.itemsize))
                shape = tuple(int(_nm.frombuffer(x, dtype)[0]) for x in last)
            else:
                shape = ()
        found.append((name, options.shape(shape), _CLASSES[kind]))
    return found


def _two_dimensional(x, options):
    shape = options.dims(x)
    if len(shape) > 2:
        raise ValueError("Matlab 4 files cannot save arrays with more than 2 dimensions")
    return x.reshape(shape)


def write(f, name, x, options):
    """Writes the matrix ``x`` to ``f``."""
    kind = _FULL
    if issparse(x):
        kind, a = _SPARSE, x.tocoo()
        columns = [a.row + 1, a.col + 1, a.data.real, *([a.data.imag] if a.dtype.kind == "c" else [])]
        x = _nm.zeros((a.nnz + 1, len(columns)))
        for k, column in enumerate(columns):
            x[:-1, k] = column
        x[-1, :2] = a.shape
    else:
        if not isinstance(x, ObjectArray) and getattr(getattr(x, "dtype", None), "hasobject", False):
            x = as_objects(x)
        if isinstance(x, (ObjectArray, dict)):
            raise TypeError("Cannot save object arrays in Mat4")
        x = _nm.asarray(x)
        if x.dtype.kind == "V":
            raise TypeError("Cannot save void type arrays")
        if x.dtype.kind in "US":
            kind = _CHAR
            characters = options.characters(x)
            # Single characters are not strings along another axis.
            x = characters if characters.shape[-1] > 1 or x.ndim < 1 else characters[..., 0]
            if x.dtype.kind == "U":
                shape = x.shape
                x = _nm.frombuffer("".join(x.ravel().tolist()).encode("latin1"), "u1").reshape(shape)
            x = x.view("u1")
        x = _two_dimensional(x, options)
        if x.dtype.str[1:] not in _CODES:
            x = x.astype("c16" if x.dtype.kind == "c" else "f8")
    is_complex, code = x.dtype.kind == "c", _CODES[x.dtype.str[1:]]
    text = name.encode("latin1") + b"\0"
    f.write(struct.pack("<5i", 10 * code + kind, *x.shape, is_complex, len(text)) + text)
    for part in (x.real, x.imag) if is_complex else (x,):
        f.write(part.astype(part.dtype.newbyteorder("<"), copy=False).tobytes("F"))
