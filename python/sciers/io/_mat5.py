"""MAT-files of version 5: elements with a tag of their type and size, some of which hold others.

After "MATLAB 7 MAT-File Format" of The MathWorks. Functions and opaque objects are not in it; what is known of them is
from ``scipy.io.matlab._mio5``.
"""

import io
import math
import os
import struct
import time
import warnings
import zlib

import numers as _nm

from ..sparse import csc_array, issparse
from ._objects import ObjectArray, as_cells, as_objects
from ._read import MOST_WITHOUT_BYTES, read_exactly

__all__ = ["MatReadError", "MatReadWarning", "MatWriteError", "MatWriteWarning", "MatlabFunction", "MatlabObject",
           "MatlabOpaque", "listed", "mat_struct", "simplified", "split", "variables", "write", "write_header"]

# Types of data.
_INT8, _INT32, _UINT32, _MATRIX, _COMPRESSED, _UTF8 = 1, 5, 6, 14, 15, 16
_TYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 9: "f8", 12: "i8", 13: "u8", 16: "u1",
          17: "u2", 18: "u4"}
_CODES = {"i1": 1, "u1": 2, "i2": 3, "u2": 4, "i4": 5, "u4": 6, "f4": 7, "f8": 9, "i8": 12, "u8": 13}
# Classes of arrays.
_CELL, _STRUCT, _OBJECT, _CHAR, _SPARSE = 1, 2, 3, 4, 5
_FUNCTION, _OPAQUE = 16, 17
_NUMBERS = {6: "f8", 7: "f4", 8: "i1", 9: "u1", 10: "i2", 11: "u2", 12: "i4", 13: "u4", 14: "i8", 15: "u8"}
_CLASSES = {"f8": 6, "c16": 6, "f4": 7, "c8": 7, "i1": 8, "u1": 9, "b1": 9, "i2": 10, "u2": 11, "i4": 12, "u4": 13,
            "i8": 14, "u8": 15}
_NAMES = {1: "cell", 2: "struct", 3: "object", 4: "char", 5: "sparse", 6: "double", 7: "single", 8: "int8", 9: "uint8",
          10: "int16", 11: "uint16", 12: "int32", 13: "uint32", 14: "int64", 15: "uint64", 16: "function", 17: "opaque"}
_HEADER = 128  # bytes at the start of a file
_HERE = (os.path.dirname(__file__),)


class MatReadError(Exception):
    """A MAT-file cannot be read."""


class MatWriteError(Exception):
    """A MAT-file cannot be written."""


class MatReadWarning(UserWarning):
    """Something of a MAT-file cannot be read."""


class MatWriteWarning(UserWarning):
    """Something is left out of a MAT-file."""


class mat_struct:
    """A struct of a file with ``struct_as_record=False``: its fields are attributes, and ``_fieldnames`` their names."""


class MatlabObject(ObjectArray):
    """An array of objects of a class of MATLAB, whose name is ``classname``. It is a struct array otherwise."""

    def __init__(self, input_array, classname=None):
        self.__dict__.update(as_objects(input_array).__dict__)
        self.classname = classname


class MatlabFunction(ObjectArray):
    """A function of MATLAB: a struct array."""

    def __init__(self, input_array):
        self.__dict__.update(as_objects(input_array).__dict__)


class MatlabOpaque(MatlabFunction):
    """An object whose format is not public: a struct array with its type system, class and data."""


class _Inflated:
    """The bytes of a compressed element, of which no more is unpacked than is asked for."""

    def __init__(self, f, size):
        self._f, self._left = f, size
        self._z, self._packed = zlib.decompressobj(), b""

    def read(self, n):
        while not self._z.eof:
            if not self._packed:
                self._packed = self._f.read(min(self._left, 1 << 16))
                self._left -= len(self._packed)
                if not self._packed:
                    break
            block = self._z.decompress(self._packed, n)
            self._packed = self._z.unconsumed_tail
            if block:
                return block
        return b""

    def ended(self):
        return not self.read(1) and not self._left and not self._z.unused_data


class _Reader:
    """Reads one variable. ``size`` is how many bytes ``f`` has of it, or could have if it is ``packed``."""

    def __init__(self, f, size, options, layouts, packed):
        self._f, self._left, self._options, self.packed = f, size, options, packed
        self._data, self._at, self._claimed = bytearray(), 0, 0
        self._pair, self._usual, self._dtypes = layouts

    def ended(self):
        """Whether a compressed variable has no bytes left."""
        return self._at == len(self._data) and self._f.ended()

    def _require(self, n):
        """Has the next ``n`` bytes in memory, and leaves out those before them."""
        missing = self._at + n - len(self._data)
        skip = max(self._at - len(self._data), 0)  # bytes at the end of an element that have not been read yet
        if missing > 1 << 20 and not self.packed and isinstance(self._f, (io.BufferedReader, io.BytesIO)):
            # Without copies, as it is known that the file has these bytes.
            if missing <= self._left:
                old = self._data[self._at:]
                data = bytearray(len(old) + missing)
                data[:len(old)] = old
                self._left -= self._f.readinto(memoryview(data)[len(old):])
                self._data, self._at = data, skip
                return
        parts = [self._data[self._at:]]
        while missing > 0:
            # As much as is asked for, but not in one piece, so that no size of a file is taken for granted.
            block = self._f.read(min(self._left, max(missing, 1 << 16), 1 << 24))
            if not block:
                raise OSError("could not read bytes: the file ends within a variable")
            self._left -= len(block)
            missing -= len(block)
            parts.append(block)
        self._data, self._at = bytearray().join(parts), skip

    def _without_bytes(self, length):
        """Counts elements that the file has no bytes for, of which it could claim any number."""
        self._claimed += length
        if self._claimed > MOST_WITHOUT_BYTES:
            raise ValueError(f"The file has no bytes for {length} elements of an array.")

    def _tag(self):
        if self._at + 8 > len(self._data):
            self._require(8)
        tag = self._pair(self._data, self._at)
        self._at += 8
        return tag

    def _element(self):
        """The type of the data that comes next, where it starts and its size."""
        kind, size = self._tag()
        if small := kind >> 16:
            if small > 4:
                raise ValueError("Error in SDE format data")
            return kind & 0xFFFF, self._at - 4, small
        if self._at + size > len(self._data):
            self._require(size)
        start = self._at
        self._at += size + -size % 8
        return kind, start, size

    def _text(self):
        """Names, which are of type ``int8``, or of others in some files."""
        kind, start, size = self._element()
        text = bytes(self._data[start:start + size])
        if kind == _UTF8:
            if not text.isascii():
                raise ValueError("Non ascii int8 string")
        elif kind != _INT8:
            raise TypeError("Expecting miINT8 as data type")
        return text

    def _integers(self, most):
        kind, start, size = self._element()
        if size > 4 * most:
            raise ValueError("Unexpected amount of data to read (malformed input file?)")
        if kind not in (_INT32, _UINT32):
            raise TypeError("Expecting miINT32 as data type")
        integers = struct.unpack_from(f"{self._options.byte_order}{size // 4}i", self._data, start)
        if any(n < 0 for n in integers):
            raise ValueError("Expecting miINT32, got miUINT32 with negative values" if kind == _UINT32 else
                             "A size in the file is negative.")
        return integers

    def header(self):
        """Reads the header of an array, after its tag."""
        if self._at + 40 <= len(self._data):
            flags, _, kind, size, rows, cols, name_kind, name_size = self._usual(self._data, self._at)
            if (kind, size, name_kind, name_size) == (_INT32, 8, _INT8, 0) and flags & 0xFF != _OPAQUE and (
                    rows | cols) < 1 << 31:
                # Most arrays within others have two dimensions and no name.
                self._at += 40
                self._flags(flags)
                self.dims, self.name = (rows, cols), ""
                return
        self._tag()
        flags, _ = self._tag()
        self._flags(flags)
        self.dims = None if self.kind == _OPAQUE else self._integers(32)
        self.name = self._text().decode("latin1")

    def _flags(self, flags):
        self.kind = flags & 0xFF
        self.is_logical, self.is_global, self.is_complex = flags & 512 > 0, flags & 1024 > 0, flags & 2048 > 0

    def _matrix(self):
        """An array within another."""
        kind, size = self._tag()
        if kind != _MATRIX:
            raise TypeError("Expecting matrix here")
        if not size:
            return _nm.empty(0 if self._options.squeeze_me else (1, 0))
        self.header()
        return self.array()

    def array(self, process=True):
        """The array whose header was read last."""
        kind, options = self.kind, self._options
        if kind in _NUMBERS:
            x = self._real_or_complex()
            if process and options.mat_dtype:
                x = x.astype("bool" if self.is_logical else options.byte_order + _NUMBERS[kind])
        elif kind == _SPARSE:
            return self._sparse()
        elif kind == _CHAR:
            x = self._char()
            if process:
                x = options.strings(x)
        elif kind == _CELL:
            dims, length = self.dims, math.prod(self.dims)
            # A list grows only as far as the bytes go.
            x = ObjectArray([self._matrix() for _ in range(length)], dims, "F")
        elif kind == _STRUCT:
            x = self._struct()
        elif kind == _OBJECT:
            name = self._text().decode("latin1")
            x = MatlabObject(self._struct(), name)
        elif kind == _FUNCTION:
            return MatlabFunction(self._matrix())
        elif kind == _OPAQUE:
            system, name = self._text().decode(), self._text().decode()
            return MatlabOpaque(ObjectArray({"_TypeSystem": [system], "_Class": [name],
                                             "_ObjectMetadata": [self._matrix()]}))
        else:
            raise TypeError(f"There is no class of arrays with the number {kind}.")
        return options.squeezed(x) if process else x

    def _numbers(self, entries=None):
        kind, start, size = self._element()
        dtype = self._dtypes.get(kind)
        if dtype is None:
            raise TypeError(f"There is no type of numbers with the number {kind}.")
        if size == entries and dtype.itemsize != 1:
            dtype = _nm.dtype("bool")  # MATLAB writes the values of logical sparse arrays so, whatever the type says
        count = size // dtype.itemsize
        if 2 * size > len(self._data) and start % dtype.itemsize == 0:
            return _nm.frombuffer(self._data, dtype, count, start)
        return _nm.frombuffer(self._data[start:start + size], dtype, count)

    def _real_or_complex(self):
        dims, is_complex = self.dims, self.is_complex
        x = self._numbers()
        if is_complex:
            x = x.astype("c8" if x.itemsize == 4 else "c16")
            x.imag = self._numbers()
        return x.reshape(dims[::-1]).T

    def _sparse(self):
        if len(self.dims) != 2:
            raise ValueError("A sparse array must have two dimensions.")
        is_complex, is_logical, (rows, cols) = self.is_complex, self.is_logical, self.dims
        indices, indptr = self._numbers(), self._numbers()[:cols + 1]
        if len(indptr) != cols + 1:
            raise ValueError("The columns of a sparse array are not all in the file.")
        entries = int(indptr[-1])
        data = self._numbers(entries if is_logical else None)
        if is_complex:
            data = data + 1j * self._numbers()
        a = csc_array((data[:entries], indices[:entries], indptr), shape=(rows, cols))
        a.check_format()  # the positions are in range
        return a

    def _char(self):
        length = math.prod(self.dims)
        kind, start, size = self._element()
        data = bytes(self._data[start:start + size])
        if not data:  # as some files have it, whatever the shape
            self._without_bytes(length)
            text = " " * length
        elif kind == 4 and self._options.one_byte:
            text = data[self._options.byte_order == ">"::2].decode(self._options.codec, "replace")
        else:
            wide = "le" if self._options.byte_order == "<" else "be"
            codecs = {1: "ascii", 2: "ascii", 4: self._options.codec, _UTF8: "utf-8", 17: f"utf-16-{wide}",
                      18: f"utf-32-{wide}"}
            if kind not in codecs:
                raise ValueError(f"Type {kind} does not appear to be char type")
            text = data.decode(codecs[kind], "replace")
        if len(text) < length:
            raise TypeError(f"The file has {len(text)} characters for an array of {length}.")
        data = bytearray(text[:length].encode("utf-32-le", "surrogatepass"))
        return _nm.frombuffer(data, "<U1").reshape(self.dims[::-1]).T

    def _field_names(self):
        (length,) = self._integers(1) or (0,)
        text = self._text()
        if length <= 0:
            raise ValueError("The length of the names of fields must be positive.")
        names, seen = {}, {}
        for start in range(0, len(text) // length * length, length):
            name = text[start:start + length].partition(b"\0")[0].decode()
            seen[name] = number = seen.get(name, -1) + 1
            names[f"_{number}_{name}" if number else name] = None
        return list(names)

    def _struct(self):
        dims, length = self.dims, math.prod(self.dims)
        names = self._field_names()
        if not names:
            self._without_bytes(length)
        if self._options.struct_as_record:
            if not names:
                return ObjectArray([None] * length, dims, "F")
            fields = {name: [] for name in names}
            for _ in range(length):
                for field in fields.values():
                    field.append(self._matrix())
            return ObjectArray(fields, dims, "F")
        items = []
        for _ in range(length):
            x = mat_struct()
            x._fieldnames = names
            for name in names:
                x.__dict__[name] = self._matrix()
            items.append(x)
        return ObjectArray(items, dims, "F")


def _elements(f, options):
    """A reader of each variable of ``f``, which has read the header, where the variable starts and where it ends."""
    order, start = options.byte_order, _HEADER
    layouts = struct.Struct(order + "II").unpack_from, struct.Struct(order + "8x8I").unpack_from, {
        kind: _nm.dtype(order + name) for kind, name in _TYPES.items()}
    end = f.seek(0, 2) if isinstance(f, (io.BufferedReader, io.BytesIO)) else math.inf
    while True:
        f.seek(start)
        if not (tag := f.read(8)):
            return
        if len(tag) < 8:
            raise OSError("could not read bytes: the file ends within a tag")
        kind, size = layouts[0](tag)
        if not size:
            raise ValueError("Did not read any bytes")
        packed = kind == _COMPRESSED
        if packed:
            reader = _Reader(_Inflated(f, size), 1 << 62, options, layouts, True)
            kind, _ = reader._tag()
        else:
            reader = _Reader(f, min(size, end - start - 8), options, layouts, False)
        if kind != _MATRIX:
            raise TypeError(f"Expecting miMATRIX type here, got {kind}")
        reader.header()
        yield reader, start, start + 8 + size
        start += 8 + size


def _file_header(f):
    f.seek(0)
    return read_exactly(f, _HEADER)


def variables(f, options, names):
    """The header of ``f``, and the variables with the names in the list ``names``, or all if it is ``None``."""
    header = _file_header(f)
    version = struct.unpack_from(options.byte_order + "H", header, 124)[0]
    found = {"__header__": bytes(header[:116]).strip(b" \t\n\0"), "__version__": f"{version >> 8}.{version & 0xFF}",
             "__globals__": []}
    for reader, _, _ in _elements(f, options):
        # The workspace of functions has no name. Its bytes are a file of their own, so they stay as they are.
        name = reader.name or "__function_workspace__"
        if name in found:
            warnings.warn(f'Duplicate variable name "{name}" in stream - replacing previous with new\nConsider '
                          "sciers.io.matlab.varmats_from_mat to split file into single variable files", MatReadWarning,
                          skip_file_prefixes=_HERE)
        if names is not None and name not in names:
            continue
        is_global = reader.is_global
        try:
            x = reader.array(process=bool(reader.name) or name != "__function_workspace__")
        except MatReadError as e:
            warnings.warn(f'Unreadable variable "{name}", because "{e}"', Warning, skip_file_prefixes=_HERE)
            x = f"Read error: {e}"
        if options.verify and reader.packed and not reader.ended():
            raise ValueError("Did not fully consume compressed contents of an miCOMPRESSED element. This can indicate "
                             "that the .mat file is corrupted.")
        found[name] = x
        if is_global:
            found["__globals__"].append(name)
        if names is not None:
            names.remove(name)
            if not names:
                break
    return found


def listed(f, options):
    """The name, shape and class of each variable."""
    _file_header(f)
    found = []
    for reader, _, _ in _elements(f, options):
        shape = reader.dims or ()
        if reader.kind == _CHAR and options.chars_as_strings:
            shape = shape[:-1]
        kind = "logical" if reader.is_logical else _NAMES.get(reader.kind, "unknown")
        found.append((reader.name or "__function_workspace__", options.shape(shape), kind))
    return found


def split(f, options):
    """The name of each variable, and a file with only it."""
    header, found = _file_header(f), []
    for reader, start, end in _elements(f, options):
        f.seek(start)
        found.append((reader.name, io.BytesIO(header + read_exactly(f, end - start))))
    return found


def simplified(x):
    """Structs as dictionaries, and the arrays that hold them as lists."""
    if isinstance(x, mat_struct):
        return {name: simplified(x.__dict__[name]) for name in x._fieldnames}
    if isinstance(x, ObjectArray) and x.size and x.ndim and _starts_with_struct(x):
        return [simplified(item) for item in x]
    return x


def _starts_with_struct(x):
    return isinstance(x[0], mat_struct)


class _Writer:
    """Collects the bytes of one variable."""

    def __init__(self, options):
        self._options = options
        self._parts = []
        self._size = 0

    def _add(self, data):
        self._parts.append(data)
        self._size += len(data)

    def _element(self, kind, data):
        size = len(data)
        if size >= 1 << 32:
            raise MatWriteError("Matrix too large to save with Matlab 5 format")
        if 0 < size <= 4:
            self._add(struct.pack("<HH4s", kind, size, data))
        else:
            self._add(struct.pack("<II", kind, size))
            self._add(data)
            self._add(bytes(-size % 8))

    def _numbers(self, x):
        if x.dtype.kind == "b":
            x = x.astype("u1")
        kind = _CODES[x.dtype.str[1:]]
        x = x.astype(x.dtype.newbyteorder("<"), copy=False).T
        whole = x.nbytes > 1 << 10 and x.flags.c_contiguous
        self._element(kind, memoryview(x).cast("B") if whole else x.tobytes())

    def _header(self, shape, kind, is_complex=False, is_logical=False, most=0):
        name, is_global = self._top
        self._top = b"", False
        self._add(struct.pack("<IIII", _UINT32, 8, kind | is_logical << 9 | is_global << 10 | is_complex << 11, most))
        if shape is not None:
            if max(shape) >= 1 << 31:
                raise MatWriteError("Matrix too large to save with Matlab 5 format")
            self._element(_INT32, struct.pack(f"<{len(shape)}i", *shape))
        self._element(_INT8, name)

    def matrix(self, x, name=b"", is_global=False):
        """Writes ``x``, and gives all the bytes so far if it has a name."""
        self._top = name, is_global
        place, start = len(self._parts), self._size + 8
        self._add(bytes(8))
        self._content(x)
        size = self._size - start
        if size >= 1 << 32:
            raise MatWriteError("Matrix too large to save with Matlab 5 format")
        self._parts[place] = struct.pack("<II", _MATRIX, size)
        return self._parts

    def _content(self, x):
        if issparse(x):
            self._sparse(x)
            return
        x = _writeable(x)
        dims = self._options.dims(x)
        if isinstance(x, MatlabOpaque):
            self._header(None, _OPAQUE)
            self._element(_INT8, x["_TypeSystem"].item().encode())
            self._element(_INT8, x["_Class"].item().encode())
            self.matrix(x["_ObjectMetadata"].item())
        elif isinstance(x, MatlabFunction):
            raise MatWriteError("Cannot write matlab functions")
        elif x.dtype.names is not None:
            self._struct(as_objects(x), dims)
        elif isinstance(x, ObjectArray):
            self._header(dims, _CELL)
            for item in x.ravel("F"):
                self.matrix(item)
        elif x.dtype.kind in "US":
            self._char(x)
        else:
            if x.dtype.str[1:] not in _CLASSES:
                x = x.astype("c16" if x.dtype.kind == "c" else "f8")
            is_complex = x.dtype.kind == "c"
            self._header(dims, _CLASSES[x.dtype.str[1:]], is_complex, x.dtype.kind == "b")
            for part in (x.real, x.imag) if is_complex else (x,):
                self._numbers(part)

    def _sparse(self, x):
        a = x.tocsc()
        a.sort_indices()
        is_complex = a.dtype.kind == "c"
        # MATLAB does not load arrays with room for no entries.
        self._header(self._options.dims(x), _SPARSE, is_complex, a.dtype.kind == "b", max(a.nnz, 1))
        self._numbers(a.indices.astype("i4"))
        self._numbers(a.indptr.astype("i4"))
        for part in (a.data.real, a.data.imag) if is_complex else (a.data,):
            self._numbers(part if part.dtype.str[1:] in _CODES or part.dtype.kind == "b" else part.astype("f8"))

    def _char(self, x):
        if not x.size or (x == _nm.zeros((), x.dtype)).all():
            # MATLAB has no strings without characters in an array that is not empty.
            self._header((0,) * max(x.ndim, 2), _CHAR)
            self._element(_UTF8, b"")
            return
        x = self._options.characters(x)
        self._header(x.shape, _CHAR)
        data = x.tobytes("F")
        if x.dtype.kind == "U":
            data = data.decode("utf-32-le", "surrogatepass").encode("utf-8")
        self._element(_UTF8, data)

    def _struct(self, x, dims):
        self._header(dims, _OBJECT if isinstance(x, MatlabObject) else _STRUCT)
        if isinstance(x, MatlabObject):
            self._element(_INT8, x.classname.encode())
        names = [name.encode("ascii") for name in x.dtype.names]
        length = max(map(len, names), default=0) + 1
        if length > (most := 64 if self._options.long_field_names else 32):
            raise ValueError(f"Field names are restricted to {most - 1} characters")
        self._element(_INT32, struct.pack("<i", length))
        self._element(_INT8, b"".join(name.ljust(length, b"\0") for name in names))
        for record in x.ravel("F"):
            for item in record:
                self.matrix(item)


def _writeable(x):
    """``x`` as an array, of objects if it is a dictionary, an object with attributes, or lists that are not regular."""
    if isinstance(x, (ObjectArray, _nm.ndarray)):
        return x
    if x is None:
        raise TypeError("Could not convert None (type <class 'NoneType'>) to array")
    if hasattr(x, "__array__"):
        return as_objects(x) if getattr(getattr(x, "dtype", None), "hasobject", False) else _nm.asarray(x)
    is_mapping = all(hasattr(x, name) for name in ("keys", "values", "items"))
    if is_mapping or hasattr(x, "__dict__"):
        fields = {}
        for name, value in x.items() if is_mapping else x.__dict__.items():
            if not isinstance(name, str) or (not is_mapping and name.startswith("_")):
                continue
            if not name or name[0] in "_0123456789":
                warnings.warn(f"Starting field name with a underscore or a digit ({name}) is ignored", MatWriteWarning,
                              skip_file_prefixes=_HERE)
                continue
            fields[name] = [value]
        return ObjectArray(fields, (1,))
    try:
        return _nm.asanyarray(x)
    except (TypeError, ValueError):
        if isinstance(x, (list, tuple)):
            return as_cells(x)
        raise TypeError(f"Could not convert {x} (type {type(x)}) to array") from None


def write_header(f):
    """Writes the first bytes of a file."""
    text = f"MATLAB 5.0 MAT-file Platform: {os.name}, Created on: {time.asctime()}".encode()
    f.write(struct.pack("<116s8xH2s", text, 0x0100, b"IM"))


def write(f, name, x, options):
    """Writes the variable ``x`` to ``f``."""
    parts = _Writer(options).matrix(x, name.encode("latin1"), name in options.global_vars)
    if options.do_compression:
        z = zlib.compressobj()
        packed = b"".join([*map(z.compress, parts), z.flush()])
        if len(packed) >= 1 << 32:
            raise MatWriteError("Matrix too large to save with Matlab 5 format")
        parts = struct.pack("<II", _COMPRESSED, len(packed)), packed
    for part in parts:
        f.write(part)
