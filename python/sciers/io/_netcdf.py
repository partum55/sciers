"""Files of NetCDF 3, of the classic format and that with offsets of 64 bits.

After `scipy.io._netcdf`, which is after pupynere, and "The NetCDF Classic Format Specification" of Unidata.
"""

import math
import mmap as _mmap
import warnings

import numers as _nm

from ._read import read_exactly

__all__ = ["netcdf_file", "netcdf_variable"]

_DIMENSION, _VARIABLE, _ATTRIBUTE = 10, 11, 12
_CHAR, _INT, _FLOAT = 2, 4, 5
# The letter and size of each type, and the bytes of elements that nobody has written.
_TYPES = {1: ("b", 1), _CHAR: ("c", 1), 3: ("h", 2), _INT: ("i", 4), _FLOAT: ("f", 4), 6: ("d", 8)}
_FILL = {1: b"\x81", _CHAR: b"\0", 3: b"\x80\x01", _INT: b"\x80\0\0\x01", _FLOAT: b"\x7C\xF0\0\0",
         6: b"\x47\x9E\0\0\0\0\0\0"}
_NUMBERS = {name: number for number, name in _TYPES.items()} | {("S", 1): _CHAR, ("B", 1): _CHAR, ("l", 4): _INT}


def _number(char, size):
    if (char, size) not in _NUMBERS:
        raise ValueError(f"NetCDF 3 does not support type {char}{size}")
    return _NUMBERS[char, size]


class _Attributes:
    """An object whose attributes that are set by users are also in the file."""

    def __setattr__(self, name, value):
        if "_attributes" in self.__dict__:
            self._attributes[name] = value
        self.__dict__[name] = value

    def _from_file(self, attributes):
        """Takes over the attributes of the file, which must not replace those that the object works with."""
        self.__dict__["_attributes"] = attributes
        for name, value in attributes.items():
            if not hasattr(self, name):
                self.__dict__[name] = value


class netcdf_file(_Attributes):
    """A NetCDF file.

    Attributes of the object are attributes of the file. Those that are read are ``bytes`` or arrays; one with the name of
    a method or of something else that the object needs is only in the dictionary ``_attributes``.

    Parameters
    ----------
    filename : str, path or file-like
        The file.
    mode : {"r", "w", "a"}, optional
        Whether to read, to write a new file, or to change one.
    mmap : bool, optional
        Whether arrays are on the file, not in memory, which is so by default for files that are given by name to be read.
        They cannot be written to, and the file cannot be closed as long as they are in use: copy what is to stay.
    version : {1, 2}, optional
        The format of a new file: classic, or with offsets of 64 bits.
    maskandscale : bool, optional
        Whether variables apply their ``scale_factor`` and ``add_offset``, and mask elements that are equal to their
        ``_FillValue`` or ``missing_value``.

    Attributes
    ----------
    dimensions : dict
        The length of each dimension, ``None`` for that of records.
    variables : dict
        The variables by name, of :class:`netcdf_variable`.

    Examples
    --------
    >>> import io
    >>> from sciers.io import netcdf_file
    >>> f = netcdf_file(io.BytesIO(), "w")
    >>> f.history = "Made for a test"
    >>> f.createDimension("time", 3)
    >>> time = f.createVariable("time", "i4", ("time",))
    >>> time[:] = [1, 2, 3]
    >>> time.units = "days since 2008-01-01"
    >>> f.flush()
    >>> f.variables["time"][1]
    2
    """

    def __init__(self, filename, mode="r", mmap=None, version=1, maskandscale=False):
        if mode not in ("r", "w", "a"):
            raise ValueError("Mode must be either 'r', 'w' or 'a'.")
        if version not in (1, 2):
            raise ValueError("The version must be 1 or 2.")
        ours = not hasattr(filename, "seek")
        if mmap and not ours and not hasattr(filename, "fileno"):
            raise ValueError("Cannot use file object for mmap")
        self.fp = open(filename, "r+b" if mode == "a" else mode + "b") if ours else filename  # noqa: SIM115
        self.filename = filename if ours else "None"
        self.use_mmap = mode == "r" and (ours if mmap is None else bool(mmap))
        self.mode, self.version_byte, self.maskandscale = mode, version, maskandscale
        self.dimensions, self.variables = {}, {}
        self._dims, self._recs, self._mm = [], 0, None
        if mode == "w":
            self._attributes = {}
            return
        try:
            if self.use_mmap:
                self._mm = _mmap.mmap(self.fp.fileno(), 0, access=_mmap.ACCESS_READ)
            self._read()
        except BaseException:
            self.mode = "r"  # not to write what is not known to be the whole file
            if ours:
                self.fp.close()
            raise

    def close(self):
        """Writes what has changed, and closes the file."""
        if "mode" not in self.__dict__ or self.fp.closed:
            return
        try:
            self.flush()
        finally:
            self.__dict__["variables"] = {}
            self.fp.close()
            mapped, self.__dict__["_mm"] = self._mm, None
            try:
                if mapped is not None:
                    mapped.close()
            except BufferError:
                warnings.warn("Cannot close a netcdf_file opened with mmap=True, when netcdf_variables or arrays "
                              "referring to its data still exist. All data arrays obtained from such files refer "
                              "directly to data on disk, and must be copied before the file can be cleanly closed.",
                              RuntimeWarning, stacklevel=2)

    __del__ = close

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def createDimension(self, name, length):
        """Adds a dimension, whose ``length`` is ``None`` for that of records, which must be the first one."""
        if length is None and self._dims:
            raise ValueError("Only first dimension may be unlimited!")
        self.dimensions[name] = length
        self._dims.append(name)

    def createVariable(self, name, type, dimensions):
        """Adds a variable and gives it.

        Parameters
        ----------
        name : str
            Its name.
        type : dtype
            Its type: characters (``"c"``), integers of 1, 2 or 4 bytes, or ``float32`` or ``float64``.
        dimensions : sequence of str
            The names of its dimensions.
        """
        shape = tuple(self.dimensions[dim] for dim in dimensions)
        dtype = _nm.dtype(type)
        if (dtype.char, dtype.itemsize) not in _NUMBERS:
            raise ValueError(f"NetCDF 3 does not support type {dtype}")
        # Not `empty`: what is never written goes into the file too.
        data = _nm.zeros([length or 0 for length in shape], dtype.newbyteorder("B"))
        char = "c" if type == "c" else dtype.char
        self.variables[name] = netcdf_variable(data, char, dtype.itemsize, shape, dimensions,
                                               maskandscale=self.maskandscale)
        return self.variables[name]

    def flush(self):
        """Writes what has changed, if the file is open for that."""
        if self.mode != "r":
            self._write()

    sync = flush

    # Writing.

    def _put(self, *values, size=4):
        self.fp.write(b"".join(int(value).to_bytes(size, "big", signed=True) for value in values))

    def _put_padded(self, text):
        self.fp.write(text + bytes(-len(text) % 4))

    def _put_name(self, name):
        name = name.encode("latin1")
        self._put(len(name))
        self._put_padded(name)

    def _put_list(self, kind, items):
        """The start of a list, which is all of it if there are no items."""
        self._put(*(kind, len(items)) if items else (0, 0))

    def _put_attributes(self, attributes):
        self._put_list(_ATTRIBUTE, attributes)
        for name, value in attributes.items():
            self._put_name(name)
            if hasattr(value, "dtype"):
                number = _number(value.dtype.char if value.dtype.kind != "S" else "S",
                                 value.dtype.itemsize if value.dtype.kind != "S" else 1)
            else:
                first = value[0] if isinstance(value, (list, tuple)) and value else value
                number = _INT if isinstance(first, int) else _FLOAT if isinstance(first, float) else _CHAR
            char, size = _TYPES[number]
            data = _nm.asarray(value, "S" if char == "c" else f">{char}").tobytes()
            self._put(number, len(data) // size)
            self._put_padded(data)

    def _write(self):
        f, records = self.fp, []
        for var in self.variables.values():
            if var.isrec:
                records.append(var)
                self.__dict__["_recs"] = max(self._recs, len(var.data))
        f.seek(0)
        f.write(b"CDF" + bytes([self.version_byte]))
        self._put(self._recs)
        self._put_list(_DIMENSION, self.dimensions)
        for name in self._dims:
            self._put_name(name)
            self._put(self.dimensions[name] or 0)
        self._put_attributes(self._attributes)
        self._put_list(_VARIABLE, self.variables)

        # Variables of records are after the others.
        order = sorted(self.variables, reverse=True, key=lambda name: (
            not self.variables[name].isrec, () if self.variables[name].isrec else self.variables[name]._shape))
        wide = 8 if self.version_byte == 2 else 4
        places, sizes = {}, {}
        for name in order:
            var = self.variables[name]
            self._put_name(name)
            self._put(len(var.dimensions), *map(self._dims.index, var.dimensions))
            self._put_attributes(var._attributes)
            size = var.itemsize() * math.prod(var.data.shape[var.isrec:])
            if not var.isrec or len(records) > 1:
                size += -size % 4
            sizes[name] = size
            self._put(_number(var.typecode(), var.itemsize()), size)
            places[name] = f.tell()
            self._put(0, size=wide)

        table, at = [], 0
        begin = f.tell()
        for name in order:
            var, size = self.variables[name], sizes[name]
            f.seek(places[name])
            self._put(begin, size=wide)
            begin += size
            data = var.data.astype(var.data.dtype.newbyteorder(">"), copy=False)
            if not var.isrec:
                f.seek(begin - size)
                f.write(data.tobytes() if data.nbytes < 1 << 16 else memoryview(_nm.ascontiguousarray(data)))
                f.write(var._get_encoded_fill_value() * ((size - data.nbytes) // var.itemsize()))
            elif size:
                table.append((name, data, at))
                at += size
        if not table or not self._recs:
            return
        # The records have an element of each variable, one after the other.
        out = _nm.zeros((self._recs, at), "u1")
        for name, data, at in table:
            var, size = self.variables[name], sizes[name]
            data = _nm.ascontiguousarray(data).reshape(len(data), -1).view("u1")
            out[:len(data), at:at + data.shape[1]] = data
            if data.shape[1] < size:
                fill = _nm.frombuffer(var._get_encoded_fill_value(), "u1")
                out[:, at + data.shape[1]:at + size] = _nm.tile(fill, (size - data.shape[1]) // len(fill))
            begin -= size
        f.seek(begin)
        f.write(memoryview(out))

    # Reading.

    def _get(self, size=4):
        return int.from_bytes(read_exactly(self.fp, size), "big", signed=True)

    def _get_count(self):
        count = self._get()
        if count < 0:
            raise ValueError("The file has a negative size.")
        return count

    def _get_padded(self, size):
        text = bytes(read_exactly(self.fp, size))
        self.fp.read(-size % 4)
        return text

    def _get_name(self):
        return self._get_padded(self._get_count()).rstrip(b"\0").decode("latin1")

    def _get_list(self, kind):
        """How many items there are in a list."""
        if self._get() not in (0, kind):
            raise ValueError("Unexpected header.")
        return self._get_count()

    def _get_type(self):
        number = self._get()
        if number not in _TYPES:
            raise ValueError(f"There is no type with the number {number}.")
        return _TYPES[number]

    def _get_attributes(self):
        found = {}
        for _ in range(self._get_list(_ATTRIBUTE)):
            name, (char, size) = self._get_name(), self._get_type()
            data = self._get_padded(size * self._get_count())
            if char == "c":
                found[name] = data.rstrip(b"\0")
            else:
                x = _nm.frombuffer(bytearray(data), f">{char}")
                found[name] = x[0] if len(x) == 1 else x
        return found

    def _array(self, dtype, shape, begin):
        """An array of the file, on the file itself with ``mmap``."""
        size = _nm.dtype(dtype).itemsize * math.prod(shape)
        if not 0 <= begin <= self._size - size:
            raise ValueError("The file ends within a variable.")
        if not size:
            return _nm.empty(shape, dtype)
        if self._mm is not None:
            # The field of a struct can be anywhere, other elements only where they are aligned.
            return _nm.frombuffer(self._mm, [("x", dtype, shape)], 1, begin)["x"][0]
        self.fp.seek(begin)
        return _nm.frombuffer(read_exactly(self.fp, size), dtype).reshape(shape)

    def _read(self):
        f = self.fp
        if f.read(3) != b"CDF":
            raise TypeError(f"Error: {self.filename} is not a valid NetCDF 3 file")
        version = f.read(1)
        if version not in (b"\x01", b"\x02"):
            raise ValueError(f"The file has the version {version!r} of the format, which is not 1 or 2.")
        self.version_byte = version[0]
        start = f.tell()
        self._size = f.seek(0, 2)
        f.seek(start)
        self._recs = self._get()
        for _ in range(self._get_list(_DIMENSION)):
            name = self._get_name()
            self.dimensions[name] = self._get_count() or None
            self._dims.append(name)
        self._from_file(self._get_attributes())

        records = []
        for _ in range(self._get_list(_VARIABLE)):
            name, dimensions = self._get_name(), []
            for _ in range(self._get_count()):
                if not 0 <= (number := self._get()) < len(self._dims):
                    raise ValueError(f"There is no dimension with the number {number}.")
                dimensions.append(self._dims[number])
            shape = tuple(self.dimensions[dim] for dim in dimensions)
            if None in shape[1:]:
                raise ValueError("Only first dimension may be unlimited!")
            attributes, (char, size) = self._get_attributes(), self._get_type()
            self._get()  # the size, which follows from the shape
            begin, end = self._get(8 if self.version_byte == 2 else 4), f.tell()
            dtype = "S1" if char == "c" else f">{char}"
            is_record = shape[:1] == (None,)
            data = None if is_record else self._array(dtype, shape, begin)
            var = netcdf_variable(data, char, size, shape, tuple(dimensions), attributes, self.maskandscale)
            self.variables[name] = var
            if is_record:
                records.append((var, dtype, size * math.prod(shape[1:]), begin))
            f.seek(end)
        if records:
            self._read_records(records)

    def _read_records(self, records):
        fields, pads = [], len(records) > 1
        for var, dtype, size, _ in records:
            fields.append((f"x{len(fields)}", dtype, var._shape[1:]))
            if pads and size % 4:
                fields.append((f"x{len(fields)}", "u1", (-size % 4,)))
        size = _nm.dtype(fields).itemsize
        begin = min(begin for *_, begin in records)
        if self._recs == -1:  # of a program that wrote the records without knowing how many there would be
            self.__dict__["_recs"] = max(self._size - begin, 0) // size if size else 0
        if self._recs < 0:
            raise ValueError("The file has a negative size.")
        if size:
            table = self._array(fields, (self._recs,), begin)
        at = 0
        for var, dtype, length, _ in records:
            # Without bytes there is no telling whether the number of records is right, but no memory for it either.
            data = table[f"x{at}"] if size else _nm.empty((self._recs, *var._shape[1:]), dtype)
            var.__dict__["data"] = data
            at += 1 + (pads and length % 4 > 0)


class netcdf_variable(_Attributes):
    """A variable of a :class:`netcdf_file`, which makes it. Indexing it reads and writes its elements.

    Its attributes are attributes of the variable in the file. A variable of records becomes longer if elements after its
    end are set.

    Attributes
    ----------
    data : Array
        The elements.
    dimensions : sequence of str
        The names of the dimensions.
    isrec, shape
        Whether its first dimension is that of records, and the shape now.
    """

    def __init__(self, data, typecode, size, shape, dimensions, attributes=None, maskandscale=False):
        self.data, self._typecode, self._size, self._shape = data, typecode, size, shape
        self.dimensions, self.maskandscale = dimensions, maskandscale
        self._from_file(attributes or {})

    @property
    def isrec(self):
        return bool(self.data.shape) and not self._shape[0]

    @property
    def shape(self):
        return self.data.shape

    def getValue(self):
        """The element of a variable that has only one."""
        return self.data.item()

    def assignValue(self, value):
        """Sets all elements to ``value``."""
        if not self.data.flags.writeable:
            # Without this, some systems would stop the program.
            raise RuntimeError("variable is not writeable")
        self.data[...] = value

    def typecode(self):
        """The letter of the type: one of ``bchifd``."""
        return self._typecode

    def itemsize(self):
        """The number of bytes of an element."""
        return self._size

    def __getitem__(self, index):
        if not self.maskandscale:
            return self.data[index]
        data = _nm.array(self.data[index])
        missing = self._missing_value()
        if missing is not None:
            data = _nm.ma.masked_where(_nm.isnan(data) if missing != missing else data == missing, data)  # noqa: PLR0124
        scale, offset = self._attributes.get("scale_factor"), self._attributes.get("add_offset")
        if scale is not None or offset is not None:
            data = data.astype("f8")
        if scale is not None:
            data = data * scale
        if offset is not None:
            data = data + offset
        return data

    def __setitem__(self, index, data):
        if self.maskandscale:
            missing = self._missing_value() or getattr(data, "fill_value", 999999)
            self._attributes.setdefault("missing_value", missing)
            self._attributes.setdefault("_FillValue", missing)
            data = (data - self._attributes.get("add_offset", 0.0)) / self._attributes.get("scale_factor", 1.0)
            data = _nm.ma.asarray(data).filled(missing)
            if self._typecode not in "fd" and data.dtype.kind == "f":
                data = _nm.round(data)
        if self.isrec:
            first = index[0] if isinstance(index, tuple) else index
            records = (first.start or 0) + len(data) if isinstance(first, slice) else first + 1
            if records > len(self.data):
                self._extend(records)
        self.data[index] = data

    def _extend(self, records):
        shape = (records, *self.data.shape[1:])
        try:
            self.data.resize(shape)
        except ValueError:  # it is a view
            data = _nm.zeros(shape, self.data.dtype)
            data[:len(self.data)] = self.data
            self.__dict__["data"] = data

    def _missing_value(self):
        return self._attributes.get("_FillValue", self._attributes.get("missing_value"))

    def _get_encoded_fill_value(self):
        """The bytes of an element that nobody has written."""
        if "_FillValue" in self._attributes:
            fill = _nm.array(self._attributes["_FillValue"], self.data.dtype).tobytes()
            if len(fill) == self._size:
                return fill
        return _FILL[_number(self._typecode, self._size)]
