"""Files that IDL writes with ``SAVE``.

After `scipy.io._idl` of Thomas Robitaille, which follows the description of the format by Craig Markwardt.
"""

import collections
import os
import struct
import warnings
import zlib

import numers as _nm

from ._objects import ObjectArray
from ._read import MOST_WITHOUT_BYTES

__all__ = ["readsav"]

# The dtype of each type of numbers, and how ``struct`` reads one in a file: with bytes before it, up to 4 bytes.
_DTYPES = {1: ">u1", 2: ">i2", 3: ">i4", 4: ">f4", 5: ">f8", 6: ">c8", 9: ">c16", 12: ">u2", 13: ">u4", 14: ">i8",
           15: ">u8"}
_PLACES = {1: 4, 2: 2, 12: 2}
_SIZES = {1: 8, 2: 4, 3: 4, 4: 4, 5: 8, 6: 8, 9: 16, 12: 4, 13: 4, 14: 8, 15: 8}
_STRING, _STRUCTURE, _POINTER, _OBJECT = 7, 8, 10, 11
_RECORDS = {0: "START_MARKER", 1: "COMMONBLOCK", 2: "VARIABLE", 3: "SYSTEM_VARIABLE", 6: "END_MARKER",
            10: "TIMESTAMP", 12: "COMPILED", 13: "IDENTIFICATION", 14: "VERSION", 15: "HEAP_HEADER", 16: "HEAP_DATA",
            17: "PROMOTE64", 19: "NOTICE", 20: "DESCRIPTION"}


class _Pointer:
    def __init__(self, index):
        self.index = index


class _Names(dict):
    """The variables of a file, by names without case, which can also be attributes or arguments of a call."""

    def __getitem__(self, name):
        return super().__getitem__(name.lower())

    def __setitem__(self, name, value):
        super().__setitem__(name.lower(), value)

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'{type(self)}' object has no attribute '{name}'") from None

    __setattr__ = __setitem__
    __call__ = __getitem__


def _warn(message):
    warnings.warn(message, UserWarning, skip_file_prefixes=(os.path.dirname(__file__),))


class _Reader:
    """Reads values from the bytes of a file, which are not compressed."""

    def __init__(self, data):
        self.data, self.at = data, 0
        self._structs = {}  # by name, as later ones refer to them
        self._idle = 0

    def take(self, n):
        if not 0 <= n <= len(self.data) - self.at:
            raise ValueError(f"The file ends within {n} bytes that it should have, or the number is wrong.")
        self.at += n
        return self.data[self.at - n:self.at]

    def _integer(self, layout, size):
        return struct.unpack(layout, self.take(size))[0]

    def long(self):
        return self._integer(">i", 4)

    def _count(self):
        if (count := self.long()) < 0:
            raise ValueError("The file has a negative size.")
        return count

    def _align(self):
        self.at = min(self.at + -self.at % 4, len(self.data))

    def text(self):
        chars = self.take(max(self.long(), 0)).decode("latin1")
        self._align()
        return chars

    def _string(self):
        if self.long() <= 0:
            return ""
        chars = bytes(self.take(self.long()))
        self._align()
        return chars

    def _value(self, kind):
        if kind in _DTYPES:
            data = self.take(_SIZES[kind])
            if kind == 1 and data[:4] != b"\0\0\0\1":
                raise ValueError("Error occurred while reading byte variable")
            place = _PLACES.get(kind, 0)
            dtype = _nm.dtype(_DTYPES[kind])
            return _nm.frombuffer(bytes(data[place:place + dtype.itemsize]), dtype)[0]
        if kind == _STRING:
            return self._string()
        if kind in (_POINTER, _OBJECT):
            return _Pointer(self.long())
        raise ValueError(f"Unknown IDL type: {kind}")

    def _rows(self, count):
        """Counts to ``count``, but not for long if there is nothing to read each time."""
        for i in range(count):
            at = self.at
            yield i
            self._idle += self.at == at
            if self._idle > MOST_WITHOUT_BYTES:
                raise ValueError("The file has no bytes for so many structures.")

    def _structure(self, shape, tags):
        count, dims = shape["count"], shape["dims"]
        columns = {tag["name"]: [] for tag in tags}
        if len(columns) != len(tags):
            raise ValueError("Two fields of a structure have the same name.")
        for _ in self._rows(count):
            for tag, column in zip(tags, columns.values(), strict=True):
                column.append(self._any(tag))
        for tag in tags:
            if tag["shape"] is None and tag["kind"] in _DTYPES:
                columns[tag["name"]] = _nm.array(columns[tag["name"]], _DTYPES[tag["kind"]])
        return ObjectArray(columns, dims if len(dims) > 1 else (count,), attributes=True)

    def _array(self, kind, shape):
        count, dims, size = shape["count"], shape["dims"], shape["bytes"]
        if kind in _DTYPES:
            if kind == 1 and self.long() != size:
                _warn("Not able to verify number of bytes from header")
            if kind in (2, 12):  # each in 4 bytes
                array = _nm.frombuffer(bytearray(self.take(2 * size)), _DTYPES[kind])[1::2].copy()
            else:
                array = _nm.frombuffer(bytearray(self.take(size)), _DTYPES[kind])
        else:
            array = ObjectArray([self._value(kind) for _ in self._rows(count)])
        self._align()
        return array.reshape(dims) if len(dims) > 1 else array

    def _any(self, tag):
        """A value of the type of a variable, or of a field of a structure."""
        if tag["tags"] is not None:
            return self._structure(tag["shape"], tag["tags"])
        return self._value(tag["kind"]) if tag["shape"] is None else self._array(tag["kind"], tag["shape"])

    # Types.

    def _shape(self):
        start = self.long()
        if start == 8:
            self.take(4)
            size, count, ndim = self._count(), self._count(), self._count()
            self.take(8)
            dims = [self.long() for _ in range(self._count())]
        elif start == 18:
            _warn("Using experimental 64-bit array read")
            self.take(8)
            size, count = self._integer(">Q", 8), self._integer(">Q", 8)
            ndim = self._count()
            self.take(8)
            dims = [self._integer(">q", 8) for _ in range(8)]
        else:
            raise ValueError(f"Unknown ARRSTART: {start}")
        dims = dims[:ndim][::-1]
        if any(n < 0 for n in dims):
            raise ValueError("The file has a negative size.")
        return {"bytes": size, "count": count, "dims": dims}

    def _tags(self):
        """The fields of a structure."""
        if self.long() != 9:
            raise ValueError("STRUCTSTART should be 9")
        name, flags = self.text(), self.long()
        count = self._count()
        self.take(4)
        if flags & 1:
            if name not in self._structs:
                raise ValueError("PREDEF=1 but can't find definition")
            return self._structs[name]
        tags = []
        for _ in range(count):
            if self.long() == -1:
                self.take(8)
            kind, bits = self.long(), self.long()
            tags.append({"kind": kind, "shape": bits & 4, "tags": bits & 32})
        for tag in tags:
            tag["name"] = self.text()
        for tag in tags:
            tag["shape"] = self._shape() if tag["shape"] else None
        for tag in tags:
            tag["tags"] = self._tags() if tag["tags"] else None
            if tag["tags"] is not None and tag["shape"] is None:
                raise ValueError("A structure in a structure has no shape.")
        if flags & 6:
            self.text()
            supers = range(self._count())
            for _ in supers:
                self.text()
            for _ in supers:
                self._tags()
        self._structs[name] = tags
        return tags

    def variable(self, end):
        kind, flags = self.long(), self.long()
        if flags & 2:
            raise NotImplementedError("System variables not implemented")
        tag = {"kind": kind, "shape": self._shape() if flags & 36 else None, "tags": None}
        if flags & 32:
            tag["tags"] = self._tags()
        if kind == 0:
            if self.at != end:
                raise ValueError("Unexpected type code: 0")
            return None
        if self.long() != 7:
            raise ValueError("VARSTART is not 7")
        return self._any(tag)

    # Records.

    def next(self):
        """The number of the type of the next record, where the one after it starts, and four more bytes."""
        kind = self.long()
        low, high = self._integer(">I", 4), self._integer(">I", 4)
        return kind, low + (high << 32), self.take(4)

    def records(self):
        while True:
            start = self.at
            kind, end, _ = self.next()
            if kind not in _RECORDS:
                raise ValueError(f"Unknown RECTYPE: {kind}")
            record = {"rectype": (kind := _RECORDS[kind])}
            if kind != "END_MARKER" and not start < end <= len(self.data):
                raise ValueError("The place of the next record is not in the rest of the file.")
            if kind == "VARIABLE":
                record["name"] = self.text()
                record["data"] = self.variable(end)
            elif kind == "HEAP_DATA":
                record["index"] = self.long()
                self.take(4)
                record["data"] = self.variable(end)
            elif kind == "TIMESTAMP":
                self.take(1024)
                record |= {name: self.text() for name in ("Date", "User", "Host")}
            elif kind == "VERSION":
                record["Format"] = self.long()
                record |= {name: self.text() for name in ("Architecture", "Operating System", "IDL Version")}
            elif kind == "IDENTIFICATION":
                record |= {name: self.text() for name in ("Author", "Title", "ID Code")}
            elif kind == "DESCRIPTION":
                record["Description"] = self._string()
            elif kind == "SYSTEM_VARIABLE":
                _warn("Skipping SYSTEM_VARIABLE record")
            elif kind in ("START_MARKER", "COMPILED", "PROMOTE64"):
                raise NotImplementedError(f"record['rectype']={kind} not implemented")
            yield record
            if kind == "END_MARKER":
                return
            self.at = end


def _unpacked(data):
    """The file as it would be without compression."""
    reader, out = _Reader(data), bytearray(b"SR\0\4")
    reader.take(4)
    while True:
        kind, end, rest = reader.next()
        if kind == 6:
            return out + struct.pack(">iII", kind, end & 0xFFFFFFFF, end >> 32) + rest
        record = zlib.decompress(reader.take(end - reader.at))
        end = len(out) + 16 + len(record)
        out += struct.pack(">iII", kind, end & 0xFFFFFFFF, end >> 32) + rest + record


def _follow(records):
    """Puts what pointers point to in the place of the pointers."""
    heap = {r["index"]: r["data"] for r in records if r["rectype"] == "HEAP_DATA"}

    def target(x):
        seen = set()
        while isinstance(x, _Pointer):
            if x.index in seen or x.index not in heap:
                if x.index:
                    _warn("Variable referenced by pointer not found in heap: variable will be set to None")
                return None
            seen.add(x.index)
            x = heap[x.index]
        return x

    # Each array is looked at once, so that arrays may be in each other.
    arrays = [r["data"] for r in records if isinstance(r.get("data"), ObjectArray)]
    while arrays:
        data = arrays.pop()._data
        for column in data.values() if isinstance(data, dict) else [data]:
            if isinstance(column, list):
                arrays += [x for x in column if isinstance(x, ObjectArray)]
                column[:] = map(target, column)
    return {r["name"].lower(): target(r["data"]) for r in records if r["rectype"] == "VARIABLE"}


def _describe(records, variables):
    line = "-" * 50
    for kind in "TIMESTAMP", "VERSION", "IDENTIFICATION", "DESCRIPTION":
        for r in records:
            if r["rectype"] == kind:
                print(line, *(f"{name}: {x}" for name, x in r.items() if name != "rectype"), sep="\n")
                break
    print(line, f"Successfully read {len(records)} records of which:", sep="\n")
    for kind, count in collections.Counter(r["rectype"] for r in records).items():
        if kind != "END_MARKER":
            print(f" - {count} are of type {kind}")
    print(line)
    if variables:
        print("Available variables:", *(f" - {name} [{type(x)}]" for name, x in variables.items()), line, sep="\n")


def readsav(file_name, idict=None, python_dict=False, uncompressed_file_name=None, verbose=False):
    """The variables that IDL has saved in a file.

    Parameters
    ----------
    file_name : str or path
        The file.
    idict : dict, optional
        Where to put the variables, which is then the result.
    python_dict : bool, optional
        Whether the result is an ordinary dictionary, with the names in small letters. Otherwise the case of names does
        not matter, and they can be attributes too.
    uncompressed_file_name : str or path, optional
        Where to write a compressed file without compression.
    verbose : bool, optional
        Whether to print what is in the file.

    Returns
    -------
    dict
        The variables by name. Structures are arrays of a class of sciers, whose fields can be had by name in any case or
        as attributes. What pointers point to is in their place, ``None`` if there is nothing.
    """
    with open(file_name, "rb") as f:
        data = f.read()
    if data[:2] != b"SR":
        raise ValueError(f"Invalid SIGNATURE: {data[:2]}")
    if data[2:4] == b"\0\6":
        if verbose:
            print("IDL Save file is compressed")
        data = _unpacked(data)
        if uncompressed_file_name:
            if verbose:
                print(f" -> expanding to {uncompressed_file_name}")
            with open(uncompressed_file_name, "wb") as f:
                f.write(data)
    elif data[2:4] != b"\0\4":
        raise ValueError(f"Invalid RECFMT: {data[2:4]}")
    reader = _Reader(data)
    reader.take(4)
    records = list(reader.records())
    found = _follow(records)
    if verbose:
        _describe(records, found)
    if idict is not None:
        idict.update(found)
        return idict
    return found if python_dict else _Names(found)
