"""What ``scipy.io`` keeps in arrays of dtype ``object``, which ``numers`` has not: cells and structs of MATLAB, strings,
structures and pointers of IDL, and relational attributes of ARFF.
"""

import copy
import math

import numers as _nm

__all__ = ["ObjectArray", "ObjectDtype", "Record", "as_cells", "as_objects"]


class ObjectDtype:
    """The dtype of an :class:`ObjectArray`: ``object``, or that of a struct with the dtypes of its fields."""

    hasobject = isnative = True
    byteorder = "|"

    def __init__(self, fields=None):
        self.fields = fields

    @property
    def names(self):
        return None if self.fields is None else tuple(self.fields)

    @property
    def kind(self):
        return "O" if self.fields is None else "V"

    char = kind

    @property
    def descr(self):
        fields = {"": self} if self.fields is None else self.fields
        return [(name, "|O" if d.kind == "O" else d.str) for name, d in fields.items()]

    def __eq__(self, other):
        if isinstance(other, ObjectDtype):
            return self.fields == other.fields
        return self.fields is None and other in (object, "O", "|O", "object")

    def __hash__(self):
        return hash(self.names)

    def __repr__(self):
        return "dtype('O')" if self.fields is None else f"dtype({self.descr})"


class Record:
    """An element of an array of structs. Its fields can be read and set by name or position."""

    def __init__(self, array, k):
        self._array, self._k = array, k

    @property
    def dtype(self):
        return self._array.dtype

    def _name(self, key):
        return self._array._name(key) if isinstance(key, str) else self.dtype.names[key]

    def __getitem__(self, key):
        return self._array._data[self._name(key)][self._k]

    def __setitem__(self, key, value):
        self._array._data[self._name(key)][self._k] = value

    def __getattr__(self, name):
        if name.startswith("_") or not self._array._has(name):
            raise AttributeError(f"the record has no attribute or field {name!r}")
        return self[name]

    def __len__(self):
        return len(self._array._data)

    def __iter__(self):
        return (column[self._k] for column in self._array._data.values())

    def item(self):
        return tuple(self)

    tolist = item

    def __eq__(self, other):
        return isinstance(other, (Record, tuple)) and len(self) == len(other) and all(map(_same, self, other))

    __hash__ = None

    def __repr__(self):
        return repr(tuple(self))


def _same(a, b):
    """Whether two elements have the same content."""
    if hasattr(a, "shape") or hasattr(b, "shape"):
        if getattr(a, "shape", ()) != getattr(b, "shape", ()):
            return False
        equal = a == b
        return bool(equal.all() if hasattr(equal, "all") else equal)
    return bool(a == b)


class ObjectArray:
    """An array of any objects, or of structs, with the shape, the indexing and the iteration of one of NumPy.

    ``items`` has the elements in the order of the memory: a flat list, or for structs a dictionary of such lists, and
    of arrays for fields of numbers. With ``shape`` they are in row-major order, or by columns if ``order`` is ``"F"``.
    Views share the elements, except for a field of numbers of an array that is not one run of its elements.
    """

    __hash__ = None

    def __init__(self, items, shape=None, order="C", attributes=False):
        self._data = items
        size = len(next(iter(items.values()), ())) if isinstance(items, dict) else len(items)
        shape = (size,) if shape is None else tuple(shape)
        if isinstance(items, dict) and not items:
            size = math.prod(shape)
        index = _nm.arange(size)
        self._index = index.reshape(shape) if order == "C" else index.reshape(shape[::-1]).T
        # Of IDL, whose names have no case: in capitals as names, and in small letters as attributes.
        self._attributes = attributes

    def _view(self, index):
        view = copy.copy(self)
        view._index = index
        return view

    def _has(self, name):
        return self._attributes and name.upper() in self._data

    def _name(self, name):
        """The name of a field as it is in the data."""
        if isinstance(self._data, dict):
            if name in self._data:
                return name
            if self._has(name):
                return name.upper()
        raise ValueError(f"no field of name {name}")

    def _field(self, name):
        column, index = self._data[name], self._index
        if isinstance(column, list):
            field = self._view(index)
            field._data = column
            return field
        flat = index.ravel()
        if flat.size and (flat == _nm.arange(flat[0], flat[0] + flat.size)).all():
            return column[flat[0]:flat[0] + flat.size].reshape(index.shape + column.shape[1:])
        return column[index]

    def _element(self, k):
        return Record(self, int(k)) if isinstance(self._data, dict) else self._data[k]

    def __getattr__(self, name):
        if name.startswith("_") or not self._has(name):
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        return self._field(name.upper())

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._field(self._name(key))
        found = self._index[key]
        return self._view(found) if isinstance(found, _nm.ndarray) else self._element(found)

    def __setitem__(self, key, value):
        if isinstance(key, str):
            column = self._data[self._name(key)]
            if isinstance(column, list):
                self[key][...] = value
            else:
                column[self._index] = value
            return
        found = self._index[key]
        if not isinstance(found, _nm.ndarray):
            self._set(found, value)
            return
        if isinstance(value, (list, tuple)) and not isinstance(self._data, dict):
            value = as_cells(value)
        if isinstance(value, _nm.ndarray) and value.ndim:
            value = as_objects(value)
        if isinstance(value, ObjectArray):
            given = [value._element(k) for k in _nm.broadcast_to(value._index, found.shape).ravel()]
        else:
            given = [value] * found.size
        for k, x in zip(found.ravel(), given, strict=True):
            self._set(k, x)

    def _set(self, k, value):
        if isinstance(self._data, dict):
            for column, x in zip(self._data.values(), value, strict=True):
                column[int(k)] = x
        else:
            self._data[k] = value

    @property
    def dtype(self):
        if not isinstance(self._data, dict):
            return ObjectDtype()
        return ObjectDtype({name: ObjectDtype() if isinstance(c, list) else c.dtype for name, c in self._data.items()})

    shape = property(lambda self: self._index.shape)
    ndim = property(lambda self: self._index.ndim)
    size = property(lambda self: self._index.size)
    T = property(lambda self: self._view(self._index.T))
    flat = property(lambda self: self.ravel())

    def reshape(self, *shape, order="C"):
        return self._view(self._index.reshape(*shape, order=order))

    def ravel(self, order="C"):
        return self._view(self._index.ravel(order))

    def squeeze(self, axis=None):
        return self._view(self._index.squeeze(axis))

    def transpose(self, *axes):
        return self._view(self._index.transpose(*axes))

    def copy(self, order="C"):
        """An array with the same elements that does not change with this one."""
        flat = self._index.ravel(order)
        pick = {name: [c[k] for k in flat] if isinstance(c, list) else c[flat] for name, c in self._data.items()} if (
            isinstance(self._data, dict)) else [self._data[k] for k in flat]
        new = self._view(_nm.arange(flat.size).reshape(self.shape, order=order))
        new._data = pick
        return new

    def flatten(self, order="C"):
        return self.ravel(order).copy()

    def item(self, *index):
        if not index and self.size != 1:
            raise ValueError("can only convert an array of size 1 to a Python scalar")
        flat = len(index) < 2 and not (index and isinstance(index[0], tuple))
        return self.ravel()[index[0] if index else 0] if flat else self[index if len(index) > 1 else index[0]]

    def tolist(self):
        if self.ndim:
            return [x.tolist() if self.ndim > 1 else x for x in self]
        return self.item()

    def __array__(self, dtype=None, copy=None):
        """An array of NumPy, which asks for it: of objects, or a structured one."""
        import numpy as np

        own = self.dtype
        x = np.empty(self.shape, object if own.names is None else [(name, "O" if d.kind == "O" else d.str)
                                                                   for name, d in own.fields.items()])
        for i, item in zip(np.ndindex(self.shape), self.ravel(), strict=True):
            x[i] = item if own.names is None else tuple(item)
        return x if dtype is None else x.astype(dtype)

    def __len__(self):
        return len(self._index)

    def __iter__(self):
        if self.ndim == 1:
            return map(self._element, self._index.tolist())
        return (self[i] for i in range(len(self)))

    def __bool__(self):
        if self.size > 1:
            raise ValueError("The truth value of an array with more than one element is ambiguous. "
                             "Use a.any() or a.all()")
        return bool(self.size and self.item())

    def __eq__(self, other):
        """Which elements have the same content, as arrays also do."""
        if isinstance(other, (list, tuple)):
            other = as_cells(other)
        if not hasattr(other, "shape") or not hasattr(other, "ravel"):
            return _nm.array([_same(x, other) for x in self.ravel()], dtype=bool).reshape(self.shape)
        if self.shape != other.shape:
            return False
        return _nm.array(list(map(_same, self.ravel(), other.ravel())), dtype=bool).reshape(self.shape)

    def __ne__(self, other):
        equal = self == other
        return not equal if isinstance(equal, bool) else ~equal

    def __repr__(self):
        return f"{type(self).__name__}({self.tolist()!r}, dtype={self.dtype.names or 'object'})"


def as_objects(x):
    """The elements of an array, also of one of NumPy with objects, as an :class:`ObjectArray`; anything else is one."""
    if isinstance(x, ObjectArray):
        return x
    if not hasattr(x, "dtype"):
        return ObjectArray([x], ())
    flat = x.reshape(-1)
    if x.dtype.names is None:
        return ObjectArray(list(flat), x.shape)
    fields = {}
    for name in x.dtype.names:
        column = flat[name]
        fields[name] = list(column) if column.dtype.hasobject else _nm.array(column)
    return ObjectArray(fields, x.shape)


def as_cells(items):
    """Nested lists as an array of as many dimensions as they have the same length at every level."""
    shape, level = [], [items]
    while (level and len(shape) < 32 and all(isinstance(x, (list, tuple)) for x in level)
           and len({len(x) for x in level}) == 1):
        shape.append(len(level[0]))
        level = [x for row in level for x in row]
    return ObjectArray(level, shape)
