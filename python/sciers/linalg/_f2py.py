"""Functions of BLAS and LAPACK as SciPy has them from f2py: conversion of arguments, checks and function objects.

A family, such as ``gemv``, is one Python function whose first argument is the :class:`Routine` that is called, such as
``dgemv``. Its signature is that of SciPy, with the defaults of f2py (``None`` also stands for each of them). It converts
the arguments with the methods of the routine, checks them, and calls ``f.run`` with integers, scalars and arrays in the
order that the core has for the family.
"""

import inspect as _inspect
import warnings as _warnings

import numers as _nm

from .._sciers import _blas
from ._structured import ComplexWarning

DTYPES = {"s": _nm.dtype("float32"), "d": _nm.dtype("float64"), "c": _nm.dtype("complex64"), "z": _nm.dtype("complex128")}


class error(Exception):
    """An argument of a BLAS or LAPACK function does not pass a check."""


def _ordinal(i):
    return f"{i}{'th' if i % 100 in (11, 12, 13) else {1: 'st', 2: 'nd', 3: 'rd'}.get(i % 10, 'th')}"


class Routine(_blas.Quick):
    """A function of BLAS or LAPACK for one element type.

    ``typecode`` (and ``prefix``) is its letter, ``s``, ``d``, ``c`` or ``z``, ``dtype`` the type of its arrays, and
    ``int_dtype`` that of its integer arrays. Input arrays are never written to, whatever ``overwrite_*`` is.
    Calls go through the class in Rust, which gives plain arrays straight to the core and all else to ``_family``.
    """

    def __new__(cls, name, family, typecode, core, module_name, int_dtype):
        return super().__new__(cls, name, module_name.startswith("fblas"), int_dtype == _nm.int32,
                               family.__code__.co_varnames[1:family.__code__.co_argcount])

    def __init__(self, name, family, typecode, core, module_name, int_dtype):
        self.__name__ = self.__qualname__ = name
        self.__doc__ = f"``{name}``: {family.__doc__}"
        self.typecode = self.prefix = typecode
        self.dtype = DTYPES[typecode]
        self.int_dtype = int_dtype
        self.module_name = module_name
        self._family = family
        self._core = core

    def __repr__(self):
        return f"<function {self.__name__} of sciers.linalg>"

    @property
    def __signature__(self):
        signature = _inspect.signature(self._family)
        return signature.replace(parameters=list(signature.parameters.values())[1:])

    @property
    def is_real(self):
        return self.typecode in "sd"

    @property
    def adjoint(self):
        """The letter of the adjoint, which for real numbers is that of the transpose."""
        return "t" if self.is_real else "c"

    def core(self, family, ints, scalars, arrays):
        """The results of a function of the core for the same element type."""
        ints = [ord(i) if isinstance(i, str) else i for i in ints]
        results = self._core(self.typecode + family, ints, [complex(x) for x in scalars], arrays)
        return [x.astype(self.int_dtype) if getattr(x, "dtype", None) == _nm.int64 else x for x in results]

    def run(self, ints, scalars, arrays, work=None):
        """The result of the core, or a tuple if there are more than one.

        ``work``, for LAPACK, tells of its work array: the size that was asked for, the one that the reference has as the
        best, the place among the results and their number. For a size of -1 the work array is the only result that counts.
        """
        if work is not None:
            lwork, best, at, count = work
            if lwork == -1:
                results = [_nm.empty((0,), dtype=self.dtype) for _ in range(count - 1)] + [0]
                results[at] = self.work(1, best)
                return tuple(results)
        if self.__name__[:1] == self.typecode and self.module_name.startswith("flapack"):
            results = self.core(self.__name__[1:], ints, scalars, arrays)
        else:
            results = self._core(self.__name__, ints, scalars, arrays)
        if work is not None:
            results.insert(at, self.work(lwork, best))
        return results[0] if len(results) == 1 else tuple(results)

    def work(self, lwork, best):
        """A work array of LAPACK, which tells its best size in the first element."""
        work = _nm.zeros((max(lwork, 1),), dtype=self.dtype)
        work[0] = self._size(max(best, 1))
        return work

    def _size(self, size):
        """A size of a work array in the precision of the function, rounded up."""
        if self.typecode in "sc" and size > 1 << 24:
            rounded = _nm.float32(size)
            size = rounded if rounded >= size else _nm.nextafter(rounded, _nm.float32("inf"))
        return float(size)

    def sizes(self, **sizes):
        """The sizes of the arrays ``work``, ``iwork`` and ``rwork`` as LAPACK gives them, and ``info``."""
        kinds = {"work": float if self.is_real else complex, "iwork": int, "rwork": float}
        return (*(kinds[k](self._size(max(v, 1)) if k != "iwork" else max(v, 1)) for k, v in sizes.items()), 0)

    # -- messages ---------------------------------------------------------------------------------------------------

    def place(self, name):
        """How f2py calls an argument: ``2nd argument a``, ``1st keyword n``, or ``hidden m`` if it is none."""
        parameters = self.__signature__.parameters
        if name not in parameters:
            return f"hidden {name}"
        given = parameters[name].default is _inspect.Parameter.empty
        same = [p.name for p in parameters.values() if (p.default is _inspect.Parameter.empty) == given]
        return f"{_ordinal(same.index(name) + 1)} {'argument' if given else 'keyword'} {name}"

    def check(self, passed, condition, name, value=None):
        """Raises :class:`error` for the argument ``name`` unless ``passed``."""
        if not passed:
            found = "" if value is None else f": {self.__name__}:{name}={value}"
            raise error(f"({condition}) failed for {self.place(name)}{found}")

    # -- numbers ----------------------------------------------------------------------------------------------------

    def whole(self, name, value, default=None):
        """An integer, as f2py takes it: cut off if it is none, and the first element of an array."""
        if type(value) is int:
            return value
        if value is None and default is not None:
            return default
        try:
            if not isinstance(value, str):
                try:
                    return int(value)
                except TypeError:
                    return int(_nm.asarray(value).reshape(-1)[0].item().real)
        except (TypeError, IndexError, AttributeError):
            pass
        kind = ValueError if isinstance(value, str) else TypeError
        raise kind(f"{self.__name__}() {self.place(name)} can't be converted to int")

    def flag(self, name, value, default=0):
        """0 or 1."""
        value = self.whole(name, value, default)
        self.check(value in (0, 1), f"{name}==0||{name}==1", name, value)
        return value

    def op(self, name, value):
        """0 for the matrix, which is the default, 1 for its transpose, or 2 for its adjoint."""
        value = self.whole(name, value, 0)
        self.check(0 <= value <= 2, f"{name}>=0 && {name} <=2", name, value)
        return value

    def step(self, name, value):
        """An increment, 1 by default."""
        value = self.whole(name, value, 1)
        self.check(value != 0, f"{name}>0||{name}<0", name, value)
        return value

    def number(self, name, value, default=None):
        """A scalar, or the first element of an array."""
        if value is None:
            value = default
        if type(value) is float:
            return complex(value)
        try:
            try:
                return complex(value)
            except TypeError:
                return complex(_nm.asarray(value).reshape(-1)[0].item())
        except (TypeError, ValueError, IndexError, AttributeError) as e:
            kind = ValueError if isinstance(value, str) else TypeError
            raise kind(f"{self.__name__}() {self.place(name)} can't be converted to a number") from e

    def real(self, name, value, default=None):
        """A real number, the real part of a complex one."""
        return self.number(name, value, default).real

    def letter(self, name, value, default=None):
        """The first character of a string, in lower case."""
        value = default if value is None else value
        if isinstance(value, bytes):
            value = value.decode("latin-1")
        if not isinstance(value, str):
            raise TypeError(f"{self.__name__}() {self.place(name)} is not a string")
        return value[:1].lower() or " "

    # -- arrays -----------------------------------------------------------------------------------------------------

    def array(self, name, value):
        """An array, whose number of axes does not matter: a vector is its elements in Fortran order."""
        if type(value) is _nm.Array and value.dtype is self.dtype:
            return value
        a = _nm.asarray(value)
        if a.dtype.kind == "c" and self.typecode in "sd":
            _warnings.warn("Casting complex values to real discards the imaginary part", ComplexWarning, stacklevel=4)
        return a

    def matrix(self, name, value, rows=None, cols=None):
        """An array and the two sizes it has as a matrix, which are checked if they are given.

        A vector is a column. Of more than two axes, those of length 1 are left out, and what follows the first is one.
        """
        a = self.array(name, value)
        if a.ndim == 2:
            m, n = a.shape
        elif a.ndim < 2:
            m, n = a.size, 1
        else:
            m = next((d for d in a.shape if d != 1), 1)
            n = a.size // m if m else 0
        for axis, (want, got) in enumerate(((rows, m), (cols, n))):
            if want is not None and want != got:
                raise ValueError(f"{self.__name__}: failed to create array from the {self.place(name)} -- "
                                 f"{axis}-th dimension must be fixed to {want} but got {got}")
        return a, m, n

    def vector(self, name, value, size=None):
        """An array and the number of its elements, which is checked if ``size`` is given."""
        a = self.array(name, value)
        size = None if size is None else max(size, 0)
        if size is not None and a.size != size and not (size == 0 and a.size == 1):
            raise ValueError(f"{self.__name__}: failed to create array from the {self.place(name)} -- "
                             f"0-th dimension must be fixed to {size} but got {a.size}")
        return a, a.size

    def maybe(self, name, value, *dims):
        """An array of this shape, or ``None``."""
        if value is None:
            return None
        return self.vector(name, value, *dims)[0] if len(dims) == 1 else self.matrix(name, value, *dims)[0]

    def selected(self, name, value, size):
        """How many elements of a vector of flags are set."""
        return int((self.vector(name, value, size)[0] != 0).sum())

    def span(self, name, value, offset, step, n, inc, off, count="n"):
        """A vector of which ``n`` elements are used, ``step`` apart. ``None`` stands for zeros, as many as needed."""
        if value is None and off == "offy":
            a, size = None, 1 + offset + (n - 1) * abs(step)
        else:
            a = self.array(name, value)
            size = a.size
        self.check(0 <= offset < size, f"{off}>=0 && {off}<len({name})", name)
        self.check(size > offset + (n - 1) * abs(step), f"len({name})>{off}+({count}-1)*abs({inc})", name)
        return a


# The place in "sdcz" of the letter for elements of each type.
_SCORES = {char: i for i, chars in enumerate(("?bBhHef", "iIlLqQdg", "F", "DG")) for char in chars}


def best_type(arrays=(), dtype=None):
    """``find_best_blas_type``."""
    def score(dtype):
        return _SCORES.get(dtype.char, 1)

    fortran = False
    if arrays:
        scores = [score(a.dtype) for a in arrays]
        best = max(scores)
        fortran = bool(arrays[scores.index(best)].flags.f_contiguous)
        if best == 2 and 1 in scores:
            best = 3
    else:
        best = score(dtype if hasattr(dtype, "char") else _nm.dtype("float64" if dtype is None else dtype))
    prefix = "sdcz"[best]
    return prefix, DTYPES[prefix], fortran


def routines(names, families, core, module_name):
    """All routines by name: first those with 32-bit integer arrays, then those with 64-bit ones.

    ``names`` are triples of name, family and letter, and ``families`` a module. The function of a family may be another one
    for complex numbers, whose name ends in ``_complex``.
    """
    names = list(names)

    def function(family, letter):
        found = getattr(families, family)
        return found if letter in "sd" else getattr(families, f"{family}_complex", found)

    return tuple({name: Routine(name, function(family, letter), letter, core, module, _nm.dtype(ints))
                  for name, family, letter in names}
                 for module, ints in ((module_name, "int32"), (f"{module_name}_64", "int64")))


def find(names, arrays, dtype, ilp64, library, tables, alias):
    """``get_blas_funcs`` and ``get_lapack_funcs``."""
    if isinstance(ilp64, str) and ilp64 != "preferred":
        raise ValueError(f"Invalid value for ilp64 = {ilp64!r}.")
    table = tables[bool(ilp64)]
    if not isinstance(dtype, type):  # a number stands for its type
        dtype = getattr(dtype, "dtype", dtype)
    prefix = best_type(arrays, dtype)[0]
    found = []
    for name in (names,) if isinstance(names, str) else names:
        name = alias.get(prefix + name, prefix + name)
        if name not in table:
            raise ValueError(f"{library} function {name} could not be found")
        found.append(table[name])
    return found[0] if isinstance(names, str) else found
