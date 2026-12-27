"""Functions of BLAS and LAPACK as SciPy has them from f2py: conversion of arguments, checks and function objects.

A family, such as ``gemv``, is one Python function whose first argument is the :class:`Routine` that is called, such as
``dgemv``. Its signature is that of SciPy, with the defaults of f2py (``None`` also stands for each of them). It converts
the arguments with the methods of the routine, checks them, and calls ``f.run`` with integers, scalars and arrays in the
order that the core has for the family.
"""

import inspect as _inspect
import warnings as _warnings

import numers as _nm

from ._structured import ComplexWarning

DTYPES = {"s": _nm.dtype("float32"), "d": _nm.dtype("float64"), "c": _nm.dtype("complex64"), "z": _nm.dtype("complex128")}


class error(Exception):
    """An argument of a BLAS or LAPACK function does not pass a check."""


def _ordinal(i):
    return f"{i}{'th' if i % 100 in (11, 12, 13) else {1: 'st', 2: 'nd', 3: 'rd'}.get(i % 10, 'th')}"


class Routine:
    """A function of BLAS or LAPACK for one element type.

    ``typecode`` (and ``prefix``) is its letter, ``s``, ``d``, ``c`` or ``z``, ``dtype`` the type of its arrays, and
    ``int_dtype`` that of its integer arrays. Input arrays are never written to, whatever ``overwrite_*`` is.
    """

    def __init__(self, name, family, typecode, core, module_name, int_dtype):
        self.__name__ = self.__qualname__ = name
        self.__doc__ = f"``{name}``: {family.__doc__}"
        self.typecode = self.prefix = typecode
        self.dtype = DTYPES[typecode]
        self.int_dtype = int_dtype
        self.module_name = module_name
        self._family = family
        self._core = core

    def __call__(self, *args, **kwargs):
        return self._family(self, *args, **kwargs)

    def __repr__(self):
        return f"<function {self.__name__} of sciers.linalg>"

    @property
    def __signature__(self):
        signature = _inspect.signature(self._family)
        return signature.replace(parameters=list(signature.parameters.values())[1:])

    def run(self, ints, scalars, arrays):
        """The result of the core, or a tuple if there are more than one."""
        results = self._core(self.__name__, ints, scalars, arrays)
        return results[0] if len(results) == 1 else tuple(results)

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

    def flag(self, name, value):
        """0, which is the default, or 1."""
        value = self.whole(name, value, 0)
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
        try:
            try:
                return complex(value)
            except TypeError:
                return complex(_nm.asarray(value).reshape(-1)[0].item())
        except (TypeError, ValueError, IndexError, AttributeError) as e:
            kind = ValueError if isinstance(value, str) else TypeError
            raise kind(f"{self.__name__}() {self.place(name)} can't be converted to a number") from e

    # -- arrays -----------------------------------------------------------------------------------------------------

    def array(self, name, value):
        """An array, whose number of axes does not matter: a vector is its elements in Fortran order."""
        a = _nm.asarray(value)
        if a.dtype.kind == "c" and self.typecode in "sd":
            _warnings.warn("Casting complex values to real discards the imaginary part", ComplexWarning, stacklevel=5)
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


def best_type(arrays=(), dtype=None):
    """``find_best_blas_type``."""
    def score(dtype):
        return next((i for i, chars in enumerate(("?bBhHef", "iIlLqQdg", "F", "DG")) if dtype.char in chars), 1)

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

    ``names`` are triples of name, family and letter, and ``families`` a module.
    """
    return tuple({name: Routine(name, getattr(families, family), letter, core, module, _nm.dtype(ints))
                  for name, family, letter in names}
                 for module, ints in ((module_name, "int32"), (f"{module_name}_64", "int64")))


def find(names, arrays, dtype, ilp64, library, tables, alias):
    """``get_blas_funcs`` and ``get_lapack_funcs``."""
    if isinstance(ilp64, str) and ilp64 != "preferred":
        raise ValueError(f"Invalid value for ilp64 = {ilp64!r}.")
    table = tables[bool(ilp64)]
    prefix = best_type(arrays, dtype)[0]
    found = []
    for name in (names,) if isinstance(names, str) else names:
        name = alias.get(prefix + name, prefix + name)
        if name not in table:
            raise ValueError(f"{library} function {name} could not be found")
        found.append(table[name])
    return found[0] if isinstance(names, str) else found
