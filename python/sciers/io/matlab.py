"""``scipy.io.matlab``: MAT-files of MATLAB, of versions 4 and 5 (which MATLAB writes until version 7.2)."""

import contextlib
import warnings

import numers as _nm

from ..sparse import coo_matrix, csc_matrix, issparse
from . import _mat4, _mat5
from ._mat5 import (
    MatlabFunction,
    MatlabObject,
    MatlabOpaque,
    MatReadError,
    MatReadWarning,
    MatWriteError,
    MatWriteWarning,
    mat_struct,
)
from ._matrix_market import spmatrix_warning

__all__ = ["MatReadError", "MatReadWarning", "MatWriteError", "MatWriteWarning", "MatlabFunction", "MatlabObject",
           "MatlabOpaque", "loadmat", "mat_struct", "matfile_version", "savemat", "varmats_from_mat", "whosmat"]

_ORDERS = {"<": "<", "little": "<", "l": "<", "le": "<", ">": ">", "big": ">", "b": ">", "be": ">", "=": "<",
           "native": "<", "s": ">", "swapped": ">"}
if _nm.dtype("i4").newbyteorder("=").str[0] == ">":
    _ORDERS |= {"=": ">", "native": ">", "s": "<", "swapped": "<"}


@contextlib.contextmanager
def _open(file, appendmat, mode="rb"):
    """``file`` if it can be read or written, or else the file of that name, perhaps without its ``.mat``."""
    if hasattr(file, "read" if mode == "rb" else "write"):
        yield file
        return
    try:
        f = open(file, mode)  # noqa: SIM115
    except OSError as e:
        if not isinstance(file, str):
            raise OSError("Reader needs file name or open file-like object") from e
        if not appendmat or file.endswith(".mat"):
            raise
        f = open(file + ".mat", mode)  # noqa: SIM115
    with f:
        yield f


def _version(f):
    f.seek(0)
    head = f.read(20)
    if len(head) < 20:
        raise MatReadError("Mat file appears to be truncated")
    if not any(head):
        raise MatReadError("Mat file appears to be corrupt (first 20 bytes == 0)")
    if 0 in head[:4]:  # as in no text, which files of version 5 start with
        f.seek(0)
        return 0, 0
    f.seek(124)
    test = f.read(4)
    f.seek(0)
    if len(test) < 4:
        raise MatReadError("Mat file appears to be truncated")
    major = int(test[2] == ord("I"))
    version = test[major], test[1 - major]
    if version[0] not in (1, 2):
        raise ValueError("Unknown mat file type, version {}, {}".format(*version))
    return version


class _Reading:
    """The options of ``loadmat``, and what they do to arrays."""

    def __init__(self, f, byte_order=None, mat_dtype=False, squeeze_me=False, chars_as_strings=True,
                 matlab_compatible=False, struct_as_record=True, verify_compressed_data_integrity=True,
                 simplify_cells=False, uint16_codec=None):
        major, _ = _version(f)
        if major == 2:
            raise NotImplementedError("Please use HDF reader for matlab v7.3 files, e.g. h5py")
        self.format = _mat5 if major else _mat4
        if byte_order:
            if byte_order.lower() not in _ORDERS:
                raise ValueError(f"We cannot handle byte order {byte_order}")
            self.byte_order = _ORDERS[byte_order.lower()]
        elif major:
            f.seek(126)
            self.byte_order = "<" if f.read(2) == b"IM" else ">"
        else:
            self.byte_order = _mat4.byte_order(f.read(4))
        if matlab_compatible:
            mat_dtype, squeeze_me, chars_as_strings = True, False, False
        self.mat_dtype, self.chars_as_strings, self.verify = mat_dtype, chars_as_strings, verify_compressed_data_integrity
        self.simplify = simplify_cells
        self.squeeze_me = squeeze_me or simplify_cells
        self.struct_as_record = struct_as_record and not simplify_cells
        self.codec = uint16_codec or "utf-8"
        # Of codecs with one byte for a space, only the low bytes of the 16 bits are of use.
        self.one_byte = len("  ".encode(self.codec)) - len(" ".encode(self.codec)) == 1

    def strings(self, x):
        """Characters as strings, over the last axis, if they are asked for so."""
        if not self.chars_as_strings:
            return x
        *shape, length = x.shape
        if not length:
            return _nm.empty((0,) if x.ndim == 2 else (*shape[:-1], 0), x.dtype)
        if not x.size:
            return _nm.empty(shape, f"U{length}")
        return _nm.ascontiguousarray(x).view(f"U{length}").reshape(shape)

    def squeezed(self, x):
        """``x`` without axes of length 1, and the element itself if there is only one, unless it is a struct."""
        if not self.squeeze_me:
            return x
        if not x.size:
            return x.reshape(-1)
        x = x.squeeze()
        return x if x.ndim or x.dtype.names is not None else x.item()

    def shape(self, dims):
        return tuple(n for n in dims if n != 1) if self.squeeze_me else tuple(dims)


class _Writing:
    """The options of ``savemat``."""

    global_vars = ()

    def __init__(self, oned_as, long_field_names, do_compression):
        self.oned_as, self.long_field_names, self.do_compression = oned_as, long_field_names, do_compression

    def dims(self, x):
        """The shape that MATLAB gives ``x``, which has at least two dimensions."""
        shape = x.shape
        if len(shape) > 1:
            return shape
        if not shape:
            return 1, 1
        if shape == (0,):
            return 0, 0
        if self.oned_as not in ("row", "column"):
            raise ValueError(f'1-D option "{self.oned_as}" is strange')
        return (1, *shape) if self.oned_as == "row" else (*shape, 1)

    def characters(self, x):
        """Strings as characters over a new last axis, with spaces at the end of the shorter ones."""
        size = max(x.itemsize // (4 if x.dtype.kind == "U" else 1), 1)
        x = _nm.ascontiguousarray(x.astype(x.dtype.newbyteorder("=")))
        x = x.reshape(x.shape or (1,))
        codes = x.view("u4" if x.dtype.kind == "U" else "u1").reshape(*x.shape, size)
        codes = _nm.where(codes == 0, codes.dtype.type(32), codes)
        return _nm.ascontiguousarray(codes).view(f"{x.dtype.kind}1")


def loadmat(file_name, mdict=None, appendmat=True, *, spmatrix=None, variable_names=None, **kwargs):
    """The variables of a MAT-file.

    Parameters
    ----------
    file_name : str, path or file-like
        The file. If there is none of that name, ``.mat`` is added to it.
    mdict : dict, optional
        Where to put the variables.
    appendmat : bool, optional
        Whether to look for the name with ``.mat``.
    spmatrix : bool, optional
        Whether sparse variables are matrices or arrays. They are matrices with a ``DeprecationWarning`` if this is not
        given, as in SciPy.
    variable_names : str or sequence of str, optional
        The variables to read. All, by default.
    byte_order : str, optional
        ``"little"``, ``"big"`` or ``"native"``, if the file is not to say.
    mat_dtype : bool, optional
        Whether arrays have the dtype that they have in MATLAB, not that with which they are in the file.
    squeeze_me : bool, optional
        Whether to leave out axes of length 1, which gives the elements of arrays of one element.
    chars_as_strings : bool, optional
        Whether arrays of characters become arrays of strings, which is the default.
    matlab_compatible : bool, optional
        The arrays as MATLAB has them: ``mat_dtype`` without ``squeeze_me`` and ``chars_as_strings``.
    struct_as_record : bool, optional
        Whether structs are arrays with fields, which is the default, or arrays of ``mat_struct``.
    verify_compressed_data_integrity : bool, optional
        Whether to refuse compressed variables that are longer than they should be, which is the default.
    simplify_cells : bool, optional
        Whether to give structs as dictionaries, and cells with them as lists.
    uint16_codec : str, optional
        The codec of characters of 16 bits, UTF-8 by default.

    Returns
    -------
    dict
        The variables by name, and ``__header__``, ``__version__`` and ``__globals__``. ``numers`` has no arrays of
        objects: cells and structs are arrays of a class of sciers, with the indexing, shape and iteration of an array.
    """
    if isinstance(variable_names, str):
        variable_names = [variable_names]
    elif variable_names is not None:
        variable_names = list(variable_names)
    with _open(file_name, appendmat) as f:
        options = _Reading(f, **kwargs)
        found = options.format.variables(f, options, variable_names)
    for name, x in found.items():
        if issparse(x):
            if spmatrix is None:
                spmatrix_warning()
                spmatrix = True
            if spmatrix:
                found[name] = coo_matrix(x) if x.format == "coo" else csc_matrix(x)
        elif options.simplify:
            found[name] = _mat5.simplified(x)
    if mdict is None:
        return found
    mdict.update(found)
    return mdict


def savemat(file_name, mdict, appendmat=True, format="5", long_field_names=False, do_compression=False, oned_as="row"):
    """Writes variables to a MAT-file.

    Parameters
    ----------
    file_name : str, path or file-like
        The file. If one cannot be made by that name, ``.mat`` is added to it.
    mdict : dict
        The variables by name: arrays, sparse arrays, strings, numbers, dictionaries for structs, and lists, which are
        cells if they are no regular arrays. Names that start with ``_``, and those of fields that start with ``_`` or a
        digit, are left out with a ``MatWriteWarning``.
    appendmat : bool, optional
        Whether ``.mat`` may be added to the name.
    format : {"5", "4"}, optional
        The version of the file.
    long_field_names : bool, optional
        Whether the names of fields can have 63 characters, as of MATLAB 7.6, and not only 31.
    do_compression : bool, optional
        Whether to compress the variables.
    oned_as : {"row", "column"}, optional
        What one-dimensional arrays become.
    """
    with _open(file_name, appendmat, "wb") as f:
        if format not in ("4", "5"):
            raise ValueError("Format should be '4' or '5'")
        if format == "4" and long_field_names:
            raise ValueError("Long field names are not available for version 4 files")
        options = _Writing(oned_as, long_field_names, do_compression)
        if format == "4":
            for name, x in mdict.items():
                _mat4.write(f, name, x, options)
            return
        if not hasattr(f, "tell") or f.tell() == 0:
            _mat5.write_header(f)
        for name, x in mdict.items():
            if name == "__function_workspace__":
                name = ""
            elif not name:
                raise ValueError("A variable needs a name.")
            elif name[0] == "_":
                warnings.warn(f"Starting field name with a underscore ({name}) is ignored", MatWriteWarning, stacklevel=2)
                continue
            _mat5.write(f, name, x, options)


def whosmat(file_name, appendmat=True, **kwargs):
    """The name, shape and class of each variable of a MAT-file, without reading the variables.

    The arguments are those of :func:`loadmat`. The classes are ``int8`` to ``uint64``, ``single``, ``double``,
    ``logical``, ``char``, ``cell``, ``struct``, ``object``, ``sparse``, ``function``, ``opaque`` and ``unknown``.
    """
    with _open(file_name, appendmat) as f:
        options = _Reading(f, **kwargs)
        return options.format.listed(f, options)


def matfile_version(file_name, *, appendmat=True):
    """The major and minor version of the format of a file: 0 for MATLAB 4, 1 for 5 to 7.2, 2 for 7.3."""
    with _open(file_name, appendmat) as f:
        return _version(f)


def varmats_from_mat(file_obj):
    """Splits a file of version 5 into files with one variable each.

    It finds variables that :func:`loadmat` cannot read, and all of those with the same name.

    Parameters
    ----------
    file_obj : file-like
        The file.

    Returns
    -------
    list of tuple
        The name of each variable, and an ``io.BytesIO`` with the file.
    """
    return _mat5.split(file_obj, _Reading(file_obj))
