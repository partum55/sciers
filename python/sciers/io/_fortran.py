"""Unformatted sequential files of Fortran: records between two copies of their size."""

import warnings

import numers as _nm

from ._read import read_most

__all__ = ["FortranEOFError", "FortranFile", "FortranFormattingError"]


class FortranEOFError(TypeError, OSError):
    """The file ends after a record, where one more was to be read."""


class FortranFormattingError(TypeError, OSError):
    """The file ends within a record."""


class FortranFile:
    """A file that Fortran writes with ``form="unformatted"`` and sequential access.

    Its format is not standard. This is that of most compilers, also of gfortran and ifort for records up to 2 GB.

    Parameters
    ----------
    filename : str, path or file-like
        The file.
    mode : {"r", "w"}, optional
        Whether to read or write a file that is given by name.
    header_dtype : dtype, optional
        The type of the sizes of records, ``uint32`` by default.

    Examples
    --------
    >>> import io
    >>> import numers as nm
    >>> from sciers.io import FortranFile
    >>> f = FortranFile(io.BytesIO(), "w")
    >>> f.write_record(nm.array([1, 2, 3], dtype="i4"))
    >>> _ = f._fp.seek(0)
    >>> f.read_ints()
    array([1, 2, 3], dtype=int32)
    """

    def __init__(self, filename, mode="r", header_dtype="uint32"):
        if header_dtype is None:
            raise ValueError("Must specify dtype")
        self._header_dtype = _nm.dtype(header_dtype)
        if self._header_dtype.kind not in "iu":
            raise ValueError("The sizes of records must be integers.")
        if self._header_dtype.kind != "u":
            warnings.warn("Given a dtype which is not unsigned.", stacklevel=2)
        if mode not in ("r", "w"):
            raise ValueError("mode must be either r or w")
        self._fp = filename if hasattr(filename, "seek") else open(filename, f"{mode}b")  # noqa: SIM115

    def _read_size(self, eof_ok=False):
        size = self._fp.read(self._header_dtype.itemsize)
        if not size and eof_ok:
            raise FortranEOFError("End of file occurred at end of record")
        if len(size) < self._header_dtype.itemsize:
            raise FortranFormattingError("End of file in the middle of the record size")
        return int(_nm.frombuffer(size, self._header_dtype)[0])

    def write_record(self, *items):
        """Writes arrays, one after the other in row-major order, as one record."""
        items = [_nm.asarray(item) for item in items]
        size = _nm.array([sum(item.nbytes for item in items)], self._header_dtype).tobytes()
        self._fp.write(size)
        for item in items:
            self._fp.write(item.tobytes())
        self._fp.write(size)

    def read_record(self, *dtypes, dtype=None):
        """The next record.

        Parameters
        ----------
        *dtypes, dtype : dtype
            What the record has. With one dtype it can be any number of times in the record, with more each is there
            once. A dtype can have a shape, such as ``"(3,2)f8"``, which is that of Fortran in the opposite order.

        Returns
        -------
        Array or tuple of Array
            An array for each dtype, with one element if there are many.

        Raises
        ------
        FortranEOFError
            If there is no other record.
        FortranFormattingError
            If the file ends within the record.
        """
        if dtype is not None:
            dtypes += (dtype,)
        if not dtypes:
            raise ValueError("Must specify at least one dtype")
        dtypes = [_nm.dtype(item) for item in dtypes]
        block = sum(item.itemsize for item in dtypes)
        size = self._read_size(eof_ok=True)
        if size < 0 or not block or size % block:
            raise ValueError(f"Size obtained ({size}) is not a multiple of the dtypes given ({block}).")
        if len(dtypes) > 1 and size != block:
            raise ValueError(f"Size obtained ({size}) does not match with the expected size ({block}) of multi-item "
                             "record")
        found = []
        for item in dtypes:
            data = read_most(self._fp, size // block * item.itemsize)
            if len(data) < size // block * item.itemsize:
                raise FortranFormattingError("End of file in the middle of a record")
            x = _nm.frombuffer(data, item)
            found.append(x[0] if item.shape and len(x) == 1 else x)
        if self._read_size() != size:
            raise ValueError("Sizes do not agree in the header and footer for this record - check header dtype")
        return found[0] if len(found) == 1 else tuple(found)

    def read_ints(self, dtype="i4"):
        """The next record, of integers."""
        return self.read_record(dtype)

    def read_reals(self, dtype="f8"):
        """The next record, of floating-point numbers."""
        return self.read_record(dtype)

    def close(self):
        """Closes the file."""
        self._fp.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
