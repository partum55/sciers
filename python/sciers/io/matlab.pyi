from collections.abc import Iterable, Mapping
from io import BytesIO
from os import PathLike
from typing import IO, Any, Literal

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

__all__ = ["MatReadError", "MatReadWarning", "MatWriteError", "MatWriteWarning", "MatlabFunction", "MatlabObject",
           "MatlabOpaque", "loadmat", "mat_struct", "matfile_version", "savemat", "varmats_from_mat", "whosmat"]

type _File = str | PathLike[str] | IO[bytes]

def loadmat(file_name: _File, mdict: dict[str, Any] | None = ..., appendmat: bool = ..., *, spmatrix: bool | None = ...,
            variable_names: str | Iterable[str] | None = ..., byte_order: str | None = ..., mat_dtype: bool = ...,
            squeeze_me: bool = ..., chars_as_strings: bool = ..., matlab_compatible: bool = ...,
            struct_as_record: bool = ..., verify_compressed_data_integrity: bool = ..., simplify_cells: bool = ...,
            uint16_codec: str | None = ...) -> dict[str, Any]: ...
def savemat(file_name: _File, mdict: Mapping[str, Any], appendmat: bool = ..., format: Literal["5", "4"] = ...,
            long_field_names: bool = ..., do_compression: bool = ..., oned_as: Literal["row", "column"] = ...) -> None: ...
def whosmat(file_name: _File, appendmat: bool = ..., *, byte_order: str | None = ..., mat_dtype: bool = ...,
            squeeze_me: bool = ..., chars_as_strings: bool = ..., matlab_compatible: bool = ...,
            struct_as_record: bool = ..., verify_compressed_data_integrity: bool = ..., simplify_cells: bool = ...,
            uint16_codec: str | None = ...) -> list[tuple[str, tuple[int, ...], str]]: ...
def matfile_version(file_name: _File, *, appendmat: bool = ...) -> tuple[int, int]: ...
def varmats_from_mat(file_obj: IO[bytes]) -> list[tuple[str, BytesIO]]: ...
