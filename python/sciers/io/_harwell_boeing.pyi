from os import PathLike
from typing import IO, Any

from ..sparse import csc_array, csc_matrix

__all__ = ["hb_read", "hb_write"]

def hb_read(path_or_open_file: str | PathLike[str] | IO[str], *, spmatrix: bool | None = ...) -> (
    csc_array | csc_matrix): ...
def hb_write(path_or_open_file: str | PathLike[str] | IO[str], m: Any, hb_info: None = ...) -> None: ...
