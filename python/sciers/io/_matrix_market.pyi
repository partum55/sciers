from os import PathLike
from typing import IO, Any, Literal

from numers import Array
from numers.typing import ArrayLike

from ..sparse import coo_array, coo_matrix

__all__ = ["mminfo", "mmread", "mmwrite"]

type _File = str | PathLike[str] | IO[Any]

def spmatrix_warning() -> None: ...
def mminfo(source: _File) -> tuple[int, int, int, str, str, str]: ...
def mmread(source: _File, *, spmatrix: bool | None = ...) -> Array | coo_array | coo_matrix: ...
def mmwrite(target: _File, a: ArrayLike | Any, comment: str | None = ..., field: str | None = ...,
            precision: int | None = ...,
            symmetry: Literal["AUTO", "general", "symmetric", "skew-symmetric", "hermitian"] | None = ...) -> None: ...
