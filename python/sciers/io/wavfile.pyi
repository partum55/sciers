from os import PathLike
from typing import IO, Any

from numers import Array
from numers.typing import ArrayLike

__all__ = ["WavFileWarning", "read", "write"]

class WavFileWarning(UserWarning): ...

def read(filename: str | PathLike[str] | IO[bytes] | Any, mmap: bool = ...) -> tuple[int, Array]: ...
def write(filename: str | PathLike[str] | IO[bytes], rate: int, data: ArrayLike) -> None: ...
