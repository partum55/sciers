from os import PathLike
from typing import Any

__all__ = ["readsav"]

def readsav(file_name: str | PathLike[str], idict: dict[str, Any] | None = ..., python_dict: bool = ...,
            uncompressed_file_name: str | PathLike[str] | None = ..., verbose: bool = ...) -> dict[str, Any]: ...
