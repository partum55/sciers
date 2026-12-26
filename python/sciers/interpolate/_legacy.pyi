from collections.abc import Callable
from typing import Any, NoReturn

from numers import Array

type _ArrayLike = Any

__all__ = ["Rbf", "interp2d"]

class Rbf:
    N: int
    xi: Array
    di: Array
    nodes: Array
    mode: str
    norm: str | Callable[..., Any]
    epsilon: float
    smooth: float
    function: str | Callable[..., Any]
    def __init__(self, *args: _ArrayLike, **kwargs: Any) -> None: ...
    @property
    def A(self) -> Array: ...
    def __call__(self, *args: _ArrayLike) -> Array: ...

class interp2d:
    def __init__(self, x: _ArrayLike, y: _ArrayLike, z: _ArrayLike, kind: str = "linear", copy: bool = True,
                 bounds_error: bool = False, fill_value: float | None = None) -> NoReturn: ...
