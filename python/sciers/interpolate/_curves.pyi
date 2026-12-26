from collections.abc import Iterator, Sequence
from typing import Any

from numers import Array

from ._base import BSpline

type _ArrayLike = Any

__all__ = ["generate_knots", "make_splprep", "make_splrep"]

def generate_knots(x: _ArrayLike, y: _ArrayLike, *, w: _ArrayLike | None = None, xb: float | None = None, xe: float | None = None,
                   k: int = 3, s: float = 0, nest: int | None = None, bc_type: str | None = None) -> Iterator[Array]: ...
def make_splrep(x: _ArrayLike, y: _ArrayLike, *, w: _ArrayLike | None = None, xb: float | None = None, xe: float | None = None,
                k: int = 3, s: float = 0, t: _ArrayLike | None = None, nest: int | None = None, bc_type: str | None = None) -> BSpline: ...
def make_splprep(x: Sequence[_ArrayLike] | Array, *, w: _ArrayLike | None = None, u: _ArrayLike | None = None, ub: float | None = None,
                 ue: float | None = None, k: int = 3, s: float = 0, t: _ArrayLike | None = None, nest: int | None = None,
                 bc_type: str | None = None) -> tuple[BSpline, Array]: ...
