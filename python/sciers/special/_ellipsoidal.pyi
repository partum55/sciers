from typing import Any

from numers import Array

from ._base import _ArrayLike

__all__ = ["ellip_harm", "ellip_harm_2", "ellip_normal"]

def ellip_harm(h2: _ArrayLike, k2: _ArrayLike, n: _ArrayLike, p: _ArrayLike, s: _ArrayLike, signm: _ArrayLike = 1, signn: _ArrayLike = 1) -> Any: ...
def ellip_harm_2(h2: _ArrayLike, k2: _ArrayLike, n: _ArrayLike, p: _ArrayLike, s: _ArrayLike, /, *, out: Array | None = None) -> Any: ...
def ellip_normal(h2: _ArrayLike, k2: _ArrayLike, n: _ArrayLike, p: _ArrayLike, /, *, out: Array | None = None) -> Any: ...
