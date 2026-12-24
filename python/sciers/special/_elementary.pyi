from typing import Any

from numers import Array

from ._base import _ArrayLike, _Four, _One, _Three, _Two

__all__ = ["agm", "boxcox1p", "cbrt", "cosdg", "cosm1", "cotdg", "diric", "ellipeinc", "ellipj", "ellipkinc",
           "elliprc", "elliprd", "elliprf", "elliprg", "elliprj", "exp2", "exp10", "expm1", "inv_boxcox1p", "log1p",
           "powm1", "pseudo_huber", "radian", "round", "sinc", "sindg", "softplus", "tandg"]

agm: _Two
boxcox1p: _Two
cbrt: _One
cosdg: _One
cosm1: _One
cotdg: _One
diric: _Two
ellipeinc: _Two
def ellipj(
    u: _ArrayLike, m: _ArrayLike, /, *, out: tuple[Array, ...] | None = None
) -> tuple[Any, Any, Any, Any]: ...
ellipkinc: _Two
elliprc: _Two
elliprd: _Three
elliprf: _Three
elliprg: _Three
elliprj: _Four
exp10: _One
exp2: _One
expm1: _One
inv_boxcox1p: _Two
log1p: _One
powm1: _Two
pseudo_huber: _Two
radian: _Three
round: _One
def sinc(x: _ArrayLike) -> Any: ...
sindg: _One
def softplus(x: _ArrayLike, *, out: Array | None = None) -> Any: ...
tandg: _One
