from collections.abc import Sequence
from typing import Any, Self

from numers import Array

type _ArrayLike = Any
type _Box = Sequence[float | None]
type _Poles[T] = T | tuple[T, T]

__all__ = ["BivariateSpline", "LSQBivariateSpline", "LSQSphereBivariateSpline", "RectBivariateSpline",
           "RectSphereBivariateSpline", "SmoothBivariateSpline", "SmoothSphereBivariateSpline", "bisplev", "bisplrep"]

class _Bivariate:
    fp: float
    tck: tuple[Array, Array, Array]
    degrees: tuple[int, int]
    @classmethod
    def _from_tck(cls, tck: Sequence[Any]) -> Self: ...
    def get_residual(self) -> float: ...
    def get_knots(self) -> tuple[Array, Array]: ...
    def get_coeffs(self) -> Array: ...
    def __call__(self, x: _ArrayLike, y: _ArrayLike, dx: int = 0, dy: int = 0, grid: bool = True) -> Array: ...
    def partial_derivative(self, dx: int, dy: int) -> _Bivariate: ...

class BivariateSpline(_Bivariate):
    def ev(self, xi: _ArrayLike, yi: _ArrayLike, dx: int = 0, dy: int = 0) -> Array: ...
    def integral(self, xa: float, xb: float, ya: float, yb: float) -> float: ...

class SmoothBivariateSpline(BivariateSpline):
    def __init__(self, x: _ArrayLike, y: _ArrayLike, z: _ArrayLike, w: _ArrayLike | None = None, bbox: _Box = ..., kx: int = 3,
                 ky: int = 3, s: float | None = None, eps: float = 1e-16) -> None: ...

class LSQBivariateSpline(BivariateSpline):
    def __init__(self, x: _ArrayLike, y: _ArrayLike, z: _ArrayLike, tx: _ArrayLike, ty: _ArrayLike, w: _ArrayLike | None = None,
                 bbox: _Box = ..., kx: int = 3, ky: int = 3, eps: float | None = None) -> None: ...

class RectBivariateSpline(BivariateSpline):
    def __init__(self, x: _ArrayLike, y: _ArrayLike, z: _ArrayLike, bbox: _Box = ..., kx: int = 3, ky: int = 3, s: float = 0,
                 maxit: int = 20) -> None: ...

class SphereBivariateSpline(_Bivariate):
    def __call__(self, theta: _ArrayLike, phi: _ArrayLike, dtheta: int = 0, dphi: int = 0, grid: bool = True) -> Array: ...  # type: ignore[override]
    def ev(self, theta: _ArrayLike, phi: _ArrayLike, dtheta: int = 0, dphi: int = 0) -> Array: ...

class SmoothSphereBivariateSpline(SphereBivariateSpline):
    def __init__(self, theta: _ArrayLike, phi: _ArrayLike, r: _ArrayLike, w: _ArrayLike | None = None, s: float = 0.0,
                 eps: float = 1e-16) -> None: ...

class LSQSphereBivariateSpline(SphereBivariateSpline):
    def __init__(self, theta: _ArrayLike, phi: _ArrayLike, r: _ArrayLike, tt: _ArrayLike, tp: _ArrayLike, w: _ArrayLike | None = None,
                 eps: float = 1e-16) -> None: ...

class RectSphereBivariateSpline(SphereBivariateSpline):
    v0: float
    def __init__(self, u: _ArrayLike, v: _ArrayLike, r: _ArrayLike, s: float = 0.0, pole_continuity: _Poles[bool] = False,
                 pole_values: _Poles[float | None] = None, pole_exact: _Poles[bool] = False, pole_flat: _Poles[bool] = False) -> None: ...

def bisplrep(x: _ArrayLike, y: _ArrayLike, z: _ArrayLike, w: _ArrayLike | None = None, xb: float | None = None, xe: float | None = None,
             yb: float | None = None, ye: float | None = None, kx: int = 3, ky: int = 3, task: int = 0, s: float | None = None,
             eps: float = 1e-16, tx: _ArrayLike | None = None, ty: _ArrayLike | None = None, full_output: int = 0, nxest: int | None = None,
             nyest: int | None = None, quiet: int = 1) -> Any: ...
def bisplev(x: _ArrayLike, y: _ArrayLike, tck: Sequence[Any], dx: int = 0, dy: int = 0) -> Any: ...
