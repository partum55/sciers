from typing import Any

from numers import Array

from ..spatial import Delaunay, KDTree

type _ArrayLike = Any

__all__ = ["CloughTocher2DInterpolator", "LinearNDInterpolator", "NearestNDInterpolator", "griddata"]

class GradientEstimationWarning(Warning): ...

class _Scattered:
    points: Array
    values: Array | None
    scale: Array | None
    offset: Array
    tri: Delaunay | None
    fill_value: complex
    is_complex: bool

class LinearNDInterpolator(_Scattered):
    def __init__(self, points: _ArrayLike | Delaunay, values: _ArrayLike, fill_value: complex = ..., rescale: bool = False) -> None: ...
    def __call__(self, *args: _ArrayLike, simplex_tolerance: float = 1.0) -> Array: ...

class CloughTocher2DInterpolator(_Scattered):
    grad: Array
    def __init__(self, points: _ArrayLike | Delaunay, values: _ArrayLike | None, fill_value: complex = ..., tol: float = 1e-6,
                 maxiter: int = 400, rescale: bool = False) -> None: ...
    def __call__(self, *args: _ArrayLike, simplex_tolerance: float = 1.0) -> Array: ...

class NearestNDInterpolator(_Scattered):
    tree: KDTree
    def __init__(self, x: _ArrayLike, y: _ArrayLike, rescale: bool = False, tree_options: dict[str, Any] | None = None) -> None: ...
    def __call__(self, *args: _ArrayLike, **query_options: Any) -> Array: ...

def estimate_gradients_2d_global(tri: Delaunay, y: _ArrayLike, maxiter: int = 400, tol: float = 1e-6) -> Array: ...
def griddata(points: _ArrayLike, values: _ArrayLike, xi: _ArrayLike, method: str = "linear", fill_value: complex = ...,
             rescale: bool = False, simplex_tolerance: float = 1.0) -> Array: ...
