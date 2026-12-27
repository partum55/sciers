from collections.abc import Callable
from typing import Any, Literal

from numers import Array

from ..interpolate import PPoly
from ..optimize import OptimizeResult

__all__ = ["solve_bvp"]

type _ArrayLike = Any
type _Function = Callable[..., Any]

class BVPResult(OptimizeResult):
    sol: PPoly
    p: Array | None
    x: Array
    y: Array
    yp: Array
    rms_residuals: Array
    niter: int
    status: int
    message: str
    success: bool

def solve_bvp(fun: _Function, bc: _Function, x: _ArrayLike, y: _ArrayLike, p: _ArrayLike | None = None,
              S: _ArrayLike | None = None, fun_jac: _Function | None = None, bc_jac: _Function | None = None,
              tol: float = 1e-3, max_nodes: int = 1000, verbose: Literal[0, 1, 2] = 0,
              bc_tol: float | None = None) -> BVPResult: ...
