from collections.abc import Callable
from typing import Any, Self

from numers import Array

__all__ = ["ODEintWarning", "complex_ode", "ode", "odeint"]

type _ArrayLike = Any
type _Function = Callable[..., Any]

class ODEintWarning(Warning): ...

def odeint(func: _Function, y0: _ArrayLike, t: _ArrayLike, args: tuple[Any, ...] = (), Dfun: _Function | None = None,
           col_deriv: bool | int = 0, full_output: bool | int = 0, ml: int | None = None, mu: int | None = None,
           rtol: _ArrayLike | None = None, atol: _ArrayLike | None = None, tcrit: _ArrayLike | None = None,
           h0: float = 0.0, hmax: float = 0.0, hmin: float = 0.0, ixpr: bool | int = 0, mxstep: int = 0,
           mxhnil: int = 0, mxordn: int = 12, mxords: int = 5, printmessg: bool | int = 0,
           tfirst: bool = False) -> Any: ...

class ode:
    f: _Function
    jac: _Function | None
    f_params: tuple[Any, ...]
    jac_params: tuple[Any, ...]
    t: float
    def __init__(self, f: _Function, jac: _Function | None = None) -> None: ...
    @property
    def y(self) -> Array: ...
    def set_initial_value(self, y: _ArrayLike, t: float = 0.0) -> Self: ...
    def set_integrator(self, name: str, **integrator_params: Any) -> Self: ...
    def integrate(self, t: float, step: bool = False, relax: bool = False) -> Array: ...
    def successful(self) -> bool: ...
    def get_return_code(self) -> int | None: ...
    def set_f_params(self, *args: Any) -> Self: ...
    def set_jac_params(self, *args: Any) -> Self: ...
    def set_solout(self, solout: Callable[[float, Array], Any]) -> None: ...

class complex_ode(ode):
    cf: _Function
    cjac: _Function | None
