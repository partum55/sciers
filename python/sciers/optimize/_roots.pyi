from typing import Any

__all__ = ["fixed_point", "toms748"]


def toms748(f: Any, a: float, b: float, args: Any = ..., k: int = ..., xtol: float = ..., rtol: float = ...,
            maxiter: int = ..., full_output: bool = ..., disp: bool = ...) -> Any: ...
def fixed_point(func: Any, x0: Any, args: Any = ..., xtol: float = ..., maxiter: int = ...,
                method: str = ...) -> Any: ...
