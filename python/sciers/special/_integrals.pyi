from typing import Any, Protocol

type _ArrayLike = Any

__all__ = ["erf_zeros", "fresnel", "fresnel_zeros", "fresnelc_zeros", "fresnels_zeros", "modfresnelm",
            "modfresnelp", "shichi", "spence", "voigt_profile", "wofz"]

class _One(Protocol):
    def __call__(self, x: _ArrayLike, /, *, out: Any = None) -> Any: ...

class _Three(Protocol):
    def __call__(self, a: _ArrayLike, b: _ArrayLike, c: _ArrayLike, /, *, out: Any = None) -> Any: ...

class _One2(Protocol):
    def __call__(self, x: _ArrayLike, /, *, out: Any = None) -> Any: ...

wofz: _One
spence: _One
voigt_profile: _Three
shichi: _One2
fresnel: _One2
modfresnelp: _One2
modfresnelm: _One2

def erf_zeros(nt: int) -> Any: ...
def fresnelc_zeros(nt: int) -> Any: ...
def fresnels_zeros(nt: int) -> Any: ...
def fresnel_zeros(nt: int) -> Any: ...
