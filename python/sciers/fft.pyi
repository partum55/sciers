from contextlib import AbstractContextManager
from typing import Any

from numers import Array
from numers.typing import ArrayLike

__all__ = ["dct", "dctn", "dst", "dstn", "fft", "fft2", "fftfreq", "fftn", "fftshift", "fht", "fhtoffset",
           "get_workers", "hfft", "hfft2", "hfftn", "idct", "idctn", "idst", "idstn", "ifft", "ifft2", "ifftn",
           "ifftshift", "ifht", "ihfft", "ihfft2", "ihfftn", "irfft", "irfft2", "irfftn", "next_fast_len",
           "prev_fast_len", "register_backend", "rfft", "rfft2", "rfftfreq", "rfftn", "set_backend",
           "set_global_backend", "set_workers", "skip_backend"]

def dct(
    x: ArrayLike,
    type: int = ...,
    n: int | None = ...,
    axis: int = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    orthogonalize: bool | None = ...,
) -> Array: ...
def dctn(
    x: ArrayLike,
    type: int = ...,
    s: int | tuple[int, ...] | list[int] | None = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    orthogonalize: bool | None = ...,
) -> Array: ...
def dst(
    x: ArrayLike,
    type: int = ...,
    n: int | None = ...,
    axis: int = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    orthogonalize: bool | None = ...,
) -> Array: ...
def dstn(
    x: ArrayLike,
    type: int = ...,
    s: int | tuple[int, ...] | list[int] | None = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    orthogonalize: bool | None = ...,
) -> Array: ...
def fft(
    x: ArrayLike,
    n: int | None = ...,
    axis: int = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def fft2(
    x: ArrayLike,
    s: int | tuple[int, ...] | list[int] | None = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def fftfreq(n: int, d: float = ..., *, xp: Any = ..., device: Any = ...) -> Array: ...
def fftn(
    x: ArrayLike,
    s: int | tuple[int, ...] | list[int] | None = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def fftshift(x: ArrayLike, axes: int | tuple[int, ...] | list[int] | None = ...) -> Array: ...
def fht(a: ArrayLike, dln: float, mu: float, offset: float = ..., bias: float = ...) -> Array: ...
def fhtoffset(dln: float, mu: float, initial: float = ..., bias: float = ...) -> float: ...
def get_workers() -> int: ...
def hfft(
    x: ArrayLike,
    n: int | None = ...,
    axis: int = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def hfft2(
    x: ArrayLike,
    s: int | tuple[int, ...] | list[int] | None = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def hfftn(
    x: ArrayLike,
    s: int | tuple[int, ...] | list[int] | None = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def idct(
    x: ArrayLike,
    type: int = ...,
    n: int | None = ...,
    axis: int = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    orthogonalize: bool | None = ...,
) -> Array: ...
def idctn(
    x: ArrayLike,
    type: int = ...,
    s: int | tuple[int, ...] | list[int] | None = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    orthogonalize: bool | None = ...,
) -> Array: ...
def idst(
    x: ArrayLike,
    type: int = ...,
    n: int | None = ...,
    axis: int = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    orthogonalize: bool | None = ...,
) -> Array: ...
def idstn(
    x: ArrayLike,
    type: int = ...,
    s: int | tuple[int, ...] | list[int] | None = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    orthogonalize: bool | None = ...,
) -> Array: ...
def ifft(
    x: ArrayLike,
    n: int | None = ...,
    axis: int = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def ifft2(
    x: ArrayLike,
    s: int | tuple[int, ...] | list[int] | None = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def ifftn(
    x: ArrayLike,
    s: int | tuple[int, ...] | list[int] | None = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def ifftshift(x: ArrayLike, axes: int | tuple[int, ...] | list[int] | None = ...) -> Array: ...
def ifht(A: ArrayLike, dln: float, mu: float, offset: float = ..., bias: float = ...) -> Array: ...
def ihfft(
    x: ArrayLike,
    n: int | None = ...,
    axis: int = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def ihfft2(
    x: ArrayLike,
    s: int | tuple[int, ...] | list[int] | None = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def ihfftn(
    x: ArrayLike,
    s: int | tuple[int, ...] | list[int] | None = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def irfft(
    x: ArrayLike,
    n: int | None = ...,
    axis: int = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def irfft2(
    x: ArrayLike,
    s: int | tuple[int, ...] | list[int] | None = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def irfftn(
    x: ArrayLike,
    s: int | tuple[int, ...] | list[int] | None = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def next_fast_len(target: int, real: bool = ...) -> int: ...
def prev_fast_len(target: int, real: bool = ...) -> int: ...
def register_backend(backend: Any) -> None: ...
def rfft(
    x: ArrayLike,
    n: int | None = ...,
    axis: int = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def rfft2(
    x: ArrayLike,
    s: int | tuple[int, ...] | list[int] | None = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def rfftfreq(n: int, d: float = ..., *, xp: Any = ..., device: Any = ...) -> Array: ...
def rfftn(
    x: ArrayLike,
    s: int | tuple[int, ...] | list[int] | None = ...,
    axes: int | tuple[int, ...] | list[int] | None = ...,
    norm: str | None = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: Any = ...,
) -> Array: ...
def set_backend(backend: Any, coerce: bool = ..., only: bool = ...) -> AbstractContextManager[None]: ...
def set_global_backend(backend: Any, coerce: bool = ..., only: bool = ..., try_last: bool = ...) -> None: ...
def set_workers(workers: int) -> AbstractContextManager[None]: ...
def skip_backend(backend: Any) -> AbstractContextManager[None]: ...
