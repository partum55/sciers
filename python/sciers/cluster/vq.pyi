from typing import Any

from numers import Array

type _ArrayLike = Any

__all__ = ["ClusterError", "kmeans", "kmeans2", "vq", "whiten"]

class ClusterError(Exception): ...

def whiten(obs: _ArrayLike, check_finite: bool = True) -> Array: ...
def vq(obs: _ArrayLike, code_book: _ArrayLike, check_finite: bool = True) -> tuple[Array, Array]: ...
def kmeans(obs: _ArrayLike, k_or_guess: _ArrayLike, iter: int = 20, thresh: float = 1e-5, check_finite: bool = True,
           *, rng: Any = None, seed: Any = None) -> tuple[Array, Any]: ...
def kmeans2(data: _ArrayLike, k: _ArrayLike, iter: int = 10, thresh: float = 1e-5, minit: str = "random",
            missing: str = "warn", check_finite: bool = True, *, rng: Any = None,
            seed: Any = None) -> tuple[Array, Array]: ...
