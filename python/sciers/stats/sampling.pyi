from typing import Any, NamedTuple

from ._distributions._sampling import FastGeneratorInversion as FastGeneratorInversion
from ._distributions._sampling import RatioUniforms as RatioUniforms

__all__ = [
    "DiscreteAliasUrn",
    "DiscreteGuideTable",
    "FastGeneratorInversion",
    "NumericalInverseHermite",
    "NumericalInversePolynomial",
    "RatioUniforms",
    "SimpleRatioUniforms",
    "TransformedDensityRejection",
    "UNURANError",
]

class UError(NamedTuple):
    max_error: float
    mean_absolute_error: float

class UNURANError(RuntimeError): ...

class _Method:
    def rvs(self, size: Any = ..., random_state: Any = ...) -> Any: ...
    def set_random_state(self, random_state: Any = ...) -> None: ...

class TransformedDensityRejection(_Method):
    def __init__(self, dist: Any, *, mode: float | None = ..., center: float | None = ...,
                 domain: tuple[float, float] | None = ..., c: float = ..., construction_points: Any = ...,
                 use_dars: bool = ..., max_squeeze_hat_ratio: float = ..., random_state: Any = ...) -> None: ...
    @property
    def hat_area(self) -> float: ...
    @property
    def squeeze_area(self) -> float: ...
    @property
    def squeeze_hat_ratio(self) -> float: ...
    def ppf_hat(self, u: Any) -> Any: ...

class SimpleRatioUniforms(_Method):
    def __init__(self, dist: Any, *, mode: float | None = ..., pdf_area: float = ...,
                 domain: tuple[float, float] | None = ..., cdf_at_mode: float | None = ...,
                 random_state: Any = ...) -> None: ...

class _Inversion(_Method):
    def ppf(self, u: Any) -> Any: ...
    @property
    def intervals(self) -> int: ...
    def u_error(self, sample_size: int = ...) -> UError: ...
    def qrvs(self, size: Any = ..., d: int | None = ..., qmc_engine: Any = ...) -> Any: ...

class NumericalInversePolynomial(_Inversion):
    def __init__(self, dist: Any, *, mode: float | None = ..., center: float | None = ...,
                 domain: tuple[float, float] | None = ..., order: int = ..., u_resolution: float = ...,
                 random_state: Any = ...) -> None: ...
    def cdf(self, x: Any) -> Any: ...

class NumericalInverseHermite(_Inversion):
    def __init__(self, dist: Any, *, domain: tuple[float, float] | None = ..., order: int = ...,
                 u_resolution: float = ..., construction_points: Any = ..., random_state: Any = ...) -> None: ...
    @property
    def midpoint_error(self) -> float: ...

class DiscreteAliasUrn(_Method):
    def __init__(self, dist: Any, *, domain: tuple[float, float] | None = ..., urn_factor: float = ...,
                 random_state: Any = ...) -> None: ...

class DiscreteGuideTable(_Method):
    def __init__(self, dist: Any, *, domain: tuple[float, float] | None = ..., guide_factor: float = ...,
                 random_state: Any = ...) -> None: ...
    def ppf(self, u: Any) -> Any: ...
