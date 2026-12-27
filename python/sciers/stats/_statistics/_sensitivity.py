"""Sobol' indices of a function of independent random variables."""

from dataclasses import dataclass
from typing import Any

import numers as _nm

from ..._rng import default_rng
from ..._signature import signature as _signature
from ._qmc import Sobol, check_random_state
from ._resampling import BootstrapResult, bootstrap
from ._result import ConfidenceInterval

__all__ = ["sobol_indices"]

_UNSET = object()


def saltelli_2010(f_A, f_B, f_AB):
    """The first order and total indices by the estimators of Saltelli et al. (2010), Table 2 (b) and (f)."""
    var = _nm.var(_nm.stack([f_A, f_B]), axis=(0, -1))
    first = _nm.mean(f_B * (f_AB - f_A), axis=-1) / var
    total = 0.5 * _nm.mean((f_A - f_AB) ** 2, axis=-1) / var
    return first.T, total.T


@dataclass
class BootstrapSobolResult:
    """What :meth:`SobolResult.bootstrap` returns."""

    first_order: Any
    total_order: Any


@dataclass
class SobolResult:
    """What :func:`sobol_indices` returns."""

    first_order: Any
    total_order: Any
    _indices_method: Any
    _f_A: Any
    _f_B: Any
    _f_AB: Any
    _A: Any = None
    _B: Any = None
    _AB: Any = None
    _bootstrap_result: Any = None

    def bootstrap(self, confidence_level=0.95, n_resamples=999):
        """Confidence intervals of the indices from resamples of the function's values, with BCa."""

        def statistic(places):
            return _nm.stack(self._indices_method(self._f_A[:, places], self._f_B[:, places], self._f_AB[..., places]))

        result = bootstrap([_nm.arange(self._f_A.shape[1])], statistic=statistic, method="BCa",
                           n_resamples=n_resamples, confidence_level=confidence_level,
                           bootstrap_result=self._bootstrap_result)
        self._bootstrap_result = result
        low, high = result.confidence_interval
        return BootstrapSobolResult(*(
            BootstrapResult(ConfidenceInterval(low[i], high[i]), result.bootstrap_distribution[i],
                            result.standard_error[i])
            for i in (0, 1)))


def sobol_indices(*, func, n, dists=None, method="saltelli_2010", rng=_UNSET, random_state=_UNSET):
    """Sobol's indices of the outputs of ``func``: the share of their variance due to each input alone
    (``first_order``) and with its interactions (``total_order``).

    ``func`` takes an array of shape ``(d, n)``, the inputs being independent with the distributions ``dists``, or is
    the dictionary of its values ``f_A``, ``f_B`` and ``f_AB``. ``n`` is a power of 2.
    """
    if random_state is not _UNSET:
        if rng is not _UNSET:
            raise TypeError("sobol_indices() got multiple values for argument now known as `rng`. Specify one of "
                            "`rng` or `random_state`.")
        rng = random_state
    else:
        rng = default_rng(None if rng is _UNSET else rng)
    rng = check_random_state(rng)
    if n != int(n) or int(n) & (int(n) - 1):
        raise ValueError("The balance properties of Sobol' points require 'n' to be a power of 2.")
    n = int(n)
    if not callable(method):
        if str(method).lower() != "saltelli_2010":
            raise ValueError(f"{method!r} is not a valid 'method'. It must be one of {{'saltelli_2010'}} or a "
                             "callable.")
        estimator = saltelli_2010
    else:
        if set(_signature(method).parameters) != {"f_A", "f_B", "f_AB"}:
            raise ValueError("If 'method' is a callable, it must have the following signature: "
                             f"{_signature(saltelli_2010)}")
        estimator = method

    def indices(f_A, f_B, f_AB):
        first, total = estimator(f_A=f_A, f_B=f_B, f_AB=f_AB)
        return _nm.squeeze(first), _nm.squeeze(total)

    points = {}
    if callable(func):
        if dists is None:
            raise ValueError("'dists' must be defined when 'func' is a callable.")
        d = len(dists)
        AB_ = _nm.ascontiguousarray(Sobol(d=2 * d, seed=rng, bits=64).random(n).T).reshape((2, d, -1))
        for i, dist in enumerate(dists):
            if not hasattr(dist, "ppf"):
                raise ValueError("Each distribution in `dists` must have method `ppf`.")
            AB_[:, i] = dist.ppf(AB_[:, i])
        A, B = AB_[0], AB_[1]
        # A with one row in turn taken from B.
        AB = _nm.tile(A, (d, 1, 1))
        AB[_nm.arange(d), _nm.arange(d)] = B[_nm.arange(d)]
        f_A = _nm.atleast_2d(func(A))
        if f_A.shape[1] != n:
            raise ValueError("'func' output should have a shape ``(s, -1)`` with ``s`` the number of output.")
        f_B = _nm.atleast_2d(func(B))
        mixed = _nm.atleast_2d(func(_nm.moveaxis(AB, 0, -1).reshape((d, n * d))))
        f_AB = _nm.moveaxis(mixed.reshape((-1, n, d)), -1, 0)
        points = {"_A": A, "_B": B, "_AB": AB}
    else:
        message = ("When 'func' is a dictionary, it must contain the following keys: 'f_A', 'f_B' and 'f_AB'."
                   "'f_A' and 'f_B' should have a shape ``(s, n)`` and 'f_AB' should have a shape ``(d, s, n)``.")
        try:
            values = [func[key] for key in ("f_A", "f_B", "f_AB")]
        except KeyError as e:
            raise ValueError(message) from e
        f_A, f_B, f_AB = (_nm.atleast_2d(v).copy() for v in values)
        if f_A.shape[1] != n or f_A.shape != f_B.shape or f_AB.shape == f_A.shape or f_AB.shape[-1] % n != 0:
            raise ValueError(message)

    mean = _nm.mean(_nm.stack([f_A, f_B]), axis=(0, -1)).reshape((-1, 1))
    f_A, f_B, f_AB = f_A - mean, f_B - mean, f_AB - mean
    with _nm.errstate(divide="ignore", invalid="ignore"):
        first, total = indices(f_A, f_B, f_AB)
    first, total = (_nm.where(_nm.isfinite(v), v, 0) for v in (first, total))
    return SobolResult(first, total, indices, f_A, f_B, f_AB, **points)
