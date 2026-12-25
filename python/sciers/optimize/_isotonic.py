"""Isotonic regression of ``scipy.optimize``."""

import numers as _nm

from .._sciers import _optimize
from ._base import OptimizeResult

__all__ = ["isotonic_regression"]


def isotonic_regression(y, *, weights=None, increasing=True):
    """The increasing (decreasing without ``increasing``) sequence closest to ``y`` in the weighted sum of squares.

    The result has ``x``, the ``weights`` of the blocks of equal values, and ``blocks``, where each starts.
    """
    y = _nm.atleast_1d(_nm.asarray(y))
    if weights is not None:
        weights = _nm.atleast_1d(_nm.asarray(weights))
    x, weights, blocks = _optimize.isotonic_regression(y, weights, bool(increasing))
    return OptimizeResult(x=x, weights=weights, blocks=blocks)
