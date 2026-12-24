"""Assignment problems of ``scipy.optimize``."""

import numers as _nm

from .._sciers import _optimize

__all__ = ["linear_sum_assignment"]


def linear_sum_assignment(cost_matrix, maximize=False):
    """The row and column indices of the assignment with the least total cost, or the greatest with ``maximize``.

    Each row gets a column of its own, or each column a row where there are fewer columns. The rows are in ascending
    order. An entry of ``inf`` (``-inf`` with ``maximize``) is a pair that is not allowed.
    """
    cost = _nm.asarray(cost_matrix)
    if cost.dtype.kind not in "biuf":
        raise TypeError(f"Cannot cast array data from dtype('{cost.dtype}') to dtype('float64') according to the "
                        "rule 'safe'")
    return _optimize.linear_sum_assignment(cost, bool(maximize))
