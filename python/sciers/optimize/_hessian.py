"""Quasi-Newton approximations of Hessians, for ``hess=`` of ``minimize``."""

import warnings as _warnings

import numers as _nm

from .._sciers import _optimize

__all__ = ["BFGS", "SR1", "HessianUpdateStrategy"]


class HessianUpdateStrategy:
    """An approximation of a Hessian, or of its inverse, that learns from the steps of a minimization.

    A class of your own has ``initialize(n, approx_type)`` with ``approx_type`` ``'hess'`` or ``'inv_hess'``,
    ``update(delta_x, delta_grad)``, ``dot(p)`` and ``get_matrix()``.
    """

    def initialize(self, n, approx_type):
        raise NotImplementedError("The method ``initialize(n, approx_type)`` is not implemented.")

    def update(self, delta_x, delta_grad):
        raise NotImplementedError("The method ``update(delta_x, delta_grad)`` is not implemented.")

    def dot(self, p):
        raise NotImplementedError("The method ``dot(p)`` is not implemented.")

    def get_matrix(self):
        raise NotImplementedError("The method ``get_matrix(p)`` is not implemented.")

    def __matmul__(self, p):
        return self.dot(p)


class _Full(HessianUpdateStrategy):
    """A dense approximation, which the core keeps."""

    def __init__(self, init_scale):
        self.init_scale = init_scale
        self.approx_type = self._core = None

    def initialize(self, n, approx_type):
        if approx_type not in ("hess", "inv_hess"):
            raise ValueError("`approx_type` must be 'hess' or 'inv_hess'.")
        self.n, self.approx_type, self._scaled = n, approx_type, False
        self._start(None, None)

    def _start(self, number, matrix):
        self._core = _optimize.FullHessian(self._rule(), number, matrix, self.approx_type == "inv_hess")
        self._core.initialize(self.n)

    def _scale(self):
        """``init_scale`` for the core, which is looked at when the first step comes, as in SciPy."""
        scale = self.init_scale
        if isinstance(scale, str) and scale == "auto":
            return None, None
        if _nm.size(scale) == 1:
            return float(_nm.asarray(scale).item()), None
        if _nm.asarray(scale).dtype.kind == "c":
            raise TypeError("init_scale contains complex elements, must be real.")
        matrix, shape = _nm.asarray(scale, dtype=float), (self.n, self.n)
        if matrix.shape != shape:
            raise ValueError("If init_scale is an array, it must have the dimensions of the hess/inv_hess: "
                             f"{shape}. Got {matrix.shape}.")
        if not _nm.array_equal(matrix, matrix.T):
            raise ValueError("If init_scale is an array, it must be symmetric (passing scipy.linalg.issymmetric) to "
                             "be an approximation of a hess/inv_hess.")
        return None, matrix

    def update(self, delta_x, delta_grad):
        delta_x, delta_grad = _nm.asarray(delta_x, dtype=float), _nm.asarray(delta_grad, dtype=float)
        if (delta_x != 0).any() and not (delta_grad != 0).any():
            _warnings.warn("delta_grad == 0.0. Check if the approximated function is linear. If the function is linear "
                           "better results can be obtained by defining the Hessian as zero instead of using "
                           "quasi-Newton approximations.", UserWarning, stacklevel=2)
        if not self._scaled and (delta_x != 0).any() and (delta_grad != 0).any():
            self._start(*self._scale())
            self._scaled = True
        self._core.update(delta_x, delta_grad)

    def dot(self, p):
        return self._core.dot(_nm.asarray(p, dtype=float))

    def get_matrix(self):
        return self._core.matrix()


class BFGS(_Full):
    """The update of Broyden, Fletcher, Goldfarb and Shanno.

    A step along which the curvature is too small, below ``min_curvature`` times that of the matrix, is left out
    (``exception_strategy='skip_update'``, then ``1e-8``) or damped (``'damp_update'``, then ``0.2``). ``init_scale``
    is what the identity is multiplied by before the first step: a number, a symmetric matrix that replaces it, or
    ``'auto'``.
    """

    def __init__(self, exception_strategy="skip_update", min_curvature=None, init_scale="auto"):
        least = {"skip_update": 1e-8, "damp_update": 0.2}
        if exception_strategy not in least:
            raise ValueError("`exception_strategy` must be 'skip_update' or 'damp_update'.")
        super().__init__(init_scale)
        self.exception_strategy = exception_strategy
        self.min_curvature = least[exception_strategy] if min_curvature is None else min_curvature

    def _rule(self):
        return True, self.exception_strategy == "damp_update", self.min_curvature


class SR1(_Full):
    """The symmetric update of rank 1, which is left out where its denominator is relatively below
    ``min_denominator``. ``init_scale`` is as for ``BFGS``.
    """

    def __init__(self, min_denominator=1e-8, init_scale="auto"):
        super().__init__(init_scale)
        self.min_denominator = min_denominator

    def _rule(self):
        return False, False, self.min_denominator
