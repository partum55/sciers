"""Older names that SciPy keeps: ``Rbf``, and ``interp2d`` that only tells what to use instead."""


import numers as _nm

from .._signature import signature as _signature
from ..linalg import lu_factor as _lu_factor
from ..linalg import lu_solve as _lu_solve
from ..linalg import solve as _solve
from ..spatial.distance import cdist as _cdist
from ..special import xlogy as _xlogy

__all__ = ["Rbf", "interp2d"]

_FUNCTIONS = {
    "cubic": lambda self, r: r**3,
    "gaussian": lambda self, r: _nm.exp(-(r / self.epsilon) ** 2),
    "inverse_multiquadric": lambda self, r: 1 / _nm.sqrt((r / self.epsilon) ** 2 + 1),
    "linear": lambda self, r: r,
    "multiquadric": lambda self, r: _nm.sqrt((r / self.epsilon) ** 2 + 1),
    "quintic": lambda self, r: r**5,
    "thin_plate": lambda self, r: _xlogy(r**2, r),
}
_NAMES = {"inverse": "inverse_multiquadric", "inverse multiquadric": "inverse_multiquadric", "thin-plate": "thin_plate"}


class Rbf:
    """A sum of functions of the distance to scattered points, given as an array for each coordinate and the values.

    ``function`` is a name or a callable that takes the distances, or this object and the distances. ``epsilon`` scales
    them, by default to about the distance between points. ``smooth`` lets the function miss the values. ``norm`` is a
    metric of ``cdist`` or a function of two points, and with ``mode="N-D"`` the values have a second axis. Other keywords
    become attributes. ``RBFInterpolator`` is the newer one.
    """

    def __init__(self, *args, **kwargs):
        if len(args) < 2:
            raise ValueError("Rbf needs coordinates and values.")
        points = [_nm.asarray(a, dtype=float).ravel() for a in args[:-1]]
        self.mode = kwargs.pop("mode", "1-D")
        if self.mode not in ("1-D", "N-D"):
            raise ValueError("Mode has to be 1-D or N-D.")
        self.di = _nm.asarray(args[-1])
        if self.mode == "1-D":
            self.di = self.di.ravel()
        if any(x.size != self.di.shape[0] for x in points):
            raise ValueError("All arrays must be equal length.")
        self.xi = _nm.stack(points)
        self.N = self.xi.shape[-1]
        self.norm = kwargs.pop("norm", "euclidean")
        self.epsilon = kwargs.pop("epsilon", None)
        if self.epsilon is None:
            edges = _nm.ptp(self.xi, axis=1)
            edges = edges[edges != 0]
            self.epsilon = float((edges.prod() / self.N) ** (1 / edges.size)) if edges.size else _nm.nan
        self.smooth = kwargs.pop("smooth", 0.0)
        self.function = kwargs.pop("function", "multiquadric")
        for name, value in kwargs.items():
            setattr(self, name, value)
        self._function = self._chosen()
        self.nodes = _lu_solve(_lu_factor(self.A), self.di) if self.di.ndim > 1 else _solve(self.A, self.di)

    def _chosen(self):
        f = self.function
        if isinstance(f, str):
            self.function = f = _NAMES.get(f.lower(), f.lower())
            if f not in _FUNCTIONS:
                raise ValueError("function must be a callable or one of " + ", ".join(sorted(_FUNCTIONS)))
            return lambda r: _FUNCTIONS[f](self, r)
        if not callable(f):
            raise ValueError("function must be a callable or a name")  # noqa: TRY004
        try:
            count = len(_signature(f).parameters)
        except (TypeError, ValueError) as e:
            raise ValueError("Cannot determine number of arguments to function") from e
        if count not in (1, 2):
            raise ValueError("Function argument must take 1 or 2 arguments.")
        return f if count == 1 else lambda r: f(self, r)

    def _of(self, r):
        out = _nm.asarray(self._function(r))
        if out.shape != r.shape:
            raise ValueError("Callable must take array and return array of the same shape")
        return out

    @property
    def A(self):
        """The matrix of the equations for the factors ``nodes``."""
        r = self._call_norm(self.xi, self.xi)
        return self._of(r) - _nm.eye(self.N) * self.smooth

    def _call_norm(self, x1, x2):
        return _cdist(x1.T, x2.T, self.norm)

    def __call__(self, *args):
        """The values at points, an array for each coordinate."""
        args = [_nm.asarray(x, dtype=float) for x in args]
        if any(x.shape != args[0].shape for x in args):
            raise ValueError("Array lengths must be equal")
        r = self._call_norm(_nm.stack([x.ravel() for x in args]), self.xi)
        return (self._of(r) @ self.nodes).reshape(args[0].shape + self.di.shape[1:])


class interp2d:
    """Raises ``NotImplementedError``: SciPy has removed what this was."""

    def __init__(self, x, y, z, kind="linear", copy=True, bounds_error=False, fill_value=None):
        raise NotImplementedError(
            "`interp2d` has been removed in SciPy 1.14.0.\n\nFor data on a grid, use `RectBivariateSpline`, which takes "
            "the transposed values, or `RegularGridInterpolator`. For scattered points use `bisplrep` and `bisplev`, or "
            "`griddata`, `LinearNDInterpolator` and `CloughTocher2DInterpolator`.")
