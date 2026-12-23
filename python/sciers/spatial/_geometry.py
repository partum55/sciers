"""``procrustes`` and ``geometric_slerp`` of ``scipy.spatial``."""

import warnings as _warnings

import numers as _nm

from .._sciers import _spatial


def procrustes(data1, data2):
    """``(mtx1, mtx2, disparity)``: ``data1`` centered and scaled to unit norm, ``data2`` likewise and then rotated,
    reflected and scaled to fit it as closely as possible, and the sum of the squares of their differences.
    """
    data1 = _nm.asarray(data1, dtype=_nm.float64, order="C")
    data2 = _nm.asarray(data2, dtype=_nm.float64, order="C")
    return _spatial.procrustes(data1, data2)


def geometric_slerp(start, end, t, tol=1e-7):
    """The points at the parameters ``t`` on the great circle from the unit vector ``start`` (0) to ``end`` (1). ``tol``
    is how near to antipodes the two must be for a warning.
    """
    start = _nm.asarray(start, dtype=_nm.float64, order="C")
    end = _nm.asarray(end, dtype=_nm.float64, order="C")
    t = _nm.asarray(t)
    if t.ndim > 1:
        raise ValueError("The interpolation parameter value must be one dimensional.")
    if start.ndim != 1 or end.ndim != 1:
        raise ValueError("Start and end coordinates must be one-dimensional")
    if start.size != end.size:
        raise ValueError("The dimensions of start and end must match (have same size)")
    if start.size < 2:
        raise ValueError("The start and end coordinates must both be in at least two-dimensional space")
    if _nm.array_equal(start, end):
        return _nm.linspace(start, start, t.size)
    if not _nm.allclose([_nm.linalg.norm(start), _nm.linalg.norm(end)], 1.0, rtol=1e-9, atol=0):
        raise ValueError("start and end are not on a unit n-sphere")
    if not isinstance(tol, float):
        raise ValueError("tol must be a float")  # noqa: TRY004, as SciPy
    if _nm.allclose(_nm.linalg.norm(start - end), 2.0, rtol=0, atol=abs(tol)):
        _warnings.warn("start and end are antipodes using the specified tolerance; this may cause ambiguous slerp "
                       "paths", stacklevel=2)
    t = t.astype(_nm.float64)
    if t.size == 0:
        return _nm.empty((0, start.size))
    result = _spatial.geometric_slerp(start, end, t.reshape(-1).tolist())
    return result.ravel() if t.ndim == 0 else result
