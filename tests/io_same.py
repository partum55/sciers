"""Compares what ``sciers.io`` reads with what ``scipy.io`` reads."""

import math

import numpy as np
import sciers.sparse
import scipy.io
import scipy.sparse
from sciers.io._objects import ObjectArray, Record


def same(ours, theirs, where=""):
    """The same shapes, types and values, at any depth."""
    if isinstance(theirs, scipy.sparse.sparray | scipy.sparse.spmatrix):
        assert sciers.sparse.issparse(ours), where
        return same(ours.toarray(), theirs.toarray(), where)
    if isinstance(theirs, scipy.io.matlab.mat_struct):
        assert ours._fieldnames == theirs._fieldnames, where
        return [same(getattr(ours, n), getattr(theirs, n), f"{where}.{n}") for n in theirs._fieldnames]
    if isinstance(theirs, dict):
        assert list(ours) == list(theirs), where
        return [same(ours[k], theirs[k], f"{where}.{k}") for k in theirs]
    if isinstance(theirs, list | tuple | np.void):
        assert isinstance(ours, Record if isinstance(theirs, np.void) else type(theirs)), where
        return [same(a, b, where) for a, b in zip(ours, theirs, strict=True)]
    if not isinstance(theirs, np.ndarray):
        assert ours == theirs or (math.isnan(ours) and math.isnan(theirs)), (where, ours, theirs)
        assert getattr(ours, "dtype", None) == getattr(theirs, "dtype", None), where
        return None
    assert ours.shape == theirs.shape, (where, ours.shape, theirs.shape)
    if type(theirs).__name__.startswith("Matlab"):
        assert type(ours).__name__ == type(theirs).__name__, where
        assert getattr(ours, "classname", None) == getattr(theirs, "classname", None), where
    if theirs.dtype.names is not None:
        assert ours.dtype.names == theirs.dtype.names, where
        return [same(ours[n], theirs[n], f"{where}.{n}") for n in theirs.dtype.names]
    if theirs.dtype == object:
        assert isinstance(ours, ObjectArray), (where, type(ours))
        assert ours.dtype == object
        return [same(a, b, where) for a, b in zip(ours.ravel(), theirs.ravel(), strict=True)]
    assert ours.dtype.str == theirs.dtype.str, (where, ours.dtype, theirs.dtype)
    return np.testing.assert_array_equal(np.asarray(ours), theirs, err_msg=where)
