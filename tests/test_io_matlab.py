"""``sciers.io.matlab`` against ``scipy.io.matlab``."""

import io
import pathlib
import warnings

import numers as nm
import numpy as np
import pytest
import sciers.io as so
import sciers.sparse
import scipy.io as sp
import scipy.sparse
from io_same import same
from sciers.io._objects import ObjectArray, as_cells

FILES = sorted((pathlib.Path(sp.__file__).parent / "matlab/tests/data").glob("*.mat"))
OPTIONS = [{}, {"squeeze_me": True}, {"struct_as_record": False}, {"simplify_cells": True}, {"mat_dtype": True},
           {"chars_as_strings": False}, {"matlab_compatible": True}, {"struct_as_record": False, "squeeze_me": True}]


def result(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return f(*args, **kwargs), None
        except Exception as e:  # noqa: BLE001
            return None, e


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_files_of_scipy(path):
    for options in OPTIONS:
        ours, theirs = (result(m.loadmat, path, spmatrix=False, **options) for m in (so, sp))
        assert type(ours[1]).__name__ == type(theirs[1]).__name__, (options, ours[1], theirs[1])
        if theirs[1] is None:
            same(ours[0], theirs[0])
        ours, theirs = (result(m.whosmat, path, **options) for m in (so, sp))
        if isinstance(theirs[1], TypeError):  # SciPy cannot list the shape of an opaque object
            assert ("", ()) in [(name, shape) for name, shape, kind in ours[0]] or ours[0][0][2] == "opaque"
        else:
            assert ours[0] == theirs[0]


class Attributes:
    def __init__(self):
        self.x, self._hidden, self.y = 1, 2, "abc"


rng = np.random.default_rng(0)
DTYPES = ["i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8", "c8", "c16", "?", ">i4", ">f8", ">c16"]
CASES = {f"{dtype}{shape}": np.asarray(rng.integers(0, 50, shape)).astype(dtype)
         for dtype in DTYPES for shape in [(), (3,), (2, 3), (2, 3, 4), (0,), (0, 3)]}
CASES |= {
    "text": "hello", "wide": "h\xe9llo \u0416\u20ac", "emoji": "a\U0001f600", "empty": "", "integer": 5, "real": 1.5,
    "complex": 1 + 2j, "true": True, "strings": np.array(["a", "bcd", ""]), "bytes": np.array([b"ab", b"c"]),
    "table": np.array([["ab", "c"], ["d", "efg"]]), "characters": np.array([list("char"), list("abcd")]),
    "struct": {"a": 1, "b": "x", "c": {"d": [1, 2, 3]}}, "names": {"_a": 1, "1b": 2, "ok": 3}, "attributes": Attributes(),
    "no fields": {}, "list": [1, 2, 3], "ragged": [1, [2, 3], "abc"], "nested": [[1, 2], [3, 4]],
    "cells": [[1, "a"], [2, "b"]], "no cells": [], "structs": [{"a": 1}, {"a": 2}], "uneven": [[1, 2], [3]],
    "columns": np.asfortranarray(np.arange(6.0).reshape(2, 3)), "record": np.zeros((2, 2), [("a", "i4"), ("b", "f8")]),
    "arrays": [np.arange(3), np.arange(4)]}
CASES |= {f"sparse {dtype}": scipy.sparse.csc_array((np.array([1, 2, 3]).astype(dtype), ([0, 2, 1], [0, 1, 3])),
                                                    shape=(4, 5)) for dtype in ("f8", "f4", "i4", "i8", "?", "c16", "u1")}
CASES["sparse empty"] = scipy.sparse.csc_array((3, 4))


def converted(x):
    """The same with the classes of numers and sciers."""
    if scipy.sparse.issparse(x):
        return getattr(sciers.sparse, type(x).__name__)(nm.asarray(x.toarray()))
    if isinstance(x, np.ndarray):
        return nm.asarray(x)
    return [converted(v) for v in x] if isinstance(x, list) else x


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", CASES)
def test_same_bytes_as_scipy(name):
    for options in [{}, {"do_compression": True}, {"oned_as": "column"}, {"format": "4"}]:
        written = []
        for m, x in (so, converted(CASES[name])), (sp, CASES[name]):
            f = io.BytesIO()
            written.append((f, result(m.savemat, f, {"x": x}, **options)[1]))
        (ours, our_error), (theirs, their_error) = written
        if options.get("format") == "4" and name in ("empty", "bytes"):
            # SciPy cannot write the first, nor read what it writes for the second.
            assert sp.loadmat(ours)["x"].tolist() == ([" "] if name == "empty" else ["ab", "c "])
            continue
        assert type(our_error) is type(their_error)
        if our_error is None:
            start = 0 if "format" in options else 128  # after the text with the time
            assert ours.getvalue()[start:] == theirs.getvalue()[start:]
            same(so.loadmat(theirs, spmatrix=False), sp.loadmat(theirs, spmatrix=False))


def test_round_trip_of_what_is_read():
    for path in FILES:
        ours, error = result(so.loadmat, path, spmatrix=False)
        if error is None and not any(s in path.name for s in ("func", "parabola", "sqr", "empty_struct")):
            f = io.BytesIO()
            result(so.savemat, f, ours)
            names, again = ([n for n in x if not n.startswith("__")] for x in (ours, so.loadmat(f, spmatrix=False)))
            assert names == again
            for name, x in sp.loadmat(f, spmatrix=False).items():
                if not name.startswith("__"):
                    same(so.loadmat(f, spmatrix=False)[name], x)


def test_sparse_matrices_warn():
    f = io.BytesIO()
    so.savemat(f, {"x": sciers.sparse.eye_array(3), "y": 1})
    with pytest.warns(DeprecationWarning, match="The default value for `spmatrix`") as caught:
        assert type(so.loadmat(f)["x"]) is sciers.sparse.csc_matrix
    assert caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert type(so.loadmat(f, spmatrix=False)["x"]) is sciers.sparse.csc_array
        assert type(so.loadmat(f, spmatrix=True)["x"]) is sciers.sparse.csc_matrix
        so.loadmat(f, variable_names="y")


def test_files_and_names(tmp_path):
    so.savemat(tmp_path / "a", {"x": 1})
    so.savemat(str(tmp_path / "b.mat"), {"x": 2})
    assert so.loadmat(str(tmp_path / "b"))["x"] == 2
    with pytest.raises(OSError, match="No such file"):
        so.loadmat(str(tmp_path / "b"), appendmat=False)
    given = {"z": 1}
    assert so.loadmat(tmp_path / "a", given) is given
    assert set(given) == {"z", "x", "__header__", "__version__", "__globals__"}
    with pytest.raises(NotImplementedError, match="HDF reader"):
        so.loadmat(io.BytesIO(b"M" * 124 + b"\0\2IM"))
    with pytest.raises(TypeError, match="convert None"):
        so.savemat(io.BytesIO(), {"x": None})
    with pytest.raises(ValueError, match="restricted to 31 characters"):
        so.savemat(io.BytesIO(), {"x": {"a" * 32: 1}})
    so.savemat(io.BytesIO(), {"x": {"a" * 63: 1}}, long_field_names=True)
    with pytest.warns(so.matlab.MatWriteWarning, match="underscore"):
        so.savemat(io.BytesIO(), {"_x": 1})


def test_versions_and_split():
    for path in FILES:
        ours, theirs = (result(m.matlab.matfile_version, str(path)) for m in (so, sp))
        assert ours[0] == theirs[0]
        if ours[0] == (1, 0):
            with open(path, "rb") as f, open(path, "rb") as g:
                ours, theirs = result(so.matlab.varmats_from_mat, f), result(sp.matlab.varmats_from_mat, g)
            assert type(ours[1]).__name__ == type(theirs[1]).__name__
            if theirs[1] is None:
                assert [(n, x.getvalue()) for n, x in ours[0]] == [(n, x.getvalue()) for n, x in theirs[0]]


def test_corrupted_compression():
    f = io.BytesIO()
    so.savemat(f, {"x": nm.arange(1000.0)}, do_compression=True)
    data = bytearray(f.getvalue())
    data[-4:] = b"\0\0\0\0"  # the checksum
    with pytest.raises(Exception, match="incorrect data check"):
        so.loadmat(io.BytesIO(data))


def test_object_arrays_index_as_arrays_of_numpy():
    items = [[1, "a", None], [2.5, (1, 2), "b"]]
    theirs = np.empty((2, 3), object)
    for i in range(2):
        theirs[i] = items[i]
    ours = as_cells([list(row) for row in items])
    assert ours.shape == (2, 3)
    assert ours.ndim == 2
    assert ours.size == 6
    assert len(ours) == 2
    assert ours.dtype == object
    assert ours.dtype.hasobject
    for key in [0, -1, (1, 2), (slice(None), 1), (slice(None, None, -1), slice(1, None)), ..., (0, ...), None,
                np.array([1, 0]), (np.array([1, 0]), np.array([2, 1])), theirs == 1]:
        same(ours[key], theirs[key])
    for name in "ravel", "flatten", "squeeze", "transpose", "copy", "tolist":
        same(getattr(ours, name)(), getattr(theirs, name)())
    same(ours.T.ravel("F"), theirs.T.ravel("F"))
    same(ours.reshape(3, 2), theirs.reshape(3, 2))
    same(list(ours.flat), list(theirs.flat))
    assert ours.item(4) == ours.item(1, 1) == (1, 2)
    for key, value in [((0, 0), "new"), ((slice(None), 1), 7), (1, [3, 4, 5]), ((slice(None), slice(2)), [[1], [2]])]:
        ours[key] = value
        theirs[key] = value
        same(ours, theirs)
    view, copied = ours[0], ours.copy()
    view[1] = "through the view"
    assert ours[0, 1] == "through the view"
    assert copied[0, 1] != ours[0, 1]
    assert (ours == ours[:]).all()
    assert (ours != copied).sum() == 1
    for bad in (lambda: ours[2, 0], lambda: ours[0, 0, 0]):
        with pytest.raises(IndexError):
            bad()


def test_struct_arrays():
    a = ObjectArray({"x": [1, "b", 3], "n": nm.arange(3.0)})
    assert a.dtype.names == ("x", "n")
    assert a["x"][1] == "b"
    assert a[1]["n"] == 1
    assert a[2].tolist() == (3, 2.0)
    a["x"] = 5
    a[1]["n"] = 7
    a[0] = ("z", 9)
    assert a["x"].tolist() == ["z", 5, 5]
    assert a["n"].tolist() == [9, 7, 2]
    assert a[1:]["n"].tolist() == [7, 2]
    with pytest.raises(ValueError, match="no field of name q"):
        a["q"]


def test_numpy_takes_arrays_of_objects():
    file = io.BytesIO()
    scipy.io.savemat(file, {"c": np.array([[1.0, "ab"], [np.arange(3), None]], dtype=object)[:, :1],
                            "s": {"a": 1.0, "b": "text"}})
    ours, theirs = sciers.io.loadmat(file), scipy.io.loadmat(file)
    c, s = np.asarray(ours["c"]), np.asarray(ours["s"])
    assert c.dtype == object and c.shape == theirs["c"].shape
    assert all(np.array_equal(np.asarray(a), b) for a, b in zip(c.flat, theirs["c"].flat, strict=True))
    assert s.dtype == theirs["s"].dtype and s.shape == theirs["s"].shape
    assert np.array_equal(np.asarray(s["b"][0, 0]), theirs["s"]["b"][0, 0])
