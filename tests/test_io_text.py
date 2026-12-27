"""The text formats of ``sciers.io`` against those of ``scipy.io``: Matrix Market, Harwell-Boeing and ARFF."""

import bz2
import gzip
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
from test_io_matlab import converted, result

HEAD = "%%MatrixMarket matrix "
FILES = [HEAD + text for text in [
    "coordinate real general\n3 3 2\n1 1 1.5\n3 2 -2e3\n", "coordinate pattern symmetric\n3 3 2\n1 1\n3 2\n",
    "coordinate integer skew-symmetric\n%a\n%b\n\n3 3 1\n3 2 5\n",
    "coordinate complex hermitian\n3 3 2\n1 1 1 0\n3 2 1 2\n", "array real general\n2 3\n1\n2\n3\n4\n5\n6",
    "array real symmetric\n2 2\n1\n2\n3\n", "array real skew-symmetric\n3 3\n1\n2\n3\n",
    "array complex hermitian\n2 2\n1 0\n2 1\n3 0\n", "coordinate unsigned-integer general\n2 2 1\n1 1 18446744073709551615\n",
    "coordinate integer general\n2 2 1\n1 1 9223372036854775808\n", "coordinate real general\n3 3 2\n1 1 1.5\n",
    "coordinate real general\n3 3 1\n1 1 1.5\n1 1 2\n", "coordinate real general\n3 3 1\n4 1 1.5\n",
    "coordinate real general\n3 3 1\n1 0 1.5\n", "coordinate real general\n3 3 1\n1 1 x\n",
    "coordinate real general\n3 3 1\n1 1\n", "coordinate real general\n3 3\n", "coordinate real general\n-3 3 1\n",
    "coordinate real general\n3 3 -1\n", "array real general\n3 3 1\n", "foo real general\n",
    "coordinate foo general\n1 1 1", "coordinate real foo\n1 1 1", "coordinate real general\n",
    "array pattern general\n1 1\n1\n", "coordinate real general\r\n3 3 2\r\n1 1 1.5\r\n\r\n3 2 nan\r\n",
    "coordinate real general\n3000000000 3 1\n2999999999 1 1.5\n", "coordinate real general\n3 3 0\n",
    "coordinate real general\n0 0 0\n", "coordinate real general\n3 3 3\n  1   1\t.5\n2 2 5.\n3 3 -inf extra\n",
    "coordinate real general\n3 3 1\n1 1 1e999\n", "coordinate real general\n3 3 1\n1 1 +1\n"]] + ["hello\n", ""]


@pytest.mark.parametrize("text", FILES)
def test_matrix_market_reads_as_scipy(text):
    for f in ("mminfo", "mmread"):
        options = {"spmatrix": False} if f == "mmread" else {}
        (ours, e), (theirs, d) = (result(getattr(m, f), io.BytesIO(text.encode()), **options) for m in (so, sp))
        assert type(e) is type(d)
        if d is not None:
            assert str(e).removeprefix("Line 2: ") == str(d).removeprefix("Line 2: ")
        elif scipy.sparse.issparse(theirs):
            assert ours.shape == theirs.shape
            for name in ("row", "col", "data"):
                same(getattr(ours, name), getattr(theirs, name))
        else:
            same(ours, theirs)


OPTIONS = [{}, {"symmetry": "general"}, {"symmetry": None}, {"precision": 4}, {"field": "real"}, {"field": "pattern"},
           {"field": "complex"}, {"field": "integer"}, {"comment": "a\nb"}, {"symmetry": "symmetric"}, {"precision": 0},
           {"symmetry": "skew-symmetric"}]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", ["i1", "u1", "i4", "u4", "i8", "u8", "f4", "f8", "c8", "c16"])
def test_matrix_market_writes_as_scipy(dtype):
    rng = np.random.default_rng(1)
    base = rng.random((5, 5)) * 200 - 60 * (dtype[0] != "u")
    if dtype[0] == "c":
        base = base + 1j * rng.random((5, 5))
    base = base.astype(dtype) * (rng.random((5, 5)) < 0.6)
    matrices = [base, base + base.T, base + base.T.conj(), base[:3], *([] if dtype[0] == "u" else [base - base.T])]
    for a in matrices:
        for x in a, scipy.sparse.coo_array(a), scipy.sparse.csr_array(a):
            y = converted(x)
            for options in OPTIONS:
                if len(a) == 3 and options.get("symmetry") not in (None, "general"):
                    with pytest.raises(ValueError, match="must be square"):
                        so.mmwrite(io.BytesIO(), y, **options)
                    continue
                f, g = io.BytesIO(), io.BytesIO()
                so.mmwrite(f, y, **options)
                sp.mmwrite(g, x, **options)
                if dtype in ("f4", "c8") and options.get("field") in ("real", "complex"):
                    # Of two shortest texts of the same number, each can take another.
                    ours, theirs = (sp.mmread(io.BytesIO(h.getvalue()), spmatrix=False) for h in (f, g))
                    assert (ours != theirs).sum() == 0
                else:
                    assert f.getvalue() == g.getvalue(), options


def test_matrix_market_where_scipy_is_wrong():
    f = io.BytesIO()
    so.mmwrite(f, nm.array([[1.5, 2]], "f2"))
    assert b"array real general\n%\n1 2\n1.5\n2\n" in f.getvalue()
    so.mmwrite(f := io.BytesIO(), nm.array([[True, False]]))
    assert b"array integer general\n%\n1 2\n1\n0\n" in f.getvalue()
    # Matrices without rows end SciPy's process.
    for shape in [(0, 0), (0, 3), (3, 0)]:
        so.mmwrite(f := io.BytesIO(), nm.zeros(shape))
        assert so.mmread(io.BytesIO(f.getvalue())).shape == shape
        for symmetry in ("general", "symmetric", "skew-symmetric"):
            assert so.mmread(io.StringIO(f"{HEAD}array real {symmetry}\n0 0\n")).shape == (0, 0)
    for text in ("array real symmetric\n2 2\n1\n2\n", "array real skew-symmetric\n2 2\n1\n2\n",
                 "array real symmetric\n2 3\n1\n2\n3\n"):
        with pytest.raises(ValueError, match="Truncated|Too many|must be square"):
            so.mmread(io.StringIO(HEAD + text))
    assert so.mmread(io.StringIO(HEAD + "array real general\n1 1\n1.5D+3\n")).item() == 1500


def test_matrix_market_large_in_parallel():
    rng = np.random.default_rng(2)
    n = 60_000
    a = sciers.sparse.coo_array((nm.asarray(rng.standard_normal(n) * 10.0 ** rng.integers(-300, 300, n)),
                                 (nm.asarray(rng.integers(0, 10**6, n)), nm.asarray(rng.integers(0, 10**3, n)))),
                                shape=(10**6, 10**3))
    so.mmwrite(f := io.BytesIO(), a)
    for m in (so, sp):
        f.seek(0)
        b = m.mmread(f, spmatrix=False)
        for name in ("row", "col", "data"):
            np.testing.assert_array_equal(np.asarray(getattr(b, name)), np.asarray(getattr(a, name)))
    text = f.getvalue().replace(b"\n", b"\n\n \t\n")
    assert (so.mmread(io.BytesIO(text), spmatrix=False) != a).nnz == 0
    lines = f.getvalue().splitlines(keepends=True)
    for change, message in [(lines[:-1], "Truncated file. Expected another 1 lines."),
                            ([*lines, b"1 1 1\n"], f"Line {n + 4}: Too many lines"),
                            ([*lines[:50_000], b"1 1 x\n", *lines[50_001:]], "Line 50001: Invalid floating")]:
        with pytest.raises(ValueError, match=message):
            so.mmread(io.BytesIO(b"".join(change)))


def test_matrix_market_files(tmp_path):
    a, name = nm.arange(6.0).reshape(2, 3), str(tmp_path / "a")
    so.mmwrite(name, a)
    text = pathlib.Path(name + ".mtx").read_bytes()
    pathlib.Path(name + ".mtx.gz").write_bytes(gzip.compress(text))
    pathlib.Path(name + ".mtx.bz2").write_bytes(bz2.compress(text))
    for end in (".mtx", ".mtx.gz", ".mtx.bz2"):
        assert (so.mmread(name + end) == a).all()
        assert so.mminfo(pathlib.Path(name + end)) == (2, 3, 6, "array", "real", "general")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        so.mmread(name)
    with pytest.raises(TypeError, match="binary mode"):
        so.mmwrite(io.StringIO(), a)
    for bad, message in [({"symmetry": "x"}, "Invalid symmetry"), ({"field": "x"}, "Invalid field")]:
        with pytest.raises(ValueError, match=message):
            so.mmwrite(io.BytesIO(), a, **bad)
    with pytest.raises(ValueError, match="Only 2D"):
        so.mmwrite(io.BytesIO(), nm.arange(3))
    f = io.BytesIO()
    so.mmwrite(f, sciers.sparse.eye_array(3))
    f.seek(0)
    with pytest.warns(DeprecationWarning, match="The default value for `spmatrix`"):
        assert isinstance(so.mmread(f), sciers.sparse.coo_matrix)


@pytest.mark.parametrize("dtype", ["f8", "f4", "i4", "i8", "u4"])
def test_harwell_boeing(dtype):
    rng = np.random.default_rng(3)
    a = (rng.random((30, 20)) * 100 - 50 * (dtype[0] != "u")) * (rng.random((30, 20)) < 0.2)
    a = a.astype(dtype)
    if dtype[0] == "f":
        a[0, 0], a[1, 1] = -1e-30, -1e30
    ours, theirs = io.StringIO(), io.StringIO()
    so.hb_write(ours, converted(scipy.sparse.csc_array(a)))
    if dtype != "u4":  # which SciPy does not write
        sp.hb_write(theirs, scipy.sparse.csc_array(a))
    for f in (ours, theirs)[:1 if dtype in ("f4", "u4") else 2]:  # SciPy's negative numbers of f4 have no space before
        for m in (so, sp):
            f.seek(0)
            np.testing.assert_allclose(np.asarray(m.hb_read(f, spmatrix=False).toarray()), a, rtol=1e-6)
    ours.seek(0)
    with pytest.warns(DeprecationWarning, match="The default value for `spmatrix`"):
        assert isinstance(so.hb_read(ours), sciers.sparse.csc_matrix)


def test_harwell_boeing_errors():
    a = sciers.sparse.csc_array(nm.eye(3))
    so.hb_write(f := io.StringIO(), a)
    text = f.getvalue()
    for old, new, message in [("RUA", "RSA", "unsymmetric"), ("RUA", "QUA", "Unrecognized"), ("(40I2)", "(40E2.1)", "format"),
                              (" " * 20, "", "72 characters")]:
        assert old in text
        with pytest.raises(ValueError, match=message):
            so.hb_read(io.StringIO(text.replace(old, new, 1)))
    with pytest.raises(ValueError, match="Truncated"):
        so.hb_read(io.StringIO(text.rsplit("\n", 2)[0] + "\n"))
    with pytest.raises(NotImplementedError):
        so.hb_write(f, a, hb_info=1)


ARFF = sorted((pathlib.Path(sp.__file__).parent / "arff/tests/data").glob("*.arff"))


@pytest.mark.parametrize("path", ARFF, ids=lambda p: p.name)
def test_arff_files_of_scipy(path):
    (ours, e), (theirs, d) = (result(m.arff.loadarff, path) for m in (so, sp))
    assert (type(e).__name__, str(e)) == (type(d).__name__, str(d))
    if d is None:
        same(ours[0], theirs[0])
        assert repr(ours[1]) == repr(theirs[1])


def table(attributes, data):
    return io.StringIO("@relation 'a b'\n% comment\n" + "".join(f"@attribute {a}\n" for a in attributes) + "@data\n" + data)


def test_arff_lines():
    data, meta = so.arff.loadarff(table(["a real", "'b c' {x, 'y, z',w}"], "1, x\n\n%\n 2 , 'y, z'\n?,?\n3,w"))
    assert data["a"].tolist()[:2] == [1, 2]
    assert nm.isnan(data["a"][2])
    assert data["b c"].tolist() == [b"x", b"y, z", b"?", b"w"]
    assert meta["b c"] == ("nominal", ("x", "y, z", "w"))
    data, _ = so.arff.loadarff(table(["a real", "b INTEGER"], "1\t2\n3\t4\n"))
    assert data.tolist() == [(1, 2), (3, 4)]
    for attributes, text, message in [(["a real"], "q", "could not convert"), (["a real", "b real"], "1\n", "1 values for 2"),
                                      (["a {q,w}"], "z\n", "z value not in"), (["a real", "a real"], "", "same name"),
                                      (["a date 'yyyy yyyy'"], "", "Invalid date format")]:
        with pytest.raises((ValueError, so.arff.ParseArffError), match=message):
            so.arff.loadarff(table(attributes, text))
    with pytest.raises(so.arff.ParseArffError, match="ends within the header"):
        so.arff.loadarff(io.StringIO("@relation x\n"))
    with pytest.raises(NotImplementedError):
        so.arff.loadarff(table(["a string"], ""))


def test_spmatrix_warnings_only_for_sparse_results():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        so.mmread(io.StringIO(HEAD + "array real general\n1 1\n1\n"))
