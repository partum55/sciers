"""The binary formats of ``sciers.io`` but MAT-files against ``scipy.io``: WAV, NetCDF, IDL and Fortran."""

import io
import itertools
import pathlib
import struct
import sys
import warnings

import numers as nm
import numpy as np
import pytest
import sciers.io as so
import scipy.io as sp
from io_same import same

DATA = pathlib.Path(sp.__file__).parent / "tests/data"


def outcome(f, *args, **kwargs):
    """The result, the error and the warnings of a call."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result, error = f(*args, **kwargs), None
        except Exception as e:  # noqa: BLE001
            result, error = None, e
    return result, error, sorted({str(w.message) for w in caught})


class Stream:
    """A file that cannot seek."""

    def __init__(self, data):
        self._f = io.BytesIO(data)

    def read(self, n=-1):
        return self._f.read(n)

    def seekable(self):
        return False


@pytest.mark.parametrize("path", sorted(DATA.glob("*.wav")), ids=lambda p: p.name)
def test_wav_files_of_scipy(path):
    data = path.read_bytes()
    for given in [(path,), (path, True), (io.BytesIO(data),), (Stream(data),)]:
        again = (Stream(data),) if isinstance(given[0], Stream) else given
        (ours, e, w), (theirs, d, v) = outcome(so.wavfile.read, *given), outcome(sp.wavfile.read, *again)
        assert (type(e), str(e), w) == (type(d), str(d), v)
        if d is None:
            assert ours[0] == theirs[0]
            same(ours[1], theirs[1])
            assert ours[1].flags.writeable == theirs[1].flags.writeable


@pytest.mark.parametrize("dtype", ["u1", "<i2", ">i2", "i4", "i8", "f4", ">f8", "f8"])
def test_wav_same_bytes_as_scipy(dtype, tmp_path):
    for shape in [(100,), (7,), (20, 1), (20, 3), (0,)]:
        x = np.arange(np.prod(shape)).reshape(shape).astype(dtype)
        ours, theirs = tmp_path / "ours.wav", io.BytesIO()
        so.wavfile.write(ours, 8000, nm.asarray(x))
        sp.wavfile.write(theirs, 8000, x)
        assert ours.read_bytes() == theirs.getvalue()
        if x.size:
            for mmap in (False, True):
                rate, y = so.wavfile.read(ours, mmap=mmap)
                assert rate == 8000
                np.testing.assert_array_equal(np.asarray(y), x[:, 0] if shape == (20, 1) else x)
                y[0] = 0


def test_wav_errors():
    for bad in (nm.zeros(3, "f2"), nm.zeros(3, "i1"), nm.zeros(3, "c8")):
        with pytest.raises(ValueError, match="Unsupported data type"):
            so.wavfile.write(io.BytesIO(), 8000, bad)
    with pytest.raises(ValueError, match="one or two dimensions"):
        so.wavfile.write(io.BytesIO(), 8000, nm.zeros((2, 2, 2)))

    def file(channels, align, bits, kind=1):
        return b"RIFF\x34\0\0\0WAVEfmt " + struct.pack("<IHHIIHH", 16, kind, channels, 8, 8 * align, align, bits) + (
            b"data\4\0\0\0abcd")
    # The first two and the last end SciPy with other errors, or give it samples that are not in the file.
    for given in [(0, 1, 8), (1, 0, 8), (2, 1, 8), (1, 9, 72), (1, 2, 8), (1, 2, 16, 3), (1, 1, 8, 7)]:
        with pytest.raises(ValueError, match="WAV header|Unsupported|MULAW"):
            so.wavfile.read(io.BytesIO(file(*given)))
    with pytest.raises(ValueError, match="No fmt chunk"):
        so.wavfile.read(io.BytesIO(b"RIFF\x34\0\0\0WAVEdata\4\0\0\0abcd"))


def same_netcdf(ours, theirs):
    assert ours.dimensions == theirs.dimensions
    assert ours.version_byte == theirs.version_byte
    for a, b in [(ours, theirs), *((ours.variables[name], theirs.variables[name]) for name in theirs.variables)]:
        assert list(a._attributes) == list(b._attributes)
        for name, value in b._attributes.items():
            np.testing.assert_array_equal(np.asarray(getattr(a, name)), value)
    assert list(ours.variables) == list(theirs.variables)
    for name, b in theirs.variables.items():
        a = ours.variables[name]
        for key in ("shape", "isrec", "dimensions"):
            assert getattr(a, key) == getattr(b, key)
        assert (a.typecode(), a.itemsize()) == (b.typecode(), b.itemsize())
        x, y = a[...], b[...]
        if isinstance(y, np.ma.MaskedArray):
            np.testing.assert_array_equal(np.asarray(x.mask), y.mask)
            x, y = x.filled(0), y.filled(0)
        same(x, np.asarray(y))


@pytest.mark.parametrize("path", sorted(DATA.glob("*.nc")), ids=lambda p: p.name)
def test_netcdf_files_of_scipy(path):
    for mmap, scale in itertools.product([None, False, True], [False, True]):
        with so.netcdf_file(path, mmap=mmap, maskandscale=scale) as ours, sp.netcdf_file(
                path, mmap=mmap, maskandscale=scale) as theirs:
            same_netcdf(ours, theirs)


def made(m, version, count):
    """A file with ``count`` variables of records."""
    rng = np.random.default_rng(count)
    array = nm.asarray if m is so else np.asarray
    f = m.netcdf_file(io.BytesIO(), "w", version=version)
    f.title, f.n, f.x, f.values, f.list = "abc", 5, 2.5, array(np.arange(3.0)), [1, 2]
    for name, length in ("t", None), ("x", 3), ("y", 5):
        f.createDimension(name, length)
    for i, dtype in enumerate(["b", "i2", "i4", "f4", "f8", "c"]):
        kind = "S1" if dtype == "c" else dtype
        v = f.createVariable(f"v{i}", dtype, ("x", "y"))
        v[:] = array(rng.integers(0, 9, (3, 5)).astype(kind))
        v.units = f"m{i}"
        if i < count:
            w = f.createVariable(f"r{i}", dtype, ("t", "y"))
            w[:2 + i % 2] = array(rng.integers(0, 9, (2 + i % 2, 5)).astype(kind))
            if dtype == "i2":
                w._FillValue = array(np.array(7, "i2"))
    f.flush()
    return f


def content(version, count):
    f = made(so, version, count)  # which closes its file when it goes
    return f.fp.getvalue()


@pytest.mark.parametrize("version", [1, 2])
def test_netcdf_same_bytes_as_scipy(version):
    for count in range(7):
        ours, theirs = made(so, version, count), made(sp, version, count)
        data = ours.fp.getvalue()
        if count < 2 or sys.version_info < (3, 14):
            # There SciPy fills records that were not written with those before them.
            assert data == theirs.fp.getvalue()
        same_netcdf(so.netcdf_file(io.BytesIO(data)), sp.netcdf_file(io.BytesIO(data)))
        # One more record of one variable: those of others are there too.
        f = so.netcdf_file(io.BytesIO(data), "a")
        f.new = "x"
        if count:
            f.variables["r0"][4] = 3
        f.flush()
        g = sp.netcdf_file(io.BytesIO(f.fp.getvalue()))
        assert g.new == b"x"
        if count:
            assert g._recs == 5
            assert g.variables["r0"][4].tolist() == [3] * 5
            assert g.variables["v1"][:].tolist() == ours.variables["v1"][:].tolist()


def test_netcdf_scalar_with_records():
    # SciPy writes the scalar over the second record.
    f = so.netcdf_file(io.BytesIO(), "w")
    f.createDimension("t", None)
    f.createVariable("s", "f8", ()).assignValue(2.5)
    f.createVariable("r", "i4", ("t",))[:3] = nm.arange(3)
    f.flush()
    for m in (so, sp):
        g = m.netcdf_file(io.BytesIO(f.fp.getvalue()))
        assert g.variables["s"].getValue() == 2.5
        assert g.variables["r"][:].tolist() == [0, 1, 2]


def test_netcdf_streamed_records():
    data = bytearray(content(1, 3))
    data[4:8] = b"\xff" * 4  # the number of records is not known
    assert so.netcdf_file(io.BytesIO(data)).variables["r1"].shape == (3, 5)


def test_netcdf_memory_map(tmp_path):
    path = tmp_path / "a.nc"
    path.write_bytes(content(1, 6))
    f = so.netcdf_file(path)
    x = f.variables["v0"].data  # bytes are always aligned, and so never copied
    with pytest.raises(RuntimeError, match="not writeable"):
        f.variables["v4"].assignValue(1)
    with pytest.warns(RuntimeWarning, match="Cannot close a netcdf_file"):
        f.close()
    assert x.shape == (3, 5)
    assert x.sum() > 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with so.netcdf_file(path) as f:
            f.variables["v4"][:].copy()


def test_netcdf_does_not_destroy_what_it_cannot_read(tmp_path):
    path = tmp_path / "a.nc"
    data = content(1, 2)[:-30]
    path.write_bytes(data)
    with pytest.raises(ValueError, match="ends within"):
        so.netcdf_file(path, "a")
    assert path.read_bytes() == data


def test_netcdf_attributes_do_not_replace_methods():
    f = so.netcdf_file(io.BytesIO(), "w")
    f._attributes.update({"close": "x", "fp": 1, "title": "t"})
    f.flush()
    g = so.netcdf_file(io.BytesIO(f.fp.getvalue()))
    assert callable(g.close)
    assert g._attributes["close"] == b"x"
    assert g.title == b"t"


@pytest.mark.parametrize("path", sorted(DATA.glob("*.sav")), ids=lambda p: p.name)
def test_idl_files_of_scipy(path):
    (ours, _, w), (theirs, _, v) = outcome(so.readsav, path), outcome(sp.readsav, path)
    assert w == v
    same(dict(ours), dict(theirs))
    for name, x in theirs.items():
        assert getattr(ours, name.upper()) is ours[name]
        if isinstance(x, np.recarray):
            for field in x.dtype.names:
                same(getattr(ours[name], field.lower()), x[field.lower()])
                same(ours[name][field.lower()], x[field])


def test_idl_options(tmp_path, capsys):
    path = DATA / "various_compressed.sav"
    files = [tmp_path / "ours", tmp_path / "theirs"]
    given = {}
    assert so.readsav(path, given, uncompressed_file_name=files[0]) is given
    sp.readsav(path, uncompressed_file_name=files[1])
    assert files[0].read_bytes() == files[1].read_bytes()
    assert type(so.readsav(files[0], python_dict=True, verbose=True)) is dict
    assert "Successfully read" in capsys.readouterr().out


def idl(path, *records):
    data = b"SR\0\4"
    for kind, body in records:
        data += struct.pack(">iIIi", kind, len(data) + 16 + len(body), 0, 0) + body
    path.write_bytes(data)
    return path


def integers(*values):
    return struct.pack(f">{len(values)}i", *values)


@pytest.mark.filterwarnings("ignore:Variable referenced by pointer")
def test_idl_cyclic_pointers(tmp_path):
    def pointer(index, to):
        return 16, integers(index, 0, 10, 0, 7, to)

    variable = 2, integers(1) + b"A\0\0\0" + integers(10, 0, 7, 1)
    end = 6, b""
    # SciPy never comes back from these two.
    assert so.readsav(idl(tmp_path / "a", pointer(1, 1), variable, end))["a"] is None
    assert so.readsav(idl(tmp_path / "a", pointer(1, 2), pointer(2, 1), variable, end))["a"] is None
    # An array with a pointer to itself.
    array = 16, integers(1, 0, 10, 4, 8, 0, 8, 2, 1, 0, 0, 1, 2, 7, 1, 0)
    a = so.readsav(idl(tmp_path / "a", array, variable, end))["a"]
    assert a.shape == (2,)
    assert a[0] is a
    assert a[1] is None


def test_idl_records_go_forward(tmp_path):
    path = idl(tmp_path / "a", (19, integers(0)), (6, b""))
    data = bytearray(path.read_bytes())
    data[8:12] = integers(4)  # the next record is this one
    path.write_bytes(data)
    with pytest.raises(ValueError, match="next record"):
        so.readsav(path)


@pytest.mark.parametrize("path", sorted(DATA.glob("fortran-*.dat")), ids=lambda p: p.name)
def test_fortran_files_of_scipy(path):
    kinds = {"fortran-mixed.dat": ("i4,f4", "(2,)f8"), "fortran-3x3d-2i.dat": ("(3,3)f8", "2i4")}.get(
        path.name, ("<f8" if "sf8" in path.name else "<i4",))
    for given in kinds:
        with so.FortranFile(path) as ours, sp.FortranFile(path) as theirs:
            (x, e, _), (y, d, _) = outcome(ours.read_record, given), outcome(theirs.read_record, given)
        assert type(e) is type(d)
        if d is None:
            np.testing.assert_array_equal(np.asarray(x), y)


def test_fortran_records(tmp_path):
    path = tmp_path / "a"
    items = np.arange(6).reshape(2, 3).T, np.float32(2.5), np.array([1.5])
    with so.FortranFile(path, "w") as f:
        f.write_record(*map(nm.asarray, items))
        f.write_record(nm.arange(4, dtype="i4"))
    with so.FortranFile(path) as ours, sp.FortranFile(path) as theirs:
        dtypes = "(3,2)i8", "f4", "f8"
        same(ours.read_record(*dtypes), theirs.read_record(*dtypes))
        same(ours.read_ints(), theirs.read_ints())
        with pytest.raises(so.FortranEOFError):
            ours.read_ints()
    data = path.read_bytes()
    for bad, error in [(data[:2], so.FortranFormattingError), (data[:20], so.FortranFormattingError),
                       (b"\xf0\xff\xff\xff", so.FortranFormattingError), (b"\3\0\0\0", ValueError),
                       (b"\4\0\0\0aaaa\5\0\0\0", ValueError)]:
        with pytest.raises(error):
            so.FortranFile(io.BytesIO(bad)).read_ints()
    with pytest.raises(ValueError, match="not a multiple"):
        so.FortranFile(io.BytesIO(bytes(8))).read_record("V0")
    with pytest.warns(UserWarning, match="not unsigned"):
        so.FortranFile(io.BytesIO(), header_dtype="i4")


def test_netcdf_variable_that_is_never_written():
    f = so.netcdf_file(io.BytesIO(), "w")
    f.createDimension("x", 50_000)
    f.createVariable("v", "f8", ("x",))
    f.flush()
    assert not so.netcdf_file(io.BytesIO(f.fp.getvalue())).variables["v"][:].any()


@pytest.mark.parametrize("dtype", ["i2", "i4", "i8", "f4", "f8"])
def test_mapped_samples_can_be_written(tmp_path, dtype):
    """Also where the header leaves them unaligned; the file stays as it is."""
    path = tmp_path / "a.wav"
    so.wavfile.write(path, 8000, nm.arange(100).astype(dtype))
    before = path.read_bytes()
    x = so.wavfile.read(path, mmap=True)[1]
    x[0] = 7
    assert x[:3].tolist() == [7, 1, 2]
    assert np.asarray(x).flags.writeable
    del x
    assert path.read_bytes() == before
