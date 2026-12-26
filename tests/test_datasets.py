"""``sciers.datasets`` on small local files: nothing here uses the network."""

import bz2
import hashlib
import io

import numpy as np
import pytest
from sciers import datasets

ECG = np.arange(1000, 1100, dtype=np.uint16)


@pytest.fixture
def files(tmp_path, monkeypatch):
    """Files of the right format for the three functions, at URLs of this machine, and an empty cache."""
    npz = io.BytesIO()
    np.savez(npz, ecg=ECG)
    pixels = np.arange(768 * 1024 * 3, dtype=np.uint8)
    contents = {"ascent": bytes(149) + bytes(range(256)) * 1024 + b"end", "electrocardiogram": npz.getvalue(),
                "face": bz2.compress(pixels.tobytes(), 1)}
    source = tmp_path / "source"
    source.mkdir()
    table = {}
    for name, data in contents.items():
        file = datasets._FILES[name][0]
        (source / file).write_bytes(data)
        table[name] = (file, (source / file).as_uri(), hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(datasets, "_FILES", table)
    monkeypatch.setattr(datasets, "_cache", lambda: tmp_path / "cache" / "sciers-data")
    return source


def test_arrays(files):
    image = np.asarray(datasets.ascent())
    assert (image.shape, image.dtype) == ((512, 512), np.uint8)
    assert (image.ravel()[:300] == np.arange(300) % 256).all()
    ecg = np.asarray(datasets.electrocardiogram())
    np.testing.assert_array_equal(ecg, (ECG.astype(float) - 1024) / 200, strict=True)
    face = np.asarray(datasets.face())
    assert (face.shape, face.dtype) == ((768, 1024, 3), np.uint8)
    grey = np.asarray(datasets.face(gray=True))
    expected = (0.21 * face[:, :, 0] + 0.71 * face[:, :, 1] + 0.07 * face[:, :, 2]).astype("uint8")
    np.testing.assert_array_equal(grey, expected, strict=True)


def test_downloads_once(files):
    datasets.ascent()
    (files / "ascent.dat").unlink()
    datasets.ascent()
    # A damaged file is not used, and here cannot be downloaded again.
    (datasets._cache() / "ascent.dat").write_bytes(b"damaged")
    with pytest.raises(OSError, match="ascent"):
        datasets.ascent()


def test_wrong_file_is_not_kept(files):
    good = (files / "ascent.dat").read_bytes()
    (files / "ascent.dat").write_bytes(good[:-1])
    with pytest.raises(ValueError, match="SHA256"):
        datasets.ascent()
    assert not datasets._cache().exists()
    (files / "ascent.dat").write_bytes(good)
    datasets.ascent()


def test_interrupted_write(files, monkeypatch):
    def replace(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(datasets._os, "replace", replace)
    with pytest.raises(KeyboardInterrupt):
        datasets.ascent()
    assert list(datasets._cache().iterdir()) == []


def test_download_all(files, tmp_path):
    datasets.download_all(tmp_path / "here")
    assert sorted(p.name for p in (tmp_path / "here").iterdir()) == ["ascent.dat", "ecg.dat", "face.dat"]
    assert not datasets._cache().exists()
    datasets.download_all()
    assert len(list(datasets._cache().iterdir())) == 3


def test_clear_cache(files, capsys):
    datasets.clear_cache()  # nothing there
    datasets.download_all()
    cache = datasets._cache()
    for name in ("mine.dat", "ascent.dat.bak", "ascent.data", "ecg.dat.x1.part"):  # the last is left by a killed process
        (cache / name).write_text("")
    datasets.clear_cache(datasets.ascent)
    assert {p.name for p in cache.iterdir()} == {"mine.dat", "ascent.dat.bak", "ascent.data", "ecg.dat", "face.dat",
                                                 "ecg.dat.x1.part"}
    assert "ascent.dat for dataset ascent" in capsys.readouterr().out
    datasets.clear_cache([datasets.face])
    datasets.clear_cache()
    assert {p.name for p in cache.iterdir()} == {"mine.dat", "ascent.dat.bak", "ascent.data"}
    with pytest.raises(ValueError, match="doesn't exist"):
        datasets.clear_cache([datasets.face, datasets.download_all])


def test_cache_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets._sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert datasets._cache() == tmp_path / "sciers-data"
