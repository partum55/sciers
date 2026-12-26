"""``scipy.datasets``: example data, downloaded when first asked for.

The files are those of SciPy's repositories on GitHub. Each is kept in the folder ``sciers-data`` of the user's cache:
``$XDG_CACHE_HOME`` or ``~/.cache``, ``~/Library/Caches`` on macOS, ``%LOCALAPPDATA%`` on Windows. A file whose SHA-256 is
not the expected one is never used.
"""

import bz2 as _bz2
import hashlib as _hashlib
import io as _io
import os as _os
import pathlib as _pathlib
import sys as _sys
import tempfile as _tempfile

import numers as _nm

__all__ = ["ascent", "clear_cache", "download_all", "electrocardiogram", "face"]

_REPOSITORIES = "https://raw.githubusercontent.com/scipy/"
# The file of each function: its name, URL and SHA-256.
_FILES = {
    "ascent": ("ascent.dat", _REPOSITORIES + "dataset-ascent/main/ascent.dat",
               "03ce124c1afc880f87b55f6b061110e2e1e939679184f5614e38dacc6c1957e2"),
    "electrocardiogram": ("ecg.dat", _REPOSITORIES + "dataset-ecg/main/ecg.dat",
                          "f20ad3365fb9b7f845d0e5c48b6fe67081377ee466c3a220b7f69f35c8958baf"),
    "face": ("face.dat", _REPOSITORIES + "dataset-face/main/face.dat",
             "9d8b0b4d081313e2b485748c770472e5a95ed1738146883d84c7030493e82886"),
}
_LARGEST = 1 << 24  # bytes; the files have at most 1.6 million


def _cache():
    if _sys.platform == "win32":
        base = _os.environ.get("LOCALAPPDATA") or "~/AppData/Local"
    elif _sys.platform == "darwin":
        base = "~/Library/Caches"
    else:
        base = _os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    return _pathlib.Path(base).expanduser() / "sciers-data"


def _fetch(dataset, folder=None):
    """The bytes of the file of ``dataset``, from ``folder`` or else downloaded into it."""
    name, url, sha256 = _FILES[dataset]
    folder = _cache() if folder is None else _pathlib.Path(folder)
    try:
        data = (folder / name).read_bytes()
        if _hashlib.sha256(data).hexdigest() == sha256:
            return data
    except FileNotFoundError:
        pass
    from urllib import request  # slow to import, and few need it

    with request.urlopen(request.Request(url, headers={"User-Agent": "sciers"}), timeout=60) as response:
        data = response.read(_LARGEST)
    found = _hashlib.sha256(data).hexdigest()
    if found != sha256:
        raise ValueError(f"SHA256 hash of downloaded file ({name}) does not match the known hash: expected {sha256} "
                         f"but got {found}. The download may be incomplete.")
    folder.mkdir(parents=True, exist_ok=True)
    # Into a file of another name first, so that there is never a part of one under its own.
    handle, part = _tempfile.mkstemp(dir=folder, prefix=name + ".", suffix=".part")
    try:
        with open(handle, "wb") as f:
            f.write(data)
        _os.replace(part, folder / name)
    except BaseException:
        _os.unlink(part)
        raise
    return data


def ascent():
    """A grey image of 512 by 512 pixels: people climbing stairs, from https://pixnio.com/people/accent-to-the-top."""
    # The file is a pickle of an array of NumPy, whose pixels start at this byte.
    return _nm.frombuffer(_fetch("ascent"), dtype=_nm.uint8, count=512 * 512, offset=149).reshape(512, 512).copy()


def electrocardiogram():
    """Five minutes of an electrocardiogram in millivolts, sampled at 360 Hz.

    From 19:35 on of record 208 of the MIT-BIH Arrhythmia Database (Moody and Mark, 2001) of PhysioNet (Goldberger and
    others, 2000). It has artifacts of noise, and heartbeats both usual and pathological.
    """
    with _nm.load(_io.BytesIO(_fetch("electrocardiogram"))) as file:
        ecg = file["ecg"].astype(_nm.int64)
    # From the units of the converter, which has its zero at 1024 and 200 of them in a millivolt.
    return (ecg - 1024) / 200.0


def face(gray=False):
    """A colour image of a raccoon's face, 768 by 1024 pixels by 3, or a grey one of 768 by 1024 with ``gray``.

    From https://pixnio.com/fauna-animals/raccoons/raccoon-procyon-lotor.
    """
    image = _nm.frombuffer(_bz2.decompress(_fetch("face")), dtype=_nm.uint8).reshape(768, 1024, 3)
    if gray:
        image = 0.21 * image[:, :, 0] + 0.71 * image[:, :, 1] + 0.07 * image[:, :, 2]
    return image.astype(_nm.uint8)


def download_all(path=None):
    """Downloads the files that are not there yet into the folder ``path``, by default the cache."""
    for dataset in _FILES:
        _fetch(dataset, path)


def clear_cache(datasets=None):
    """Deletes the cached files of ``datasets``, a function of this module or a list of them, by default of all.

    It deletes only what this module wrote, never the folder or other files in it.
    """
    if datasets is None:
        names = list(_FILES)
    else:
        names = [f.__name__ for f in (datasets if isinstance(datasets, list | tuple) else [datasets])]
    for name in names:
        if name not in _FILES:
            raise ValueError(f"Dataset method {name} doesn't exist. Please check if the passed dataset is a subset of "
                             f"the following dataset methods: {list(_FILES)}")
    for name in names:
        file = _FILES[name][0]
        for path in _cache().glob(f"{file}*"):
            if path.name == file or (path.name.startswith(f"{file}.") and path.suffix == ".part"):
                print(f"Cleaning the file {path.name} for dataset {name}")
                path.unlink(missing_ok=True)
