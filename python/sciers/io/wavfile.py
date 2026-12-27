"""``scipy.io.wavfile``: sounds in WAV files with samples that are not compressed."""

import os
import struct
import warnings

import numers as _nm

from ._read import read_most

__all__ = ["WavFileWarning", "read", "write"]

_PCM, _FLOAT, _EXTENSIBLE = 1, 3, 0xFFFE
# The names of other formats, for the message.
_NAMES = {
    0x0002: "ADPCM", 0x0010: "OKI_ADPCM", 0x0011: "DVI_ADPCM", 0x0012: "MEDIASPACE_ADPCM", 0x0013: "SIERRA_ADPCM",
    0x0006: "ALAW", 0x0007: "MULAW", 0x0031: "GSM610", 0x0050: "MPEG", 0x0055: "MPEGLAYER3", _EXTENSIBLE: "EXTENSIBLE"}
_MOST = 0xFFFFFFFF


class WavFileWarning(UserWarning):
    """Something in a WAV file is unusual, but its sound can be read."""


class _Forward:
    """A stream that cannot seek, but can go forward by reading."""

    def __init__(self, f):
        self._f, self._at = f, 0

    def read(self, size):
        data = self._f.read(size)
        self._at += len(data)
        return data

    def seek(self, offset, whence):
        while offset > 0 and (data := self.read(min(offset, 1 << 24))):
            offset -= len(data)

    def tell(self):
        return self._at


def _unpack(f, layout):
    data = f.read(struct.calcsize(layout))
    try:
        return struct.unpack(layout, data)
    except struct.error:
        raise ValueError("Unexpected end of file.") from None


def _skip(f, size):
    """Goes over the rest of a chunk, which has an even number of bytes in the file."""
    f.seek(size, 1)


def _riff(f):
    """Reads the start of the file: its size, the order of the bytes, and the size of the samples if it is there."""
    kind = f.read(4)
    if kind not in (b"RIFF", b"RIFX", b"RF64"):
        raise ValueError(f"File format {kind!r} not understood. Only 'RIFF', 'RIFX', and 'RF64' supported.")
    order = ">" if kind == b"RIFX" else "<"
    (size,), form, data_size = _unpack(f, order + "I"), f.read(4), None
    if kind == b"RF64":
        if f.read(4) != b"ds64":
            raise ValueError("Invalid RF64 file: ds64 chunk not found.")
        length, size, data_size = _unpack(f, "<IQQ")
        if length < 16:
            raise ValueError("Invalid RF64 file: the ds64 chunk is too short.")
        _skip(f, length - 16)
    if form != b"WAVE":
        raise ValueError(f"Not a WAV file. RIFF form type is {form!r}.")
    return size + 8, order, data_size


def _format(f, order):
    """The format, number of channels, rate, bytes of all channels at a time, and bits of a sample."""
    (size,) = _unpack(f, order + "I")
    if size < 16:
        raise ValueError("Binary structure of wave file is not compliant")
    kind, channels, rate, bytes_per_second, align, bits = _unpack(f, order + "HHIIHH")
    left = size - 16
    if kind == _EXTENSIBLE and left >= 2:
        (length,) = _unpack(f, order + "H")
        if length < 22:
            raise ValueError("Binary structure of wave file is not compliant")
        _, _, number, a, b, tail = _unpack(f, order + "HIIHH8s")
        left -= 24
        if (a, b, tail) == (0, 0x10, bytes.fromhex("800000AA00389B71")):  # an ordinary format
            kind = number
    if kind not in (_PCM, _FLOAT):
        name = _NAMES.get(kind, f"{kind:#06x}")
        raise ValueError(f"Unknown wave file format: {name}. Supported formats: PCM, IEEE_FLOAT")
    _skip(f, max(left, 0) + size % 2)
    if kind == _PCM and bytes_per_second != rate * align:
        raise ValueError("WAV header is invalid: nAvgBytesPerSec must equal product of nSamplesPerSec and nBlockAlign, "
                         f"but file has nSamplesPerSec = {rate}, nBlockAlign = {align}, and nAvgBytesPerSec = "
                         f"{bytes_per_second}")
    if not channels or align < channels:
        raise ValueError(f"WAV header is invalid: {channels} channels cannot have {align} bytes per sample.")
    return kind, channels, rate, align, bits


def _samples(f, order, size, form, mmap):
    kind, channels, _, align, bits = form
    width = align // channels
    if kind == _FLOAT:
        if bits not in (32, 64) or bits != 8 * width:
            raise ValueError(f"Unsupported bit depth: the WAV file has {bits}-bit floating-point data.")
        dtype = f"{order}f{width}"
    elif 1 <= bits <= 8 and width == 1:
        dtype = "u1"
    elif bits > 64 or width > 8 or 1 <= bits <= 8:
        raise ValueError(f"Unsupported bit depth: the WAV file has {bits}-bit integer data.")
    else:
        dtype = f"{order}i{width}" if width in (1, 2, 4, 8) else None

    if mmap:
        if dtype is None:
            raise ValueError(f"mmap=True not compatible with {width}-byte container size.")
        start = f.tell()
        # Fields of structs can be anywhere in a file, other elements only where they are aligned.
        data = _nm.memmap(f, dtype=[("", dtype)], mode="c", offset=start, shape=(size // width,))["f0"]
        if not isinstance(data, _nm.memmap):
            data = _nm.array(data)  # samples that are not aligned: NumPy would see them as read-only
        f.seek(start + size)
    elif dtype is None:
        # The bytes are the highest of a wider integer, so that the loudest sound is that of the wider integer.
        data = _nm.frombuffer(read_most(f, size), "u1")
        data = data[:len(data) // width * width].reshape(-1, width)
        wide = 4 if width == 3 else 8
        a = _nm.zeros((len(data), wide), "u1")
        a[:, slice(width) if order == ">" else slice(wide - width, None)] = data
        data = a.view(f"{order}i{wide}").reshape(-1)
    else:
        data = read_most(f, size)
        data = _nm.frombuffer(data, dtype, len(data) // _nm.dtype(dtype).itemsize)
        data.flags.writeable = _is_file(f)
    f.seek(size % 2, 1)
    return data.reshape(-1, channels) if channels > 1 else data


def _is_file(f):
    try:
        return f.fileno() >= 0
    except (AttributeError, OSError):
        return False


def read(filename, mmap=False):
    """The sound in a WAV file.

    Parameters
    ----------
    filename : str, path or file-like
        The file, with integers of 1 to 64 bits or floating-point numbers of 32 or 64 bits.
    mmap : bool, optional
        Whether to read the samples only when they are used. Only for files given by name, and samples of 1, 2, 4 or 8
        bytes.

    Returns
    -------
    rate : int
        The number of samples per second.
    data : Array
        The samples: an axis for time, and one for the channels if there is more than one. Integers of up to 8 bits are
        ``uint8``, others have as many bytes as the file, or the next wider type, in which their highest bit is the highest.
        Those of a stream that is not a file of the system are read-only, except if they had to be widened.
    """
    if not hasattr(filename, "read"):
        with open(filename, "rb") as f:
            return _read(f, mmap)
    if filename.seekable():
        try:
            return _read(filename, False)
        finally:
            filename.seek(0)
    return _read(_Forward(filename), False)


def _warn(message):
    warnings.warn(message, WavFileWarning, skip_file_prefixes=(os.path.dirname(__file__),))


def _read(f, mmap):
    end, order, data_size = _riff(f)
    form = data = None
    while f.tell() < end:
        kind = f.read(4)
        if len(kind) < 4:
            if data is None:
                raise ValueError(f"Incomplete chunk ID: {kind!r}" if kind else "Unexpected end of file.")
            _warn(f"Incomplete chunk ID: {kind!r}, ignoring it." if kind else "Reached EOF prematurely; finished at "
                  f"{f.tell():d} bytes, expected {end:d} bytes from header.")
            break
        if kind == b"fmt ":
            form = _format(f, order)
        elif kind == b"data":
            if form is None:
                raise ValueError("No fmt chunk before data")
            (size,) = _unpack(f, order + "I")
            data = _samples(f, order, size if data_size is None else data_size, form, mmap)
        else:
            if kind not in (b"fact", b"LIST", b"JUNK", b"Fake"):
                _warn("Chunk (non-data) not understood, skipping it.")
            size = f.read(4)
            if len(size) == 4:
                (size,) = struct.unpack(order + "I", size)
                _skip(f, size + size % 2)
    if data is None:
        raise ValueError("The file has no samples.")
    return form[2], data


def write(filename, rate, data):
    """Writes a sound to a WAV file, which is of the format RF64 if it is larger than 4 GB.

    Parameters
    ----------
    filename : str, path or file-like
        The file. One that is open must be able to seek.
    rate : int
        The number of samples per second.
    data : Array
        The samples, of ``uint8``, ``int16``, ``int32``, ``int64``, ``float32`` or ``float64``, with an axis for time, and
        one for channels if there is more than one.
    """
    data = _nm.asarray(data)
    if data.dtype.name not in ("float32", "float64", "uint8", "int16", "int32", "int64"):
        raise ValueError(f"Unsupported data type '{data.dtype}'")
    if data.ndim not in (1, 2):
        raise ValueError("The samples must have one or two dimensions.")
    if not hasattr(filename, "write"):
        with open(filename, "wb") as f:
            _write(f, rate, data)
        return
    _write(filename, rate, data)
    filename.seek(0)


def _write(f, rate, data):
    channels = 1 if data.ndim == 1 else data.shape[1]
    is_float, width = data.dtype.kind == "f", data.itemsize
    align = channels * width
    form = struct.pack("<HHIIHH", _FLOAT if is_float else _PCM, channels, rate, rate * align, align, 8 * width)
    fact = b""
    if is_float:
        form += b"\0\0"
        fact = b"fact" + struct.pack("<II", 4, min(len(data), _MOST))
    chunks = b"fmt " + struct.pack("<I", len(form)) + form + fact + b"data" + struct.pack("<I", min(data.nbytes, _MOST))
    size = 4 + len(chunks) + data.nbytes  # of all that comes after it
    if size <= _MOST:
        f.write(b"RIFF" + struct.pack("<I", size) + b"WAVE" + chunks)
    else:
        f.write(b"RF64\xff\xff\xff\xffWAVEds64" + struct.pack("<IQQQI", 28, size + 36, data.nbytes, len(data), 0) + chunks)
    data = _nm.ascontiguousarray(data.astype(data.dtype.newbyteorder("<"), copy=False))
    f.write(memoryview(data).cast("B") if data.size else b"")
