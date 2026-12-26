"""Bytes of files that cannot be trusted: no more memory is taken than there are bytes, whatever the file claims."""

import io

import numers as _nm

__all__ = ["MOST_WITHOUT_BYTES", "read_exactly", "read_most"]

_BLOCK = 1 << 24
# The most elements to make for a claim that no bytes of the file stand behind, such as structs without fields.
MOST_WITHOUT_BYTES = 1 << 20


def read_most(f, n):
    """The next ``n`` bytes of ``f``, or those that are left if there are fewer, as a writeable buffer."""
    if n > 1 << 16 and isinstance(f, (io.BufferedReader, io.BytesIO)):
        at = f.tell()
        n = min(n, f.seek(0, 2) - at)
        f.seek(at)
        if n <= 0:
            return bytearray()
        data = memoryview(_nm.empty(n, "u1"))
        return data[:f.readinto(data)]
    data = bytearray()
    while len(data) < n:
        block = f.read(min(n - len(data), _BLOCK))
        if not block:
            break
        data += block
    return data


def read_exactly(f, n):
    """The next ``n`` bytes of ``f``."""
    if n < 0:
        raise ValueError(f"The file has a negative size, {n}.")
    data = read_most(f, n)
    if len(data) < n:
        raise OSError(f"could not read bytes: {n} expected, {len(data)} left in the file")
    return data
