"""Bytes of files that cannot be trusted: no more memory is taken than there are bytes, whatever the file claims."""

__all__ = ["MOST_WITHOUT_BYTES", "read_exactly", "read_most"]

_BLOCK = 1 << 24
# The most elements to make for a claim that no bytes of the file stand behind, such as structs without fields.
MOST_WITHOUT_BYTES = 1 << 20


def read_most(f, n):
    """The next ``n`` bytes of ``f``, or those that are left if there are fewer, as a writeable buffer."""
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
