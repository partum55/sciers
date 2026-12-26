"""Files that nobody should trust: each ends in a result or an ordinary exception, soon and with little memory.

They are read in processes of their own, whose memory and time are limited.
"""

import io
import multiprocessing
import pathlib
import queue as queues
import random
import struct
import sys
import warnings
import zlib

import pytest

LIMIT = 3 << 30  # bytes of address space, most of which libraries only reserve
DATA = {"mat": "matlab/tests/data/*.mat", "wav": "tests/data/*.wav", "nc": "tests/data/*.nc", "sav": "tests/data/*.sav",
        "arff": "arff/tests/data/*.arff", "dat": "tests/data/*.dat"}
# Four bytes that make sizes negative, zero or huge.
NUMBERS = [struct.pack(order + "I", n) for order in "<>" for n in (0, 1, 1 << 16, (1 << 31) - 1, 1 << 31, (1 << 32) - 1)]
BANNER = b"%%MatrixMarket matrix "


def read(kind, data, folder):
    """Reads ``data`` in all ways."""
    import sciers.io as so
    f = io.BytesIO(data)
    if kind == "mat":
        for options in {}, {"simplify_cells": True}:
            yield so.loadmat, f, options | {"spmatrix": False}
        yield so.whosmat, f, {}
    elif kind == "wav":
        yield so.wavfile.read, f, {}
    elif kind == "nc":
        yield lambda f: [v[...] for v in so.netcdf_file(f, maskandscale=True).variables.values()], f, {}
    elif kind == "sav":
        path = pathlib.Path(folder, "a.sav")
        path.write_bytes(data)
        yield so.readsav, path, {}
    elif kind == "dat":
        for dtype in "i4", "(3,)f8":
            yield so.FortranFile(io.BytesIO(data)).read_record, dtype, {}
    elif kind == "mtx":
        yield so.mmread, f, {"spmatrix": False}
        yield so.mminfo, f, {}
    else:
        yield {"arff": so.arff.loadarff, "hb": so.hb_read}[kind], io.StringIO(data.decode("latin1")), {}


def child(queue, cases, folder):
    if sys.platform == "linux":
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (LIMIT, LIMIT))
    warnings.simplefilter("ignore")
    for name, kind, data in cases:
        for f, x, options in read(kind, data, folder):
            queue.put(name)
            try:
                f(x, **options)
            except (ValueError, TypeError, OSError, OverflowError, MemoryError, RecursionError, NotImplementedError,
                    zlib.error) as e:
                assert not isinstance(e, UnboundLocalError | AttributeError)
            except Exception as e:  # noqa: BLE001
                assert type(e).__name__ in ("MatReadError", "ParseArffError"), (name, repr(e))
    queue.put(None)


def survive(cases, folder, seconds=20):
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    p = context.Process(target=child, args=(queue, cases, str(folder)))
    p.start()
    last = "nothing"
    try:
        # The first answer waits for the imports, the others only for one file each.
        while (name := queue.get(timeout=seconds)) is not None:
            last = name
    except queues.Empty:
        pytest.fail(f"no answer after {last}, exit code {p.exitcode}")
    finally:
        p.kill()
        p.join()


def files(kind):
    import scipy.io
    if kind == "mtx":
        return [BANNER + text for text in (
            b"coordinate real general\n%c\n3 4 3\n1 1 1.5\n3 2 -2e3\n2 4 nan\n", b"array complex hermitian\n2 2\n1 0\n2 1\n3 0\n",
            b"coordinate integer skew-symmetric\n3 3 1\n3 2 5\n", b"coordinate pattern symmetric\n3 3 2\n1 1\n3 2\n")]
    if kind == "hb":
        import scipy.sparse
        f = io.StringIO()
        scipy.io.hb_write(f, scipy.sparse.eye_array(9, format="csc"))
        return [f.getvalue().encode()]
    return [p.read_bytes()[:50_000] for p in sorted(pathlib.Path(scipy.io.__file__).parent.glob(DATA[kind]))]


@pytest.mark.parametrize("kind", [*DATA, "mtx", "hb"])
def test_truncated_and_changed(kind, tmp_path):
    rng, cases = random.Random(kind), []
    given = files(kind)
    for i in range(400):
        data = bytearray(given[i % len(given)])
        # Most of what decides about sizes is at the start.
        end = min(len(data), rng.choice([100, 1000, len(data)]))
        change = rng.choice(["cut", "bytes", "numbers", "numbers"])
        if change == "cut":
            del data[rng.randrange(end):]
        for _ in range(rng.randint(1, 4) if change != "cut" else 0):
            at = rng.randrange(end)
            if change == "bytes":
                data[at] = rng.randrange(256)
            else:
                data[at & ~3:(at & ~3) + 4] = rng.choice(NUMBERS)
        cases.append((f"{change} {i}", kind, bytes(data)))
    survive(cases, tmp_path)


def element(kind, data):
    return struct.pack("<II", kind, len(data)) + data + bytes(-len(data) % 8)


def matrix(kind, dims, *elements):
    return element(14, element(6, struct.pack("<II", kind, 0)) + element(5, struct.pack(f"<{len(dims)}i", *dims))
                   + element(1, b"") + b"".join(elements))


def packed(size, blocks):
    """A compressed variable of zeros of about ``size`` bytes."""
    z = zlib.compressobj()
    start = matrix(6, (1, 1))[8:] + struct.pack("<II", 9, size)
    data = z.compress(struct.pack("<II", 14, size + len(start)) + start)
    return element(15, data + b"".join(z.compress(bytes(1 << 24)) for _ in range(blocks)) + z.flush())


def test_matlab(tmp_path):
    start = b" " * 124 + b"\0\1IM"
    names = element(5, struct.pack("<i", 2)) + element(1, b"a\0")
    no_names = element(5, struct.pack("<i", 2)) + element(1, b"")
    cells = structs = matrix(6, (1, 1), element(9, bytes(8)))
    for _ in range(3000):
        cells, structs = matrix(1, (1, 1), cells), matrix(2, (1, 1), names, structs)
    most = (1 << 31) - 1
    cases = {"deep cells": cells, "deep structs": structs, "cells": matrix(1, (most, most)),
             "structs": matrix(2, (most, 9), names), "structs without fields": matrix(2, (most, 1), no_names),
             "many of them": matrix(1, (3000, 1), *[matrix(2, (1 << 20, 1), no_names)] * 3000),
             "characters": matrix(4, (most, 9), element(1, b"")), "numbers": matrix(6, (most, most), element(9, b"")),
             "no length of names": matrix(2, (1, 1), element(5, bytes(4)), element(1, b"abc")),
             "negative": matrix(1, (-1, -1)), "sparse": matrix(5, (most, most), *[element(5, b"")] * 3),
             "indices": matrix(5, (2, 1), element(5, struct.pack("<i", 1 << 30)), element(5, struct.pack("<2i", 0, 1)),
                               element(9, bytes(8))),
             "bomb": packed((1 << 32) - 64, 40), "no bytes": struct.pack("<II", 14, 0) * 9}
    cases = {name: start + data for name, data in cases.items()}
    cases["version 4"] = struct.pack("<5i", 0, most, most, 0, 2) + b"x\0"
    cases["version 4, name"] = struct.pack("<5i", 0, 1, 1, 0, most)
    cases["version 4, negative"] = struct.pack("<5i", 0, -1, 1, 0, -20) + bytes(30)
    cases["version 4, sparse"] = struct.pack("<5i", 2, 2, 3, 0, 2) + b"x\0" + struct.pack("<6d", 2e9, 1e300, 3, 9, 1, 2)
    survive([(name, "mat", data) for name, data in cases.items()], tmp_path, 60)


def test_other_binary_files(tmp_path):
    most = (1 << 31) - 1

    def wav(channels, align, bits, size, kind=1):
        return b"RIFF\xff\xff\xff\xffWAVEfmt " + struct.pack("<IHHIIHH", 16, kind, channels, 8, 8 * align, align, bits) + (
            b"data" + struct.pack("<I", size) + b"abcdefgh")

    cases = [(f"wav {x}", "wav", wav(*x)) for x in [
        (0, 1, 8, 4), (1, 0, 8, 4), (2, 1, 8, 4), (1, 65535, 8, 4), (3, 9, 24, 2 * most), (1, 3, 24, 0), (1, 4, 32, 2 * most, 3)]]
    cases.append(("wav, no end", "wav", wav(1, 1, 8, 0)[:44] + b"JUNK\0\0\0\0" * 100_000))
    cases.append(("wav, large", "wav", b"RF64\xff\xff\xff\xffWAVEds64" + struct.pack("<IQQ", 0, 1 << 63, 1 << 63)))

    def netcdf(records, length, *variable):
        return b"CDF\1" + struct.pack(">i", records) + struct.pack(">5i", 10, 1, 1, 0x61000000, length) + bytes(8) + (
            struct.pack(f">{len(variable)}i", *variable))

    variable = 11, 1, 1, 0x61000000, 1, 0, 0, 0, 6, 8, 0
    cases += [(f"netcdf {x}", "nc", netcdf(*x)) for x in [
        (most, 0, *variable), (-1, 0, *variable), (-2, 0, *variable), (0, most, *variable), (0, -1, *variable),
        (1, 0, 11, most), (1, 0, 11, 1, most), (1, 0, 11, 1, 1, 0x61000000, 1, 9), (1, 0, 11, 1, 1, 0x61000000, most)]]

    def integers(*values):
        return struct.pack(f">{len(values)}i", *values)

    def idl(body):
        return b"SR\0\4" + struct.pack(">iIIi", 2, 20 + len(body), 0, 0) + body + struct.pack(">iIIi", 6, 0, 0, 0)

    def shape(count):
        return integers(8, 0, 0, count, 1, 0, 0, 1, count)

    # Structures of structures without a single byte.
    nested = integers(9, 1) + b"S\0\0\0" + integers(0, 0, 0)
    for _ in range(20):
        nested = integers(9, 1) + b"S\0\0\0" + integers(0, 1, 0, 0, 8, 36, 1) + b"F\0\0\0" + shape(1024) + nested
    for name, count, tags in ("structures", most, integers(9, 1) + b"S\0\0\0" + integers(0, 0, 0)), ("nested", 1024, nested):
        cases.append((f"idl {name}", "sav", idl(integers(1) + b"A\0\0\0" + integers(8, 36) + shape(count) + tags + integers(7))))
    cases.append(("fortran", "dat", b"\xfc\xff\xff\xff"))
    survive(cases, tmp_path)


def test_text(tmp_path):
    texts = [b"coordinate real general\n9 9 9000000000000000000\n1 1 1\n", b"array real general\n4000000000 4000000000\n1\n",
             b"array real general\n4000000000 9000000000\n1\n", b"array real general\n0 9000000000000000000\n",
             b"array real skew-symmetric\n3000000000 3000000000\n1\n", b"coordinate real symmetric\n9 3 1\n9 1 1\n",
             b"coordinate real general\n" + b"%\n" * 10**6, b"coordinate real general\n" + b" " * 10**7]
    cases = [(f"matrix {i}", "mtx", BANNER + text) for i, text in enumerate(texts)]
    head = b"@relation a\n@attribute a real\n@data\n"
    cases += [("deep arff", "arff", b"@relation a\n" + b"@attribute x relational\n" * 5000),
              ("quotes", "arff", head + b"'a'b," * 10**5), ("open quotes", "arff", head + b"'\\" * 10**5),
              ("spaces", "arff", head + b"' " * 10**5)]
    numbers = b"%14d%14d%14d%14d" % (9, 10**13, 10**13, 10**13) + b"\n"
    cases.append(("harwell-boeing", "hb", b"t".ljust(80) + b"\n" + numbers + b"RUA".ljust(14) + b"%14d%14d%14d%14d\n" % (
        10**12, 10**12, 1, 0) + b"(1I2) (1I2) (1E3.1)\n" + b"1\n" * 10))
    survive(cases, tmp_path)
