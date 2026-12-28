# ruff: noqa: BLE001
"""The benchmark behind the README: sciers against SciPy over the public functions they share, saved as JSON.

    uv init --bare sciers-bench && cd sciers-bench
    uv add sciers scipy                                    the released wheel, in a project of its own
    uv run python ../sciers/bench/readme.py                three full runs, keeps the median one in bench/results.json
    uv run python ../sciers/bench/readme.py --runs 1 --quick    one run, fewer sizes and repeats, for a first look
    uv run python ../sciers/bench/readme.py --one-thread   sciers, numers and the BLAS of NumPy and SciPy on one thread each
    uv run python ../sciers/bench/readme.py --runs 1 fft linalg.solve    only cases whose name has one of these words
    python bench/charts.py                                 charts and bench/results.md from bench/results.json

What is timed is in bench/cases.py, with the list of what is not and why. Every number is a median of repeated
runs after a warm-up, sciers and SciPy taking turns on the same data: sciers gets ``numers.asarray`` of NumPy's
array, a view of the same memory, so neither gets a warm cache the other did not. Each result is first checked
against SciPy, on separate copies of the inputs; a case whose result differs, or that raises in sciers, is not
timed and is listed under "mismatches" instead. A speedup above 1 means sciers is faster; below 1, slower.

With --runs 3 each run is a fresh process, and the run whose geometric-mean speedup is the median of the three is
kept, so that one noisy run does not decide the numbers.
"""

import argparse
import importlib.metadata
import json
import math
import numbers
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import warnings

HERE = pathlib.Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--quick", action="store_true", help="three sizes, fewer repeats")
parser.add_argument("--one-thread", action="store_true", help="sciers, numers and the BLAS of NumPy and SciPy on one thread each")
parser.add_argument("--runs", type=int, default=3, help="full runs, each in a fresh process; the median one is kept")
parser.add_argument("--check", action="store_true", help="compare the results and time nothing")
parser.add_argument("--out", default=str(HERE / "results.json"))
parser.add_argument("only", nargs="*", help="run only cases whose name contains one of these words")
args = parser.parse_args()

if args.one_thread:  # before NumPy is imported, or the BLAS has already started its threads
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMERS_NUM_THREADS", "SCIERS_NUM_THREADS"):
        os.environ[var] = "1"

import numers
import numpy
import sciers
import scipy

sys.path.insert(0, str(HERE))
import cases

BUDGET = 0.15 if args.quick else 0.25  # seconds per measurement, both libraries together
MIN_SAMPLE = 0.002  # a sample loops a fast call until it takes this long, so the clock's resolution does not count
MIN_COUNT, MAX_COUNT = 5, 31
SLOW, SLOW_COUNT = 0.5, 3  # calls that take longer than this many seconds are sampled only so many times


# ---------------------------------------------------------------- checking a result against SciPy
class Opaque:
    """A result without numbers to compare, such as a tree: only its type is compared, and the case is listed as unchecked."""


# The numbers of result objects, by the attributes that both libraries have.
ATTRIBUTES = [("statistic", "pvalue"), ("t", "c", "k"), ("c", "x"), ("points", "simplices"), ("points", "vertices"), ("L", "U", "perm_r", "perm_c"), ("gain_matrix",), ("mean_direction", "mean_resultant_length"),
              ("relative_risk",), ("statistic",), ("standard_error",), ("support_points", "support_values"), ("n", "m", "maxes", "mins")]


def plain(v):
    """A result and its parts as NumPy arrays, strings, None, sparse arrays of SciPy and lists of these."""
    if v is None or isinstance(v, (str, bytes)):
        return v
    if isinstance(v, numers.Array):
        return numpy.asarray(v)
    if isinstance(v, numers.generic):  # a numers scalar: through a 0-d array, which carries its dtype
        return numpy.asarray(numers.asarray(v))
    if isinstance(v, (numpy.ndarray, numpy.generic, numbers.Number)):
        return numpy.asarray(v)
    if hasattr(v, "tocoo"):  # the order of the entries in a sparse array is free, and so are stored zeros
        v = v.tocoo()
        row_col = [numpy.asarray(c) for c in v.coords]
        out = scipy.sparse.coo_array((numpy.asarray(v.data), row_col), shape=tuple(v.shape))
        out = out.reshape(1, -1).tocsr() if len(out.shape) == 1 else out.tocsr()
        out.eliminate_zeros()
        return out
    if hasattr(v, "as_quat"):
        return numpy.asarray(v.as_quat())
    if isinstance(v, dict):
        return [plain(v[k]) for k in sorted(v, key=str)]
    if isinstance(v, (set, frozenset)):
        return [plain(x) for x in sorted(v)]
    if isinstance(v, slice):
        return numpy.asarray([v.start, v.stop])
    if all(hasattr(v, n) for n in ATTRIBUTES[0]):  # a test of stats: SciPy's class is a tuple for some, not for others
        return [plain(getattr(v, n)) for n in ATTRIBUTES[0]]
    if hasattr(v, "get_coeffs"):  # a smoothing spline
        return plain(v.get_coeffs())
    if isinstance(v, (list, tuple)):
        if v and all(isinstance(x, (numbers.Number, numpy.generic, numers.generic)) for x in v):
            return numpy.asarray([numpy.asarray(plain(x)).item() for x in v])
        return [plain(x) for x in v]
    for names in ATTRIBUTES:
        if all(hasattr(v, n) for n in names):
            return [plain(getattr(v, n)) for n in names]
    return Opaque()


def opaque(v):
    return isinstance(v, Opaque) or isinstance(v, list) and any(map(opaque, v))


def compare(x, y, rtol, atol, absolute=False):
    """None if sciers' ``y`` matches SciPy's ``x``, else why not. ``atol`` counts from the largest value of ``x``."""
    if isinstance(x, Opaque) or isinstance(y, Opaque):
        return None if type(x) is type(y) else "another kind of result"
    if isinstance(x, (bytes, str)) or x is None or y is None:
        return None if type(x) is type(y) and x == y else f"{x!r:.60} in SciPy, {y!r:.60} in sciers"
    if isinstance(x, list) or isinstance(y, list):
        if not (isinstance(x, list) and isinstance(y, list) and len(x) == len(y)):
            size = lambda v: f"{len(v)} parts" if isinstance(v, list) else f"an array of shape {v.shape}"
            return f"{size(x)} in SciPy, {size(y)} in sciers"
        for i, (p, q) in enumerate(zip(x, y)):
            if (why := compare(p, q, rtol, atol, absolute)) is not None:
                return f"part {i}: {why}"
        return None
    if x.shape != y.shape:
        return f"shape {x.shape} in SciPy, {y.shape} in sciers"
    if x.dtype != y.dtype:
        dtypes.append((str(x.dtype), str(y.dtype)))
        if (x.dtype.kind in "fc") != (y.dtype.kind in "fc") or x.dtype.kind == "O":
            return f"dtype {x.dtype} in SciPy, {y.dtype} in sciers"
    if scipy.sparse.issparse(x):
        d = abs(x - y) if x.dtype.kind != "b" else (x != y).astype(float)
        worst, scale = (d.max() if d.nnz else 0.0), (abs(x).max() if x.nnz else 0.0)
        return None if worst <= rtol * scale + atol else f"sparse values differ by up to {worst:.3g}, of {scale:.3g}"
    if x.dtype.kind in "fc":
        if absolute:
            x, y = numpy.abs(x), numpy.abs(y)
        finite = numpy.abs(x[numpy.isfinite(x)])
        ok = numpy.isclose(y, x, rtol=rtol, atol=atol * max(1.0, float(finite.max()) if finite.size else 0.0), equal_nan=True)
        if not ok.all():
            with numpy.errstate(all="ignore"):
                error = numpy.where(ok, 0, numpy.abs(x - y) / numpy.abs(x)).ravel()
            i = int(numpy.argmax(numpy.where(numpy.isnan(error), numpy.inf, error)))
            return f"{(~ok).sum()} of {ok.size} values differ, most at {i}: {x.ravel()[i].item()!r} vs {y.ravel()[i].item()!r}"
        return None
    if not numpy.array_equal(x, y):
        i = numpy.flatnonzero((x != y).ravel())[0]
        return f"{(x != y).sum()} of {x.size} values differ, first at {i}: {x.ravel()[i].item()!r} vs {y.ravel()[i].item()!r}"
    return None


TOLERANCES = {"close": (1e-9, 1e-12), "linalg": (1e-7, 1e-9), "iterative": (1e-5, 1e-6)}
dtypes = []  # differing dtypes that the last comparisons met


def check(c, x, y, values):
    x, y = plain(x), plain(y)
    if callable(c.check):  # a property of the result, or results put into one order: cases.CHECKS
        return c.check(x, y, values, compare)
    kind, _, absolute = c.check.partition(" ")
    return compare(x, y, *TOLERANCES[kind], absolute == "sign")


# ---------------------------------------------------------------- timing
def sample(f, loops):
    start = time.perf_counter()
    for _ in range(loops):
        f()
    return (time.perf_counter() - start) / loops


def measure(f_sp, f_sc):
    """Median seconds per call for SciPy and for sciers, with the quartiles."""
    single = max(sample(f_sp, 1), sample(f_sc, 1), 1e-7)  # warm-up: page faults, caches, lazy imports
    if single < 0.05:
        for _ in range(2):
            f_sp(), f_sc()
        single = max(sample(f_sp, 1), sample(f_sc, 1), 1e-7)
    loops = max(1, int(MIN_SAMPLE / single))
    count = SLOW_COUNT if single > SLOW else min(MAX_COUNT, max(MIN_COUNT, int(BUDGET / (2 * single * loops))))
    times = {"scipy": [], "sciers": []}
    for i in range(count):  # take turns, so drift in clock speed hits both
        order = [("scipy", f_sp), ("sciers", f_sc)] if i % 2 == 0 else [("sciers", f_sc), ("scipy", f_sp)]
        for name, f in order:
            times[name].append(sample(f, loops))
    out = {}
    for name, ts in times.items():
        q = statistics.quantiles(ts, n=4)
        out[name] = {"median": statistics.median(ts), "q1": q[0], "q3": q[2], "samples": len(ts), "loops": loops}
    return out


def machine():
    def cpu():
        try:
            return next(line.split(": ")[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
        except (OSError, StopIteration):
            return platform.processor() or platform.machine()

    def ram():
        try:
            kb = next(int(line.split()[1]) for line in pathlib.Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemTotal"))
            return f"{kb / 2**20:.0f} GiB"
        except (OSError, StopIteration):
            return None

    def simd():
        flags = pathlib.Path("/proc/cpuinfo").read_text() if os.path.exists("/proc/cpuinfo") else ""
        return "AVX-512" if " avx512f" in flags else "AVX2" if " avx2" in flags else "baseline"

    def build():
        """How sciers was installed: pip and uv leave direct_url.json for anything that is not from the index."""
        source = importlib.metadata.distribution("sciers").read_text("direct_url.json")
        return "the wheel from PyPI" if source is None else "a local build"

    blas = scipy.show_config("dicts")["Build Dependencies"]["blas"]
    return {
        "cpu": cpu(),
        "logical_cpus": os.cpu_count(),
        "simd": simd(),
        "ram": ram(),
        "os": platform.platform(),
        "virtual_machine": " hypervisor" in open("/proc/cpuinfo").read() if os.path.exists("/proc/cpuinfo") else None,
        "python": platform.python_version(),
        "scipy": scipy.__version__,
        "scipy_blas": f"{blas.get('name')} {blas.get('version')}",
        "blas_threads": "1" if args.one_thread else "default",
        "numpy": numpy.__version__,
        "sciers": importlib.metadata.version("sciers"),
        "sciers_threads": int(os.environ.get("SCIERS_NUM_THREADS") or os.environ.get("NUMERS_NUM_THREADS") or os.cpu_count() or 1),
        "numers": importlib.metadata.version("numers"),
        "build": build(),
        "load_before": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
        "date": time.strftime("%Y-%m-%d"),
    }


def wanted(name):
    return not args.only or any(w in name for w in args.only)


def sizes(c):
    if args.quick:
        return [n for n in c.sizes if n in (100, 10_000, 1_000_000)] or c.sizes[:1]
    return c.sizes


def one_run(out_path):
    warnings.simplefilter("ignore")
    numpy.seterr(all="ignore")
    numers.seterr(all="ignore")
    info = machine()
    print(", ".join(f"{k}: {v}" for k, v in info.items()), flush=True)
    print(f"sciers from {pathlib.Path(sciers.__file__).parent}", flush=True)
    cover = cases.coverage()
    results = {"machine": info, "results": [], "mismatches": [], "harness_errors": [], "dtypes": [], "unchecked": [],
               "aliases": cover["aliases"], "skipped": cover["skipped"], "not_covered": cover["missing"],
               "not_in_sciers": cover["not_in_sciers"], "matrices": [c.name for c in cases.CASES if c.matrix],
               "notes": {c.name: c.note for c in cases.CASES if c.note}}
    started = time.time()
    rows = {c.name: [] for c in cases.CASES if wanted(c.name)}
    for n in sorted({n for c in cases.CASES for n in c.sizes}):  # by size, as all cases of one size share their data
        for c in cases.CASES:
            if not wanted(c.name) or n not in sizes(c):
                continue
            row = {"case": c.name, "group": c.group, "size": n}

            def call(library, xp, values, c=c):
                s = cases.scope(library, xp, values, c.names)
                return eval(f"lambda: {c.name}", s)  # the text is that of bench/cases.py

            # the check, on separate copies, so that calls which write into their input are checked too
            values = cases.variables(n, c.names)
            try:
                expected = call("scipy", numpy, cases.variables(n, c.names))()
            except Exception as e:  # the case itself is wrong, or SciPy cannot do it: not about sciers
                results["harness_errors"].append({**row, "error": f"{type(e).__name__}: {str(e)[:200]}"})
                continue
            dtypes.clear()
            try:
                got = call("sciers", numers, cases.variables(n, c.names))()
                why = check(c, expected, got, values)
            except Exception as e:
                why = f"raises {type(e).__name__}: {str(e)[:200]}"
            except BaseException as e:  # a panic in Rust
                if isinstance(e, (KeyboardInterrupt, SystemExit)):
                    raise
                why = f"panics: {str(e)[:200]}"
            if dtypes:
                results["dtypes"].append({**row, "dtypes": sorted(set(dtypes))})
            if why is not None:
                results["mismatches"].append({**row, "why": why})
                print(f"{n:>9,} {c.name[:70]:70}  differs: {why[:150]}", flush=True)
                continue
            if opaque(plain(expected)):
                results["unchecked"].append(row)
            del expected, got
            if args.check:
                continue
            # the timing, on the same memory
            t = measure(call("scipy", numpy, values), call("sciers", numers, values))
            results["results"].append({**row, **t})
            print(f"{n:>9,} {c.name[:70]:70} {t['scipy']['median'] / t['sciers']['median']:7.2f}x", flush=True)
    order = {name: i for i, name in enumerate(rows)}
    for key in ("results", "mismatches"):
        results[key].sort(key=lambda r: (order[r["case"]], r["size"]))
    results["machine"]["seconds"] = round(time.time() - started)
    results["machine"]["load_after"] = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
    pathlib.Path(out_path).write_text(json.dumps(results, indent=0) + "\n")
    print(f"Saved to {out_path}: {len(results['results'])} timings, {len(results['mismatches'])} mismatches, "
          f"{len(results['harness_errors'])} harness errors.", flush=True)


def geomean(run):
    xs = [r["scipy"]["median"] / r["sciers"]["median"] for r in run["results"]]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def main():
    if args.runs <= 1:
        return one_run(args.out)
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(args.runs):
            path = pathlib.Path(tmp) / f"run{i}.json"
            command = [sys.executable, __file__, "--runs", "1", "--out", str(path)]
            command += ["--quick"] * args.quick + ["--one-thread"] * args.one_thread + args.only
            print(f"\n=== run {i + 1} of {args.runs} ===", flush=True)
            subprocess.run(command, check=True)
            runs.append(json.loads(path.read_text()))
    scores = [geomean(r) for r in runs]
    kept = sorted(range(len(runs)), key=scores.__getitem__)[len(runs) // 2]
    out = runs[kept]
    out["runs"] = [{"geomean_speedup": round(s, 4), "seconds": r["machine"]["seconds"], "kept": i == kept}
                   for i, (s, r) in enumerate(zip(scores, runs))]
    pathlib.Path(args.out).write_text(json.dumps(out, indent=0) + "\n")
    print(f"\nGeometric-mean speedups of the runs: {', '.join(f'{s:.3f}' for s in scores)}; kept run {kept + 1}.")
    print(f"Saved to {args.out}. Charts and tables: python bench/charts.py")


if __name__ == "__main__":
    sys.exit(main())
