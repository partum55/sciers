"""Runs SciPy's own tests with the functions of ``sciers`` in place of SciPy's, and shows what breaks.

Each module runs twice, as shipped (the baseline) and with the public functions that sciers has swapped in; only
tests that pass with SciPy and fail with sciers count. Those that need what sciers says is not implemented are counted
apart, and so are those that pass with the help of functions that sciers lacks and SciPy filled in. Failures
listed in scipy_suite_known.txt are known differences.

    python tests/scipy_suite.py [--write-known] [module ...]      e.g. linalg/test_basic optimize/test_zeros
    python tests/scipy_suite.py --progress                        all modules of SciPy, into PROGRESS.md

Needs pytest and pytest-timeout next to scipy.
"""

import collections
import concurrent.futures
import importlib
import inspect
import os
import pathlib
import pkgutil
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import scipy

MODULES = [
    "integrate/_ivp/test_ivp", "integrate/test_quadpack", "integrate/test_quadrature",
    "interpolate/test_bsplines", "interpolate/test_fitpack", "interpolate/test_fitpack2",
    "interpolate/test_interpolate", "interpolate/test_ndgriddata", "interpolate/test_polyint",
    "interpolate/test_rbfinterp", "interpolate/test_rgi",
    "linalg/test_basic", "linalg/test_batch", "linalg/test_cythonized_array_utils", "linalg/test_decomp",
    "linalg/test_decomp_cholesky", "linalg/test_decomp_cossin", "linalg/test_decomp_ldl", "linalg/test_decomp_lu",
    "linalg/test_decomp_polar", "linalg/test_decomp_update", "linalg/test_matfuncs", "linalg/test_matmul_toeplitz",
    "linalg/test_procrustes", "linalg/test_sketches", "linalg/test_solve_toeplitz", "linalg/test_solvers",
    "linalg/test_special_matrices", "optimize/test_lbfgsb_hessinv", "optimize/test_least_squares",
    "optimize/test_lsq_linear", "optimize/test_minpack", "optimize/test_nnls", "optimize/test_optimize",
    "optimize/test_regression", "optimize/test__root", "optimize/test_slsqp", "optimize/test_zeros",
    "special/test_basic", "special/test_bdtr", "special/test_boost_ufuncs",
    "special/test_boxcox", "special/test_cdflib", "special/test_data", "special/test_digamma", "special/test_erfinv",
    "special/test_gamma", "special/test_gammainc", "special/test_lambertw", "special/test_loggamma",
    "special/test_logit", "special/test_logsumexp", "special/test_ndtr", "special/test_ndtri_exp",
    "special/test_orthogonal", "special/test_orthogonal_eval", "special/test_pdtr", "special/test_sici",
    "special/test_specfun", "special/test_zeta",
]
HERE = pathlib.Path(__file__).parent
KNOWN = HERE / "scipy_suite_known.txt"


def new_modules():
    """Every test file of the modules below that sciers has something of, such as ``spatial/transform/test_slerp``."""
    root, found = pathlib.Path(scipy.__file__).parent, []
    for package, parts in {"fft": [], "ndimage": [], "signal": ["windows"], "spatial": ["distance", "transform"],
                           "cluster": ["hierarchy", "vq"], "sparse": ["linalg", "csgraph"]}.items():
        names = [package, *(f"{package}.{p}" for p in parts)]
        ours = [importlib.import_module(f"sciers.{n}") for n in names]
        if any(callable(getattr(m, key)) for m in ours for key in m.__all__):
            found += sorted(f"{f.parent.parent.relative_to(root).as_posix()}/{f.stem}"
                            for f in (root / package).rglob("tests/test_*.py"))
    return found


def split(first, second):
    """Three ``-k`` expressions that between them select every test exactly once."""
    return first, f"({second}) and not ({first})", f"not (({first}) or ({second}))"


# Files that hold the whole suite up, run as parts that go at the same time.
PARTS = {"interpolate/test_fitpack2": split("s_tols1", "s_tols2"), "signal/test_signaltools": split("Convolve", "Correlate"),
         "sparse/test_64bit": split("CSR", "CSC"), "sparse/test_base": split("CSR", "CSC")}


def run(module, swap, folder):
    """:func:`run_part` of a whole module."""
    if module not in PARTS:
        return run_part(module, swap, folder)
    with concurrent.futures.ThreadPoolExecutor() as pool:
        parts = [pool.submit(run_part, module, swap, folder, i, k) for i, k in enumerate(PARTS[module])]
        return {name: outcome for part in parts for name, outcome in part.result().items()}


def run_part(module, swap, folder, part=0, select=None):
    """The outcome of every test of a module: ``ok``, ``skip``, the message of its failure, or ``borrowed ...`` if it
    passes but calls functions that sciers does not have, or none of sciers at all.
    """
    package, _, name = module.rpartition("/")
    path = pathlib.Path(scipy.__file__).parent / package / "tests" / f"{name}.py"
    package = package.replace("/", ".")
    report = pathlib.Path(folder, f"{package}-{name}-{swap}-{part}.xml")
    plugin = ["-p", "scipy_suite_trace"] if swap else []
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(HERE), os.environ.get("PYTHONPATH", "")]),
               OPENBLAS_NUM_THREADS="1", SCIERS_NUM_THREADS="1", NUMERS_NUM_THREADS="1")
    done = subprocess.run([sys.executable, "-m", "pytest", *plugin, "-q", "--timeout=60", "--tb=line", "-p",
                           "no:cacheprovider", f"--junitxml={report}", "-o", "junit_family=xunit1", str(path), *(["-k", select] if select else [])],
                          check=False, cwd=folder, capture_output=True, text=True, env=env)
    if not report.exists():
        # pytest did not start, so a table without this module would look clean.
        raise RuntimeError(f"{module}: pytest left no report: {done.stdout[-500:]}{done.stderr[-500:]}")
    results = {}
    for case in ET.parse(report).iter("testcase"):
        bad = next((e for e in map(case.find, ("failure", "error")) if e is not None), None)
        group = case.get("classname").rpartition(".tests.")[2]
        outcome = "ok" if case.find("skipped") is None else "skip"
        calls = {p.get("name"): p.get("value") for p in case.iter("property")}
        if swap and outcome == "ok" and (calls.get("theirs") or calls.get("ours") != "True"):
            outcome = f"borrowed {calls.get('theirs')}"
        results[f"{package}.{group}::{case.get('name')}"] = (
            outcome if bad is None else (bad.get("message") or bad.text or "?"))
    return results


SUBMODULES = ["cluster.hierarchy", "cluster.vq", "sparse.linalg", "sparse.csgraph", "spatial.distance",
              "spatial.transform"]
HEAD = """# Progress

How much of SciPy {version} works on sciers, written by `python tests/scipy_suite.py --progress`.

- **Functions**: the public functions and classes of SciPy that sciers has, without those that SciPy deprecates. One that
  lacks some options counts.
- **Tests**: all of SciPy's own tests, and those that pass on sciers alone. A test that also calls a function that only
  SciPy has does not count. SciPy skips some tests itself, so not all of them can pass.

| module | functions | | tests | |
|---|---|---|---|---|
"""


def functions():
    """The public functions and classes of each module of SciPy, and how many of them sciers has."""
    modules = [m.name for m in pkgutil.iter_modules(scipy.__path__, "scipy.") if m.ispkg and "._" not in m.name]
    counts = {}
    for name in modules + ["scipy." + m for m in SUBMODULES]:
        theirs, package = importlib.import_module(name), name.split(".")[1]
        try:
            ours = importlib.import_module("sciers" + name.removeprefix("scipy")).__all__
        except ModuleNotFoundError:
            ours = ()
        total, done = counts.get(package, (0, 0))
        for key in set(getattr(theirs, "__all__", dir(theirs))):  # special lists some twice
            x = getattr(theirs, key, None)
            if key.startswith("_") or not callable(x) or (inspect.isclass(x) and issubclass(x, Exception)):
                continue
            # A deprecated argument is noted in the same way, but names the argument.
            notes = re.findall(r"^\.\. deprecated::.*\n(.*)", inspect.getdoc(x) or "", re.MULTILINE)
            if any("argument" not in note for note in notes):
                continue
            total, done = total + 1, done + (key in ours)
        counts[package] = total, done
    return counts


def progress():
    """Runs all of SciPy's tests of the modules that sciers has, counts the others, and writes PROGRESS.md."""
    root = pathlib.Path(scipy.__file__).parent
    listed = subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "--collect-only", "-q", "-p",
                             "no:cacheprovider", "--rootdir", str(root), str(root)],
                            check=False, cwd=root, capture_output=True, text=True).stdout
    tests = collections.Counter(line.split("/")[0] for line in listed.splitlines() if "::" in line)
    has = functions()
    files = [f.relative_to(root) for f in sorted(root.rglob("tests/test_*.py"))]
    files = [f for f in files if has.get(f.parts[0], (0, 0))[1]]
    passed = collections.Counter()
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        runs = {f: pool.submit(run, f"{f.parent.parent.as_posix()}/{f.stem}", True, folder) for f in files}
        for f, r in runs.items():
            passed[f.parts[0]] += sum(v == "ok" for v in r.result().values())
    rows = [(k, has[k][1], has[k][0], passed[k], tests[k]) for k in sorted(has) if has[k][0]]
    rows.sort(key=lambda r: -r[1] / r[2])
    rows.append(("**all**", *(sum(r[i] for r in rows) for i in range(1, 5))))
    text = HEAD.format(version=scipy.__version__) + "".join(
        f"| {k} | {a} of {b} | {a / b:.0%} | {c:,} of {d:,} | {c / max(d, 1):.0%} |\n" for k, a, b, c, d in rows)
    (HERE.parent / "PROGRESS.md").write_text(text)
    print(text)


def submit(pool, modules, folder):
    """Runs of every module without and with the swap, those of the largest files first, so that none of them is left to
    run alone at the end; and the seconds that each took.
    """
    seconds = {}

    def timed(m, swap):
        start = time.monotonic()
        result = run(m, swap, folder)
        seconds[m, swap] = time.monotonic() - start
        return result

    def size(m):
        package, _, name = m.rpartition("/")
        return (pathlib.Path(scipy.__file__).parent / package / "tests" / f"{name}.py").stat().st_size

    largest_first = sorted(modules, key=size, reverse=True)
    return {(m, swap): pool.submit(timed, m, swap) for m in largest_first for swap in (False, True)}, seconds


def main():
    args = sys.argv[1:]
    if "--progress" in args:
        return progress()
    write = "--write-known" in args
    modules = [a for a in args if not a.startswith("--")] or [*MODULES, *new_modules()]
    known = {line for line in KNOWN.read_text().splitlines() if line and not line.startswith("#")}
    table, broken, lacking = [], {}, collections.Counter()
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        runs, seconds = submit(pool, modules, folder)
        for m in modules:
            base, ours = runs[m, False].result(), runs[m, True].result()
            if len(base) == len(ours):
                # The same tests in the same order; names can hold numbers that differ in the last digit.
                ours = dict(zip(base, ours.values(), strict=True))
            passed = [k for k, v in base.items() if v == "ok"]
            bad = {k: ours.get(k, "did not run") for k in passed if ours.get(k) not in ("ok", "skip")}
            borrowed = {k: v for k, v in bad.items() if v.startswith("borrowed ")}
            lacking.update(name for v in borrowed.values() for name in v.split()[1:])
            missing = {k for k, v in bad.items() if "NotImplementedError" in v}
            fail = {k: v for k, v in bad.items() if k not in missing and k not in borrowed}
            broken |= fail
            table.append((m, len(passed), len(passed) - len(bad), len(borrowed), len(missing), len(fail)))
    new = {k: v for k, v in broken.items() if k not in known}
    for k, v in new.items():
        print(f"{k}\n    {' '.join(v.split())[:300]}")
    print("\n| module | SciPy passes | sciers passes | uses SciPy's functions | not implemented | broken |")
    print("|---|---|---|---|---|---|")
    for row in [*table, ("all", *(sum(r[i] for r in table) for i in range(1, 6)))]:
        print("| " + " | ".join(map(str, row)) + " |")
    print("Most often used from SciPy:", ", ".join(f"{k} ({n})" for k, n in lacking.most_common(12)))
    slowest = sorted(seconds, key=seconds.get, reverse=True)[:5]
    print("Slowest:", ", ".join(f"{m}{' with sciers' if swap else ''} {seconds[m, swap]:.0f}s" for m, swap in slowest))
    print(f"{len(broken) - len(new)} of the broken ones are known, {len(new)} are new.")
    if write:
        head = "# Tests of SciPy that fail with sciers, by known differences (see COMPATIBILITY.md).\n"
        KNOWN.write_text(head + "".join(f"{k}\n" for k in sorted(known | set(broken))))
    sys.exit(bool(new))


if __name__ == "__main__":
    main()
