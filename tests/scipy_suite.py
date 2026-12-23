"""Runs SciPy's own tests with the functions of ``sciers`` in place of SciPy's, and shows what breaks.

Each module runs twice, as shipped (the baseline) and with the public functions that sciers has swapped in; only
tests that pass with SciPy and fail with sciers count. Those that need what sciers says is not implemented are counted
apart, and so are those that pass with the help of functions that sciers lacks and SciPy filled in. Failures listed in scipy_suite_known.txt are known differences.

    python tests/scipy_suite.py [--write-known] [module ...]      e.g. linalg/test_basic optimize/test_zeros

Needs pytest and pytest-timeout next to scipy.
"""

import collections
import concurrent.futures
import os
import pathlib
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import scipy

MODULES = [
    "linalg/test_basic", "linalg/test_batch", "linalg/test_decomp", "linalg/test_decomp_cholesky",
    "linalg/test_decomp_lu", "linalg/test_matfuncs", "optimize/test_lbfgsb_hessinv", "optimize/test_least_squares",
    "optimize/test_lsq_linear", "optimize/test_minpack", "optimize/test_nnls", "optimize/test_optimize",
    "optimize/test_regression", "optimize/test__root", "optimize/test_slsqp", "optimize/test_zeros",
]
HERE = pathlib.Path(__file__).parent
KNOWN = HERE / "scipy_suite_known.txt"


def run(module, swap, folder):
    """The outcome of every test of a module: ``ok``, ``skip``, the message of its failure, or ``borrowed ...`` if it
    passes but calls functions that sciers does not have, or none of sciers at all.
    """
    package, name = module.split("/")
    path = pathlib.Path(scipy.__file__).parent / package / "tests" / f"{name}.py"
    report = pathlib.Path(folder, f"{package}-{name}-{swap}.xml")
    plugin = ["-p", "scipy_suite_trace"] if swap else []
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(HERE), os.environ.get("PYTHONPATH", "")]),
               OPENBLAS_NUM_THREADS="1", SCIERS_NUM_THREADS="1", NUMERS_NUM_THREADS="1")
    done = subprocess.run([sys.executable, "-m", "pytest", *plugin, "-q", "--timeout=60", "--tb=line", "-p",
                           "no:cacheprovider", f"--junitxml={report}", "-o", "junit_family=xunit1", str(path)],
                          check=False, cwd=folder, capture_output=True, text=True, env=env)
    if not report.exists():
        return {f"{module}::<collection>": f"pytest left no report: {done.stdout[-500:]}{done.stderr[-500:]}"}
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


def main():
    args = sys.argv[1:]
    write = "--write-known" in args
    modules = [a for a in args if not a.startswith("--")] or MODULES
    known = {line for line in KNOWN.read_text().splitlines() if line and not line.startswith("#")}
    table, broken, lacking = [], {}, collections.Counter()
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        runs = {(m, swap): pool.submit(run, m, swap, folder) for m in modules for swap in (False, True)}
        for m in modules:
            base, ours = runs[m, False].result(), runs[m, True].result()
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
    print(f"{len(broken) - len(new)} of the broken ones are known, {len(new)} are new.")
    if write:
        head = "# Tests of SciPy that fail with sciers, by known differences (see COMPATIBILITY.md).\n"
        KNOWN.write_text(head + "".join(f"{k}\n" for k in sorted(known | set(broken))))
    sys.exit(bool(new))


if __name__ == "__main__":
    main()
