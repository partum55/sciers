# Progress

How much of SciPy 1.18.1 works on sciers, written by `python tests/scipy_suite.py --progress`.

- **Functions**: the public functions and classes of SciPy that sciers has, without those that SciPy deprecates. One that
  lacks some options counts.
- **Tests**: all of SciPy's own tests, and those that pass on sciers alone. A test that also calls a function that only
  SciPy has does not count. SciPy skips some tests itself, so not all of them can pass.

| module | functions | | tests | |
|---|---|---|---|---|
| integrate | 20 of 31 | 65% | 336 of 1,159 | 29% |
| interpolate | 33 of 53 | 62% | 712 of 1,580 | 45% |
| optimize | 26 of 69 | 38% | 632 of 3,916 | 16% |
| special | 126 of 356 | 36% | 1,458 of 8,941 | 16% |
| linalg | 25 of 96 | 26% | 4,080 of 11,605 | 35% |
| cluster | 0 of 37 | 0% | 0 of 225 | 0% |
| constants | 0 of 7 | 0% | 0 of 16 | 0% |
| datasets | 0 of 5 | 0% | 0 of 0 | 0% |
| differentiate | 0 of 3 | 0% | 0 of 202 | 0% |
| fft | 0 of 41 | 0% | 0 of 5,811 | 0% |
| fftpack | 0 of 31 | 0% | 0 of 554 | 0% |
| io | 0 of 12 | 0% | 0 of 711 | 0% |
| ndimage | 0 of 75 | 0% | 0 of 5,404 | 0% |
| signal | 0 of 157 | 0% | 0 of 15,907 | 0% |
| sparse | 0 of 112 | 0% | 0 of 22,320 | 0% |
| spatial | 0 of 44 | 0% | 0 of 1,781 | 0% |
| stats | 0 of 300 | 0% | 0 of 14,232 | 0% |
| **all** | 230 of 1429 | 16% | 7,218 of 94,364 | 8% |
