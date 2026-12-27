# Progress

How much of SciPy 1.18.1 works on sciers, written by `python tests/scipy_suite.py --progress`.

- **Functions**: the public functions and classes of SciPy that sciers has, without those that SciPy deprecates. One that
  lacks some options counts.
- **Tests**: all of SciPy's own tests, and those that pass on sciers alone. A test that also calls a function that only
  SciPy has does not count. SciPy skips some tests itself, so not all of them can pass.

| module | functions | | tests | |
|---|---|---|---|---|
| cluster | 37 of 37 | 100% | 180 of 225 | 80% |
| constants | 7 of 7 | 100% | 13 of 16 | 81% |
| datasets | 5 of 5 | 100% | 0 of 0 | 0% |
| differentiate | 3 of 3 | 100% | 200 of 202 | 99% |
| fft | 41 of 41 | 100% | 5,112 of 5,811 | 88% |
| fftpack | 31 of 31 | 100% | 539 of 554 | 97% |
| integrate | 31 of 31 | 100% | 1,011 of 1,159 | 87% |
| interpolate | 53 of 53 | 100% | 1,332 of 1,580 | 84% |
| io | 22 of 22 | 100% | 637 of 711 | 90% |
| linalg | 105 of 105 | 100% | 9,625 of 11,605 | 83% |
| ndimage | 75 of 75 | 100% | 5,356 of 5,404 | 99% |
| optimize | 73 of 73 | 100% | 2,854 of 3,916 | 73% |
| signal | 157 of 157 | 100% | 15,308 of 15,907 | 96% |
| sparse | 112 of 112 | 100% | 12,837 of 22,320 | 58% |
| spatial | 44 of 44 | 100% | 1,688 of 1,781 | 95% |
| special | 356 of 356 | 100% | 5,705 of 8,941 | 64% |
| stats | 393 of 393 | 100% | 11,754 of 14,232 | 83% |
| **all** | 1545 of 1545 | 100% | 74,151 of 94,364 | 79% |
