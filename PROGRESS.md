# Progress

How much of SciPy 1.18.1 works on sciers, written by `python tests/scipy_suite.py --progress`.

- **Functions**: the public functions and classes of SciPy that sciers has, without those that SciPy deprecates. One that
  lacks some options counts.
- **Tests**: all of SciPy's own tests, and those that pass on sciers alone. A test that also calls a function that only
  SciPy has does not count. SciPy skips some tests itself, so not all of them can pass.

| module | functions | | tests | |
|---|---|---|---|---|
| differentiate | 3 of 3 | 100% | 200 of 202 | 99% |
| fft | 41 of 41 | 100% | 5,048 of 5,811 | 87% |
| ndimage | 75 of 75 | 100% | 5,356 of 5,404 | 99% |
| optimize | 73 of 73 | 100% | 2,823 of 3,916 | 72% |
| signal | 157 of 157 | 100% | 15,307 of 15,907 | 96% |
| sparse | 112 of 112 | 100% | 12,836 of 22,320 | 58% |
| special | 356 of 356 | 100% | 5,691 of 8,941 | 64% |
| stats | 393 of 393 | 100% | 11,740 of 14,232 | 82% |
| cluster | 36 of 37 | 97% | 179 of 225 | 80% |
| linalg | 92 of 96 | 96% | 6,776 of 11,605 | 58% |
| spatial | 36 of 44 | 82% | 1,424 of 1,781 | 80% |
| integrate | 23 of 31 | 74% | 631 of 1,159 | 54% |
| interpolate | 33 of 53 | 62% | 867 of 1,580 | 55% |
| constants | 0 of 7 | 0% | 0 of 16 | 0% |
| datasets | 0 of 5 | 0% | 0 of 0 | 0% |
| fftpack | 0 of 31 | 0% | 0 of 554 | 0% |
| io | 0 of 12 | 0% | 0 of 711 | 0% |
| **all** | 1430 of 1526 | 94% | 68,878 of 94,364 | 73% |
