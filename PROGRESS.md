# Progress

How much of SciPy 1.18.1 works on sciers, written by `python tests/scipy_suite.py --progress`.

- **Functions**: the public functions and classes of SciPy that sciers has, without those that SciPy deprecates. One that
  lacks some options counts.
- **Tests**: all of SciPy's own tests, and those that pass on sciers alone. A test that also calls a function that only
  SciPy has does not count. SciPy skips some tests itself, so not all of them can pass.

| module | functions | | tests | |
|---|---|---|---|---|
| fft | 41 of 41 | 100% | 5,048 of 5,811 | 87% |
| ndimage | 75 of 75 | 100% | 5,356 of 5,404 | 99% |
| optimize | 69 of 69 | 100% | 2,255 of 3,916 | 58% |
| signal | 157 of 157 | 100% | 15,275 of 15,907 | 96% |
| sparse | 112 of 112 | 100% | 12,836 of 22,320 | 58% |
| special | 356 of 356 | 100% | 5,343 of 8,941 | 60% |
| cluster | 36 of 37 | 97% | 179 of 225 | 80% |
| linalg | 92 of 96 | 96% | 6,581 of 11,605 | 57% |
| spatial | 36 of 44 | 82% | 1,423 of 1,781 | 80% |
| integrate | 20 of 31 | 65% | 340 of 1,159 | 29% |
| interpolate | 33 of 53 | 62% | 732 of 1,580 | 46% |
| constants | 0 of 7 | 0% | 0 of 16 | 0% |
| datasets | 0 of 5 | 0% | 0 of 0 | 0% |
| differentiate | 0 of 3 | 0% | 0 of 202 | 0% |
| fftpack | 0 of 31 | 0% | 0 of 554 | 0% |
| io | 0 of 12 | 0% | 0 of 711 | 0% |
| stats | 0 of 300 | 0% | 0 of 14,232 | 0% |
| **all** | 1027 of 1429 | 72% | 55,368 of 94,364 | 59% |
