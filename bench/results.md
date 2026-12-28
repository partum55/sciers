# sciers against SciPy

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 threads (both on all of them, virtual machine) · Python 3.13.18 · SciPy 1.18.1 · sciers 0.5.2 · 2026-12-28, 16 GiB RAM, Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39. sciers is the wheel from PyPI, on numers 2.3.0; SciPy has scipy-openblas 0.3.31.dev, on NumPy 2.5.5.

3 full runs, each in a fresh process; the one whose geometric-mean speedup is the median was kept. Geometric means: 1.386, 1.426, 1.416 (kept).

Each cell is SciPy's median time divided by sciers' on the same data; above 1× sciers is faster. Each result was checked against SciPy before it was timed. Numbers are float64 and complex128. The variables of the calls:

- `x` is normal, `y` in [0.1, 10), `u` in (0, 1), `v` in (-1, 1), `w` in [1.1, 5), `s` sorted, `q` points between those of `s` in no order, `k` integers from 0 to 20, `z` complex, each with n elements; `xx` is `x`, but of at least 300.
- `A` is a square matrix with n elements, `S` a positive definite one, `L` a lower triangle, `I` an image of normal noise, `Z` complex, `D` mostly zeros, `M` a mask, `LB` labels, `T` a tall matrix; `b`, `c`, `t` are vectors that fit them, `r` the number of rows and `g` a grid of it.
- `P`, `Q` and `P4` are n numbers as points in 3, 2 and 4 dimensions. `C` and `G` are sparse arrays of n rows with 3n entries, `K` a tridiagonal one.
- `ba` and `sos` are a Butterworth filter of order 4, `x0` a point in 4 dimensions, `xp` is `numpy` or `numers`. bench/scipy_speed.py makes all of these.

## By module and size

Geometric means. "One size" is for calls whose work does not grow with the array, such as a filter design.

| module | one size | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 | all | timings | sciers faster |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `special` | 0.86× | 0.88× | 1.13× | 0.99× | 2.1× | 2.8× | 1.38× | 1,453 | 889 |
| `linalg` | 40× | 2.0× | 1.18× | 1.22× | 0.83× | 0.74× | 1.19× | 478 | 262 |
| `linalg.blas` | 0.11× | 0.18× | 0.27× | 0.56× | 0.44× | 0.38× | 0.34× | 166 | 21 |
| `linalg.lapack` | 0.04× | 0.45× | 0.69× | 0.93× | 0.91× | 0.77× | 0.68× | 155 | 37 |
| `stats` | 1.85× | 3.8× | 1.91× | 1.15× | 1.28× | 1.61× | 1.84× | 1,761 | 1,267 |
| `signal` | 5.2× | 4.1× | 2.4× | 1.55× | 1.44× | 1.54× | 2.3× | 518 | 406 |
| `ndimage` | 1.93× | 1.10× | 1.07× | 1.02× | 1.10× | 1.08× | 1.08× | 445 | 250 |
| `interpolate` |  | 1.62× | 1.70× | 1.80× | 2.1× | 1.18× | 1.68× | 237 | 162 |
| `integrate` | 2.0× | 8.7× | 6.0× | 2.9× | 2.2× | 2.1× | 3.2× | 68 | 59 |
| `optimize` | 3.9× | 1.55× | 1.38× | 1.12× | 1.09× | 1.15× | 1.93× | 140 | 99 |
| `spatial` | 4.2× | 2.2× | 1.84× | 1.94× | 2.1× | 1.63× | 1.99× | 105 | 81 |
| `spatial.distance` | 0.44× | 0.95× | 0.94× | 1.18× | 1.38× | 2.3× | 1.17× | 166 | 83 |
| `cluster` |  | 3.8× | 1.39× | 1.25× | 1.24× | 1.13× | 1.91× | 68 | 61 |
| `sparse` |  | 0.78× | 0.81× | 0.93× | 1.08× | 1.11× | 0.92× | 288 | 90 |
| `sparse.linalg` |  | 4.0× | 2.1× | 1.12× | 1.01× | 0.88× | 1.64× | 138 | 92 |
| `sparse.csgraph` |  | 1.40× | 1.72× | 1.79× | 0.98× | 0.94× | 1.40× | 81 | 49 |
| `fft` | 4.0× | 1.29× | 0.85× | 0.64× | 0.88× | 0.93× | 0.90× | 191 | 90 |
| `fftpack` |  | 0.97× | 0.71× | 0.58× | 0.73× | 0.82× | 0.75× | 130 | 29 |
| `constants` | 1.00× | 0.94× | 0.96× | 0.85× | 0.96× | 2.6× | 1.11× | 19 | 7 |
| `differentiate` | 3.2× | 1.92× | 1.20× | 0.67× | 0.60× | 0.74× | 1.09× | 12 | 6 |
| **all** | 2.7× | 1.74× | 1.35× | 1.10× | 1.32× | 1.47× | 1.42× | 6,619 | 4,040 |

## special

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `special.erf(x)` | 0.48× | 0.58× | 0.52× | 1.38× | 2.9× |
| `special.erfc(x)` | 0.47× | 0.61× | 0.51× | 1.42× | 2.7× |
| `special.erfcx(x)` | 0.43× | 0.96× | 0.51× | 1.93× | 3.6× |
| `special.erfi(x)` | 0.49× | 1.28× | 0.55× | 2.4× | 6.0× |
| `special.dawsn(x)` | 0.50× | 2.2× | 1.96× | 5.2× | 8.2× |
| `special.ndtr(x)` | 0.39× | 0.47× | 0.32× | 1.34× | 2.4× |
| `special.log_ndtr(x)` | 0.49× | 0.57× | 0.48× | 1.80× | 2.7× |
| `special.expit(x)` | 0.58× | 0.53× | 0.15× | 0.90× | 1.70× |
| `special.log_expit(x)` | 0.74× | 1.12× | 0.45× | 1.86× | 3.7× |
| `special.gamma(x)` | 0.51× | 0.64× | 0.77× | 1.65× | 2.1× |
| `special.gammaln(x)` | 0.59× | 0.80× | 0.53× | 1.21× | 2.3× |
| `special.loggamma(x)` | 0.69× | 1.09× | 0.73× | 1.81× | 3.2× |
| `special.rgamma(x)` | 0.81× | 1.16× | 0.88× | 1.83× | 2.7× |
| `special.digamma(x)` | 12× | 15× | 8.0× | 22× | 38× |
| `special.psi(x)` | 12× | 16× | 7.7× | 20× | 35× |
| `special.zetac(x)` | 1.77× | 0.81× | 1.19× | 3.7× | 6.0× |
| `special.j0(x)` | 0.58× | 0.94× | 0.42× | 2.3× | 3.1× |
| `special.j1(x)` | 0.53× | 0.85× | 0.66× | 2.2× | 4.2× |
| `special.y0(y)` | 0.66× | 0.81× | 0.74× | 1.73× | 2.7× |
| `special.y1(y)` | 0.63× | 0.78× | 0.70× | 1.81× | 3.1× |
| `special.i0(x)` | 2.4× | 4.4× | 2.8× | 8.9× | 14× |
| `special.i1(x)` | 2.3× | 4.0× | 2.9× | 7.6× | 13× |
| `special.i0e(x)` | 1.67× | 2.4× | 0.84× | 3.6× | 8.7× |
| `special.i1e(x)` | 1.61× | 2.4× | 0.86× | 3.2× | 5.8× |
| `special.k0(y)` | 1.55× | 2.2× | 0.93× | 4.0× | 8.2× |
| `special.k1(y)` | 1.55× | 2.3× | 0.89× | 4.3× | 7.9× |
| `special.k0e(y)` | 1.65× | 2.5× | 1.68× | 5.0× | 9.1× |
| `special.k1e(y)` | 1.64× | 2.8× | 1.73× | 5.3× | 8.3× |
| `special.erfinv(v)` | 0.60× | 0.78× | 0.88× | 2.7× | 4.1× |
| `special.erfcinv(u)` | 0.63× | 0.91× | 0.60× | 1.79× | 2.5× |
| `special.ndtri(u)` | 0.60× | 0.72× | 0.53× | 1.58× | 2.7× |
| `special.logit(u)` | 0.67× | 0.98× | 0.31× | 1.58× | 3.2× |
| `special.entr(x)` | 0.55× | 0.87× | 0.28× | 1.53× | 2.9× |
| `special.exprel(x)` | 0.61× | 0.94× | 0.41× | 1.57× | 3.5× |
| `special.ellipk(u)` | 0.36× | 0.36× | 0.52× | 1.01× | 1.15× |
| `special.ellipe(u)` | 0.32× | 0.33× | 0.48× | 0.86× | 0.99× |
| `special.ellipkm1(u)` | 0.35× | 0.35× | 0.52× | 1.03× | 1.07× |
| `special.exp1(y)` | 1.13× | 1.25× | 2.2× | 3.5× | 3.7× |
| `special.expi(x)` | 1.29× | 1.16× | 2.6× | 3.8× | 4.6× |
| `special.cbrt(x)` | 0.67× | 0.86× | 0.49× | 3.0× | 6.0× |
| `special.exp2(x)` | 1.35× | 3.0× | 1.19× | 6.6× | 6.6× |
| `special.exp10(x)` | 0.95× | 1.36× | 0.52× | 2.4× | 4.6× |
| `special.expm1(x)` | 0.57× | 0.82× | 0.43× | 1.69× | 3.1× |
| `special.log1p(y)` | 0.52× | 0.66× | 0.16× | 0.71× | 1.43× |
| `special.cosm1(x)` | 0.64× | 0.96× | 0.49× | 2.3× | 4.2× |
| `special.sindg(x)` | 0.73× | 0.84× | 0.46× | 1.62× | 3.0× |
| `special.cosdg(x)` | 0.85× | 1.06× | 0.37× | 1.49× | 2.6× |
| `special.tandg(x)` | 0.60× | 0.88× | 0.48× | 2.1× | 5.0× |
| `special.cotdg(x)` | 0.86× | 1.18× | 0.67× | 2.3× | 4.9× |
| `special.round(x)` | 0.47× | 0.68× | 0.74× | 2.2× | 3.5× |
| `special.softplus(x)` | 0.95× | 0.86× | 1.09× | 1.08× | 3.2× |
| `special.kolmogorov(u)` | 0.66× | 0.22× | 0.27× | 1.19× | 2.3× |
| `special.kolmogi(u)` | 0.39× | 0.69× | 0.15× | 1.13× | 1.46× |
| `special.spence(y)` | 0.79× | 0.96× | 0.31× | 1.20× | 2.8× |
| `special.sici(x)` | 0.55× | 0.64× | 0.46× | 1.26× | 1.61× |
| `special.shichi(x)` | 1.03× | 0.55× | 1.98× | 3.4× | 4.0× |
| `special.fresnel(x)` | 0.79× | 0.88× | 1.11× | 2.1× | 2.4× |
| `special.ber(y)` | 7.7× | 3.8× | 13× | 28× | 29× |
| `special.bei(y)` | 7.9× | 8.0× | 14× | 27× | 28× |
| `special.ker(y)` | 0.71× | 1.48× | 1.64× | 2.5× | 3.0× |
| `special.kei(y)` | 0.71× | 1.58× | 1.70× | 2.9× | 3.2× |
| `special.berp(y)` | 7.9× | 3.2× | 14× | 28× | 29× |
| `special.beip(y)` | 7.9× | 8.6× | 13× | 27× | 34× |
| `special.kerp(y)` | 0.71× | 1.50× | 1.71× | 2.7× | 3.5× |
| `special.keip(y)` | 0.69× | 1.61× | 1.71× | 2.4× | 3.6× |
| `special.airy(x)` | 2.4× | 3.7× | 1.83× | 5.6× | 7.9× |
| `special.airye(x)` | 19× | 24× | 10.0× | 31× | 32× |
| `special.wofz(x)` | 0.91× | 1.21× | 0.99× | 2.6× | 5.3× |
| `special.itj0y0(y)` | 0.37× | 0.79× | 0.74× | 1.46× | 1.82× |
| `special.it2j0y0(y)` | 0.44× | 0.76× | 0.69× | 1.40× | 1.41× |
| `special.iti0k0(y)` | 0.64× | 1.22× | 0.43× | 2.00× | 3.1× |
| `special.it2i0k0(y)` | 0.08× | 0.29× | 0.26× | 0.41× | 0.36× |
| `special.itstruve0(y)` | 0.12× | 0.33× | 0.13× | 0.51× | 0.81× |
| `special.it2struve0(y)` | 0.35× | 0.67× | 0.24× | 0.92× | 1.41× |
| `special.itmodstruve0(y)` | 0.98× | 1.27× | 3.0× | 5.5× | 6.0× |
| `special.wrightomega(x)` | 0.50× | 0.42× | 0.41× | 1.42× | 2.0× |
| `special.gammasgn(x)` | 0.43× | 0.51× | 0.57× | 1.82× | 2.8× |
| `special.zeta(w)` | 1.27× | 2.0× | 1.62× | 4.6× | 7.3× |
| `special.factorial(k)` | 3.0× | 1.71× | 1.18× | 2.6× | 3.3× |
| `special.ndtri_exp(-y)` | 0.33× | 0.33× | 0.26× | 0.71× | 1.13× |
| `special.modfresnelp(y)` | 1.98× | 1.51× | 1.78× | 3.9× | 3.9× |
| `special.modfresnelm(y)` | 2.2× | 1.55× | 1.99× | 4.5× | 4.9× |
| `special.sinc(x)` | 2.8× | 1.51× | 1.11× | 1.12× | 4.2× |
| `special.diric(x,7)` | 11× | 2.9× | 0.95× | 3.7× | 9.2× |
| `special.lambertw(y)` | 0.93× | 0.99× | 1.01× | 0.99× | 0.99× |
| `special.beta(y, w)` | 0.57× | 0.74× | 1.05× | 2.3× | 2.4× |
| `special.betaln(y, w)` | 0.54× | 0.28× | 0.97× | 1.94× | 2.5× |
| `special.poch(y, w)` | 0.89× | 1.18× | 1.43× | 3.7× | 4.7× |
| `special.gammainc(y, w)` | 0.51× | 0.57× | 1.04× | 1.82× | 2.5× |
| `special.gammaincc(y, w)` | 0.52× | 0.58× | 1.09× | 1.98× | 2.3× |
| `special.zeta(y, w)` | 0.91× | 0.96× | 0.60× | 1.76× | 4.1× |
| `special.binom(y, w)` | 0.53× | 0.40× | 1.07× | 2.2× | 2.5× |
| `special.chdtr(y, w)` | 0.66× | 0.78× | 1.31× | 2.1× | 2.7× |
| `special.chdtrc(y, w)` | 0.87× | 1.46× | 2.6× | 4.1× | 5.4× |
| `special.stdtr(y, w)` | 0.97× | 1.02× | 1.42× | 2.7× | 3.5× |
| `special.xlogy(y, w)` | 0.47× | 0.69× | 0.17× | 1.00× | 2.3× |
| `special.xlog1py(y, w)` | 0.41× | 0.44× | 0.19× | 0.66× | 1.42× |
| `special.rel_entr(y, w)` | 0.52× | 0.80× | 0.54× | 1.52× | 3.3× |
| `special.kl_div(y, w)` | 0.50× | 0.77× | 0.23× | 1.00× | 2.9× |
| `special.boxcox(y, w)` | 0.84× | 1.13× | 0.48× | 1.81× | 3.9× |
| `special.huber(y, w)` | 0.33× | 0.42× | 0.31× | 1.66× | 2.3× |
| `special.agm(y, w)` | 0.65× | 0.72× | 0.91× | 1.77× | 2.0× |
| `special.pseudo_huber(y, w)` | 0.66× | 0.82× | 0.49× | 1.72× | 3.4× |
| `special.hyp0f1(y, w)` | 2.0× | 2.4× | 1.01× | 4.2× | 7.4× |
| `special.pdtrc(y, w)` | 0.72× | 0.47× | 0.99× | 2.3× | 3.0× |
| `special.elliprc(y, w)` | 1.64× | 2.1× | 2.7× | 4.8× | 5.2× |
| `special.gammaincinv(y, u)` | 0.61× | 1.25× | 0.76× | 1.84× | 2.3× |
| `special.gammainccinv(y, u)` | 0.81× | 1.71× | 0.97× | 2.8× | 3.1× |
| `special.chdtri(y, u)` | 0.80× | 1.96× | 1.24× | 3.3× | 6.3× |
| `special.stdtrit(y, u)` | 0.47× | 1.00× | 0.68× | 1.26× | 1.93× |
| `special.pdtri(y, u)` | 1.46× | 2.5× | 1.27× | 3.6× | 5.0× |
| `special.inv_boxcox(y, u)` | 0.63× | 0.87× | 0.38× | 1.32× | 3.2× |
| `special.boxcox1p(y, u)` | 0.68× | 0.95× | 0.65× | 1.87× | 3.6× |
| `special.inv_boxcox1p(y, u)` | 0.71× | 0.88× | 0.50× | 1.93× | 3.1× |
| `special.powm1(y, u)` | 0.63× | 0.79× | 0.40× | 1.40× | 2.6× |
| `special.owens_t(y, u)` | 0.41× | 0.51× | 0.12× | 0.89× | 1.68× |
| `special.ellipkinc(y, u)` | 1.34× | 1.04× | 2.8× | 5.7× | 6.7× |
| `special.ellipeinc(y, u)` | 1.05× | 1.27× | 2.3× | 3.8× | 4.8× |
| `special.struve(y, u)` | 3.1× | 6.8× | 1.69× | 6.4× |  |
| `special.modstruve(y, u)` | 3.1× | 6.2× | 1.72× | 6.6× | 13× |
| `special.expn(k, u)` | 0.84× | 0.64× | 1.47× | 2.5× | 3.3× |
| `special.eval_legendre(k, u)` | 0.40× | 0.40× | 0.81× | 1.15× | 1.24× |
| `special.eval_chebyt(k, u)` | 0.31× | 0.35× | 0.66× | 1.33× | 1.58× |
| `special.eval_chebyu(k, u)` | 0.29× | 0.34× | 0.72× | 1.39× | 1.50× |
| `special.eval_chebyc(k, u)` | 0.30× | 0.38× | 0.66× | 1.27× | 1.33× |
| `special.eval_chebys(k, u)` | 0.29× | 0.40× | 0.70× | 1.24× | 1.36× |
| `special.eval_sh_legendre(k, u)` | 0.39× | 0.41× | 0.81× | 1.12× | 1.40× |
| `special.eval_sh_chebyt(k, u)` | 0.30× | 0.40× | 0.67× | 1.29× | 1.34× |
| `special.eval_hermite(k, u)` | 0.65× | 1.01× | 1.10× | 2.2× | 2.7× |
| `special.eval_hermitenorm(k, u)` | 0.35× | 0.45× | 0.70× | 1.28× | 1.66× |
| `special.eval_laguerre(k, u)` | 0.64× | 0.84× | 1.02× | 2.1× | 1.91× |
| `special.polygamma(k, u)` | 1.18× | 1.03× | 0.74× | 2.1× | 3.5× |
| `special.smirnov(k, u)` | 6.0× | 5.3× | 5.4× | 13× | 25× |
| `special.pbdv(k, u)` | 0.88× | 1.17× | 0.94× | 1.56× | 1.69× |
| `special.spherical_jn(k, y)` | 0.85× | 0.95× | 1.35× | 1.66× | 1.80× |
| `special.spherical_yn(k, y)` | 2.9× | 0.56× | 0.99× | 1.92× | 2.6× |
| `special.spherical_in(k, y)` | 0.99× | 0.71× | 0.75× | 1.34× | 1.59× |
| `special.spherical_kn(k, y)` | 1.02× | 0.75× | 0.73× | 1.30× | 1.68× |
| `special.pdtr(k, y)` | 0.57× | 0.48× | 0.97× | 2.1× | 2.3× |
| `special.jv(w, y)` | 1.04× | 1.86× | 2.5× | 4.0× | 4.5× |
| `special.yv(w, y)` | 2.5× | 3.8× | 6.0× | 9.2× | 9.6× |
| `special.iv(w, y)` | 1.19× | 1.34× | 1.82× | 3.3× | 4.3× |
| `special.ive(w, y)` | 1.21× | 1.43× | 1.76× | 2.8× | 4.2× |
| `special.kv(w, y)` | 1.28× | 1.46× | 1.83× | 3.5× | 4.5× |
| `special.kve(w, y)` | 1.25× | 1.51× | 1.79× | 3.5× | 4.7× |
| `special.jve(w, y)` | 1.18× | 1.83× | 1.82× | 3.6× | 4.4× |
| `special.yve(w, y)` | 1.21× | 2.5× | 2.2× | 4.1× | 4.6× |
| `special.hankel1(w, y)` | 1.22× | 2.1× | 2.1× | 3.6× | 4.4× |
| `special.hankel2(w, y)` | 1.21× | 1.90× | 2.1× | 3.7× | 4.1× |
| `special.jvp(w, y)` | 0.95× | 1.99× | 2.4× | 3.7× | 4.5× |
| `special.betainc(y, w, u)` | 1.96× | 1.71× | 2.8× | 4.5× | 5.7× |
| `special.betaincc(y, w, u)` | 21× | 10× | 23× | 44× | 65× |
| `special.betaincinv(y, w, u)` | 0.50× | 1.68× | 1.22× | 1.87× | 2.9× |
| `special.betainccinv(y, w, u)` | 0.54× | 1.66× | 1.23× | 2.4× | 2.8× |
| `special.fdtr(y, w, u)` | 1.57× | 1.66× | 2.2× | 4.6× | 5.6× |
| `special.fdtrc(y, w, u)` | 1.55× | 1.64× | 2.2× | 3.6× | 5.4× |
| `special.fdtri(y, w, u)` | 0.55× | 1.54× | 1.10× | 2.1× | 2.4× |
| `special.hyp1f1(y, w, u)` | 0.35× | 0.49× | 0.19× | 0.92× | 1.48× |
| `special.hyperu(y, w, u)` | 0.10× | 0.46× | 0.05× | 0.40× | 0.53× |
| `special.voigt_profile(y, w, u)` | 0.89× | 0.77× | 0.96× | 2.7× | 4.2× |
| `special.gdtr(y, w, u)` | 0.47× | 0.58× | 1.09× | 1.95× | 2.6× |
| `special.gdtrc(y, w, u)` | 0.47× | 0.58× | 1.05× | 1.94× | 2.6× |
| `special.btdtria(y, w, u)` | 1.03× | 1.25× | 1.07× | 2.3× | 3.0× |
| `special.btdtrib(y, w, u)` | 0.51× | 1.02× | 0.61× | 2.2× | 3.7× |
| `special.chndtr(y, w, u)` | 0.82× | 1.34× | 1.18× | 2.5× | 3.2× |
| `special.nctdtr(y, w, u)` | 0.95× | 2.2× | 1.05× | 2.7× | 3.8× |
| `special.elliprd(y, w, u)` | 2.2× | 1.18× | 4.2× | 8.6× | 9.5× |
| `special.elliprf(y, w, u)` | 2.6× | 3.1× | 5.4× | 8.9× | 11× |
| `special.elliprg(y, w, u)` | 4.0× | 3.1× | 9.2× | 15× | 14× |
| `special.eval_gegenbauer(y, w, u)` | 0.65× | 1.44× | 0.37× | 1.85× | 3.0× |
| `special.eval_genlaguerre(y, w, u)` | 0.28× | 0.46× | 0.20× | 0.94× | 1.51× |
| `special.wright_bessel(y, w, u)` | 1.34× | 1.54× | 0.83× | 3.5× | 5.0× |
| `special.gdtria(y, w, u)` | 4.0× | 1.35× | 2.6× | 6.0× | 10× |
| `special.gdtrib(y, w, u)` | 0.49× | 0.91× | 0.62× | 2.4× | 3.7× |
| `special.gdtrix(y, w, u)` | 0.61× | 1.21× | 0.73× | 1.88× | 2.6× |
| `special.jv(0, y)` | 11× | 15× | 8.1× | 26× | 38× |
| `special.jv(2.5, y)` | 1.02× | 1.85× | 2.6× | 3.7× | 3.8× |
| `special.jn(3, y)` | 2.5× | 2.8× | 5.3× | 8.9× | 12× |
| `special.yn(3, y)` | 0.56× | 0.50× | 0.75× | 1.91× | 2.4× |
| `special.kn(3, y)` | 5.7× | 8.4× | 6.6× | 21× | 36× |
| `special.bdtr(k, 40, u)` | 0.75× | 0.88× | 1.16× | 2.3× | 3.0× |
| `special.bdtrc(k, 40, u)` | 0.73× | 0.84× | 1.13× | 2.2× | 2.9× |
| `special.bdtri(k, 40, u)` | 0.60× | 1.35× | 0.90× | 1.76× | 2.3× |
| `special.nbdtr(k, 5, u)` | 0.53× | 0.62× | 1.13× | 1.84× | 2.4× |
| `special.nbdtrc(k, 5, u)` | 0.53× | 0.60× | 1.09× | 1.86× | 2.3× |
| `special.hyp2f1(y, w, y + 1.5, u)` | 0.32× | 0.88× | 0.21× | 0.80× | 1.44× |
| `special.hyp2f1(0.5, 1.5, 2.5, v)` | 0.46× | 0.62× | 0.17× | 0.70× | 1.45× |
| `special.elliprj(y, w, u, y)` | 1.56× | 1.39× | 3.6× | 6.2× | 6.8× |
| `special.ellipj(x, u)` | 0.90× | 1.15× | 0.86× | 2.4× | 3.2× |
| `special.eval_jacobi(k, w, y, u)` | 0.57× | 0.44× | 1.03× | 2.1× | 2.3× |
| `special.ncfdtr(w, y, 2.0, y)` | 0.70× | 1.19× | 1.05× | 2.2× | 2.9× |
| `special.lpmv(2, 5, u)` | 1.31× | 1.55× | 2.1× | 4.3× | 5.3× |
| `special.legendre_p(5, v)` | 0.63× | 0.56× | 0.44× | 0.79× | 0.84× |
| `special.sph_harm_y(5, 2, y, x)` | 0.21× | 0.51× | 0.65× | 0.86× | 1.53× |
| `special.mathieu_a(2, y)` | 0.05× | 0.14× |  |  |  |
| `special.mathieu_cem(2, y, x)` | 0.10× | 0.24× |  |  |  |
| `special.comb(k, 3)` | 0.36× | 0.57× | 0.71× | 1.87× | 2.2× |
| `special.perm(k, 3)` | 0.38× | 0.58× | 0.65× | 1.81× | 2.5× |
| `special.tklmbda(u, w)` | 2.0× | 2.7× | 1.88× | 7.5× | 10× |
| `special.pdtrik(u, y)` | 0.45× | 1.47× | 0.90× | 1.36× | 2.1× |
| `special.ncfdtri(w, y, 2.0, u)` | 0.60× |  |  |  |  |
| `special.nctdtrit(y, w, u)` | 0.73× | 1.14× |  |  |  |
| `special.chndtrix(y, w, u)` | 0.51× | 0.85× | 0.71× |  |  |
| `special.logsumexp(x)` | 6.3× | 5.3× | 3.0× | 1.92× | 2.2× |
| `special.softmax(x)` | 1.66× | 1.34× | 0.83× | 0.79× | 0.70× |
| `special.log_softmax(x)` | 3.0× | 2.3× | 0.96× | 0.81× | 0.71× |
| `special.multigammaln(y + 5, 3)` | 0.65× | 1.09× | 0.70× | 1.60× | 3.4× |
| `special.radian(x, 2.0, 3.0)` | 0.51× | 0.59× | 0.21× | 1.09× | 1.75× |
| `special.besselpoly(u, 1.0, 1.0)` | 0.96× | 1.79× | 2.6× | 3.4× | 3.8× |
| `special.stirling2(k, 3)` | 0.64× | 0.79× | 1.37× | 2.9× | 3.1× |
| `special.erf(z)` | 1.07× | 0.88× | 0.90× | 2.7× | 4.4× |
| `special.erfc(z)` | 0.93× | 0.90× | 0.87× | 2.8× | 3.7× |
| `special.wofz(z)` | 0.87× | 0.79× | 0.83× | 2.4× | 3.8× |
| `special.gamma(z)` | 1.08× | 1.14× | 1.07× | 2.8× | 4.2× |
| `special.loggamma(z)` | 1.12× | 1.18× | 1.24× | 3.0× | 4.2× |
| `special.digamma(z)` | 0.54× | 1.37× | 0.61× | 1.95× | 2.6× |
| `special.jv(1.5, z)` | 1.23× | 1.38× | 1.44× | 2.9× | 4.5× |
| `special.kv(1.5, z)` | 1.00× | 0.99× | 1.14× | 2.9× | 3.5× |
| `special.iv(1.5, z)` | 1.12× | 1.05× | 1.15× | 3.1× | 4.2× |
| `special.yv(1.5, z)` | 1.12× | 1.48× | 1.15× | 2.5× | 4.2× |
| `special.exp1(z)` | 0.56× | 1.17× | 1.64× | 2.3× | 2.5× |
| `special.expi(z)` | 0.62× | 1.27× | 1.51× | 2.4× | 2.7× |
| `special.airy(z)` | 1.11× | 2.2× | 1.71× | 3.3× | 3.8× |
| `special.hyp2f1(0.5, 1.5, 2.5, 0.3 * z)` | 0.51× | 1.37× | 0.34× | 1.21× | 2.6× |
| `special.hyp1f1(0.5, 1.5, z)` | 0.57× | 1.34× | 0.31× | 1.33× | 3.0× |
| `special.lambertw(z)` | 0.90× | 1.00× | 0.99× | 1.00× | 0.98× |
| `special.xlogy(z, z)` | 1.09× | 1.78× | 1.27× | 3.1× | 4.5× |
| `special.expm1(z)` | 0.53× | 0.59× | 0.28× | 1.19× | 2.3× |
| `special.log1p(z)` | 0.97× | 1.50× | 0.99× | 2.9× | 4.5× |
| `special.spence(z)` | 0.96× | 1.96× | 2.7× | 3.5× | 3.9× |
| `special.bdtrik(u, 40, 0.3)` | 0.66× | 2.1× | 1.40× | 0.70× |  |
| `special.bdtrin(5, u, 0.3)` | 0.63× | 1.74× | 0.86× | 0.43× |  |
| `special.chdtriv(u, y)` | 0.58× | 1.97× | 1.75× | 0.90× | 0.90× |
| `special.chndtridf(y, u, w)` | 1.20× | 3.4× | 1.42× |  |  |
| `special.chndtrinc(y, w, u)` | 1.20× | 3.3× | 1.28× |  |  |
| `special.eval_sh_chebyu(k, u)` | 0.26× | 0.40× | 0.67× | 1.47× | 1.44× |
| `special.eval_sh_jacobi(k, 3.0, 2.0, u)` | 0.55× | 0.52× | 1.20× | 2.0× | 1.88× |
| `special.fdtridfd(w, u, y)` |  | 0.93× |  |  |  |
| `special.nbdtri(k, 5, u)` | 0.38× | 0.98× | 0.73× | 0.37× | 0.37× |
| `special.nbdtrik(u, 5, 0.3)` | 0.49× | 1.80× | 0.88× | 0.45× |  |
| `special.nbdtrin(5, u, 0.3)` | 0.71× | 1.98× | 1.33× | 0.69× |  |
| `special.ncfdtridfn(w, u, 2.0, y)` | 1.52× | 4.6× |  |  |  |
| `special.nctdtridf(w, u, y)` | 1.37× | 5.1× |  |  |  |
| `special.nrdtrimn(u, 1.0, x)` | 0.54× | 0.73× | 0.55× | 0.52× | 0.55× |
| `special.nrdtrisd(0.0, u, y)` | 0.50× | 0.70× | 0.52× | 0.50× | 0.57× |
| `special.smirnovi(5, u)` | 4.1× | 7.1× | 4.2× | 1.97× |  |
| `special.stdtridf(u, y)` | 0.19× | 0.42× | 0.16× |  |  |
| `special.hankel1e(w, y)` | 1.16× | 1.47× | 2.1× | 1.20× | 0.94× |
| `special.hankel2e(w, y)` | 1.21× | 1.98× | 2.2× | 1.15× | 1.00× |
| `special.kelvin(y)` | 0.65× | 1.37× | 1.63× | 0.88× | 0.86× |
| `special.log_wright_bessel(y, w, u)` | 1.47× | 1.81× | 0.92× | 0.48× | 0.49× |
| `special.mathieu_b(2, y)` | 0.04× | 0.10× |  |  |  |
| `special.mathieu_sem(2, y, x)` | 0.09× | 0.20× |  |  |  |
| `special.mathieu_modcem1(2, u, u)` | 0.22× | 0.61× |  |  |  |
| `special.mathieu_modcem2(2, u, u)` | 0.26× | 0.71× |  |  |  |
| `special.mathieu_modsem1(2, u, u)` | 0.20× | 0.56× |  |  |  |
| `special.mathieu_modsem2(2, u, u)` | 0.24× | 0.65× |  |  |  |
| `special.obl_ang1(1, 2, 1.0, u)` | 0.34× | 0.91× |  |  |  |
| `special.obl_rad1(1, 2, 1.0, u)` | 0.28× | 0.69× |  |  |  |
| `special.obl_cv(1, 2, u)` | 0.25× | 0.65× |  |  |  |
| `special.pro_ang1(1, 2, 1.0, u)` | 0.34× | 0.89× |  |  |  |
| `special.pro_rad1(1, 2, 1.0, w)` | 0.22× | 0.54× |  |  |  |
| `special.pro_cv(1, 2, u)` | 0.25× | 0.63× |  |  |  |
| `special.pbwa(u, u)` | 5.0× | 4.9× | 6.4× | 3.6× | 3.5× |
| `special.h1vp(1, y)` | 0.74× | 1.06× | 1.78× | 1.00× | 1.04× |
| `special.h2vp(1, y)` | 0.74× | 1.04× | 1.75× | 1.02× | 1.06× |
| `special.ivp(1, y)` | 1.42× | 1.96× | 3.1× | 2.1× | 2.2× |
| `special.kvp(1, y)` | 1.87× | 5.2× | 4.5× | 3.8× | 4.3× |
| `special.yvp(1, y)` | 5.1× | 4.9× | 10× | 9.6× | 10× |
| `special.factorial2(k)` | 1.74× | 1.55× | 1.10× | 1.75× | 2.9× |
| `special.factorialk(k, 3)` | 2.0× | 1.76× | 1.26× | 1.96× | 3.6× |
| `special.assoc_laguerre(u, 5, 1.5)` | 0.98× | 1.33× | 1.31× | 3.5× | 5.1× |
| `special.legendre(5)(x)` | 2.0× | 1.60× | 0.66× | 1.32× | 1.82× |
| `special.chebyt(5)(x)` | 0.85× | 0.81× | 0.42× | 1.05× | 1.34× |
| `special.chebyu(5)(x)` | 1.44× | 1.26× | 1.02× | 1.77× | 2.3× |
| `special.hermite(5)(x)` | 1.56× | 1.58× | 1.19× | 3.4× | 5.0× |
| `special.laguerre(5)(x)` | 1.72× | 1.64× | 1.09× | 2.2× | 3.6× |
| `special.jacobi(5, 0.5, 1.5)(x)` | 1.81× | 1.51× | 1.06× | 1.97× | 2.5× |
| `special.gegenbauer(5, 1.5)(x)` | 1.66× | 1.62× | 1.20× | 3.2× | 5.7× |
| `special.assoc_legendre_p(3, 2, v)` | 0.43× | 0.34× | 0.41× | 0.67× | 0.75× |
| `special.assoc_legendre_p_all(5, 3, v)` | 0.16× | 0.20× | 0.21× | 0.10× | 0.08× |
| `special.legendre_p_all(5, v)` | 0.48× | 0.13× | 0.17× | 0.23× | 0.11× |
| `special.sph_harm_y_all(3, 2, y, x)` | 0.20× | 0.48× | 0.64× | 0.42× | 0.34× |
| `special.sph_legendre_p(3, 2, y)` | 0.53× | 0.57× | 0.62× | 0.47× | 0.46× |
| `special.sph_legendre_p_all(5, 3, y)` | 0.19× | 0.30× | 0.23× | 0.09× | 0.08× |
| `special.ellip_harm(5.0, 8.0, 2, 1, w)` | 1.95× | 2.9× | 6.2× | 6.9× | 7.2× |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `special.softmax(I, axis=0)` | 1.55× | 1.47× | 0.96× | 0.79× | 0.90× |
| `special.softmax(I, axis=1)` | 1.72× | 1.88× | 1.37× | 1.18× | 1.06× |
| `special.logsumexp(I, axis=0)` | 6.9× | 5.9× | 2.8× | 1.84× | 2.2× |
| `special.logsumexp(I, axis=1)` | 7.0× | 6.3× | 3.7× | 2.5× | 2.7× |
| `special.roots_legendre(r)` | 4.8× | 0.90× | 0.37× | 0.37× | 0.35× |
| `special.roots_hermite(r)` | 3.8× | 0.73× | 0.30× | 0.24× | 0.05× |
| `special.roots_jacobi(r, 0.5, 1.5)` | 7.1× | 1.26× | 0.53× | 0.55× | 0.51× |
| `special.roots_laguerre(r)` | 4.1× | 0.80× |  |  |  |
| `special.roots_chebyt(r)` | 2.2× | 2.2× | 1.90× | 1.62× | 1.49× |
| `special.roots_chebyu(r)` | 3.0× | 2.2× | 1.42× | 0.91× | 0.66× |
| `special.roots_hermitenorm(r)` | 3.7× | 0.72× | 0.29× | 0.24× | 0.06× |
| `special.roots_gegenbauer(r, 1.5)` | 5.2× | 0.99× | 0.38× | 0.38× | 0.36× |
| `special.roots_genlaguerre(r, 1.5)` | 4.3× | 0.87× |  |  |  |
| `special.roots_sh_legendre(r)` | 4.1× | 0.85× | 0.37× | 0.37× | 0.36× |
| `special.roots_sh_jacobi(r, 2.5, 1.5)` | 5.5× | 1.14× | 0.51× | 0.53× | 0.53× |

| call | one size |
|---|---:|
| `special.jn_zeros(0, 20)` | 16× |
| `special.jnp_zeros(0, 20)` | 9.8× |
| `special.yn_zeros(0, 20)` | 17× |
| `special.ynp_zeros(0, 20)` | 5.2× |
| `special.jnjnp_zeros(20)` | 1.36× |
| `special.ai_zeros(20)` | 3.8× |
| `special.bi_zeros(20)` | 3.8× |
| `special.erf_zeros(20)` | 6.5× |
| `special.fresnel_zeros(20)` | 1.84× |
| `special.fresnelc_zeros(20)` | 1.87× |
| `special.fresnels_zeros(20)` | 1.83× |
| `special.ber_zeros(20)` | 0.09× |
| `special.kelvin_zeros(5)` | 0.14× |
| `special.euler(20)` | 2.6× |
| `special.ellip_harm_2(5.0, 8.0, 2, 1, 10.0)` | 0.85× |
| `special.ellip_normal(5.0, 8.0, 2, 1)` | 1.55× |
| `special.lqmn(2, 3, 0.5)` | 0.27× |
| `special.lqn(5, 0.5)` | 0.26× |
| `special.lmbda(5, 0.5)` | 0.06× |
| `special.pbdv_seq(5.0, 0.5)` | 0.17× |
| `special.pbvv_seq(5.0, 0.5)` | 0.20× |
| `special.riccati_jn(10, 2.0)` | 0.12× |
| `special.riccati_yn(10, 2.0)` | 0.16× |
| `special.mathieu_even_coef(2, 5.0)` | 0.98× |
| `special.mathieu_odd_coef(2, 5.0)` | 0.92× |
| `special.obl_cv_seq(1, 5, 1.0)` | 0.12× |
| `special.pro_cv_seq(1, 5, 1.0)` | 0.12× |

## linalg

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `linalg.norm(x)` | 0.63× | 0.75× | 0.95× | 1.23× | 1.16× |
| `linalg.norm(x, 1)` | 1.54× | 1.29× | 0.62× | 0.62× | 0.76× |
| `linalg.norm(x, 3)` | 1.83× | 0.67× | 0.34× | 0.32× | 0.37× |
| `linalg.solve_banded((1, 1), B3, x)` | 2.8× | 1.06× | 0.67× | 0.65× | 0.52× |
| `linalg.solveh_banded(U2, x)` | 1.48× | 0.64× | 0.43× | 0.43× | 0.45× |
| `linalg.cholesky_banded(U2)` | 1.46× | 1.16× | 1.06× | 1.01× | 0.90× |
| `linalg.eigh_tridiagonal(x, x[1:])` | 0.44× | 0.31× |  |  |  |
| `linalg.eigvalsh_tridiagonal(x, x[1:])` | 0.27× | 0.81× |  |  |  |
| `linalg.eigvals_banded(U2)` | 0.30× | 0.37× |  |  |  |
| `linalg.solve_toeplitz(d, x)` | 1.77× | 0.85× | 0.97× |  |  |
| `linalg.solve_circulant(d, x)` | 2.3× | 1.03× | 0.72× | 0.74× | 1.32× |
| `linalg.matmul_toeplitz(d, x)` | 3.5× | 5.2× | 5.8× | 13× | 6.0× |
| `linalg.norm(z)` | 0.62× | 0.86× | 1.45× | 1.76× | 1.27× |
| `linalg.cho_solve_banded((linalg.cholesky_banded(U2), False), x)` | 1.53× | 1.14× | 0.99× | 0.90× | 0.86× |
| `linalg.eig_banded(U2)` | 0.36× | 0.19× |  |  |  |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `linalg.inv(A)` | 1.86× | 1.25× | 1.44× | 0.07× | 0.45× |
| `linalg.solve(A, b)` | 4.3× | 2.5× | 1.45× | 0.93× | 0.75× |
| `linalg.solve(S, b, assume_a="pos")` | 4.7× | 2.7× | 1.62× | 1.58× | 1.09× |
| `linalg.solve(S, b, assume_a="sym")` | 3.9× | 2.4× | 1.13× | 0.86× | 0.29× |
| `linalg.solve_triangular(L, b, lower=True)` | 7.2× | 5.2× | 2.4× | 0.47× | 0.80× |
| `linalg.det(A)` | 1.63× | 1.57× | 1.27× | 0.97× | 0.24× |
| `linalg.lu(A)` | 1.18× | 1.07× | 0.90× | 0.70× | 0.50× |
| `linalg.lu_factor(A)` | 2.9× | 1.97× | 1.22× | 0.56× | 0.52× |
| `linalg.lu_solve(linalg.lu_factor(A), b)` | 2.9× | 2.1× | 1.16× | 0.55× | 0.38× |
| `linalg.cholesky(S)` | 3.0× | 1.76× | 1.07× | 0.85× | 0.42× |
| `linalg.cholesky(S, lower=True)` | 2.6× | 1.61× | 1.26× | 0.85× | 0.44× |
| `linalg.cho_factor(S)` | 4.2× | 2.4× | 1.11× | 1.06× | 0.56× |
| `linalg.cho_solve(linalg.cho_factor(S), b)` | 2.2× | 1.95× | 1.30× | 0.97× | 0.77× |
| `linalg.qr(A)` | 1.25× | 0.60× | 1.70× | 1.12× | 0.58× |
| `linalg.qr(A, mode="economic")` | 1.27× | 0.59× | 1.71× | 1.00× | 0.66× |
| `linalg.qr(A, mode="r")` | 1.47× | 0.50× | 1.24× | 0.90× | 0.55× |
| `linalg.qr(A, pivoting=True)` | 1.02× | 0.58× | 1.82× | 1.26× | 0.48× |
| `linalg.rq(A)` | 3.0× | 0.96× | 1.69× | 0.99× | 0.74× |
| `linalg.svd(A)` | 1.34× | 0.84× | 0.93× | 0.76× | 0.64× |
| `linalg.svdvals(A)` | 1.13× | 0.53× | 0.92× | 0.63× | 0.54× |
| `linalg.eig(A)` | 0.81× | 0.67× | 1.16× | 0.54× | 0.78× |
| `linalg.eigvals(A)` | 0.82× | 0.56× | 1.07× | 1.10× | 0.85× |
| `linalg.eigh(S)` | 2.5× | 1.17× | 1.40× | 0.95× | 0.89× |
| `linalg.eigvalsh(S)` | 3.2× | 0.84× | 0.65× | 0.65× | 0.23× |
| `linalg.lstsq(T, t)` | 4.6× | 1.39× | 0.89× | 1.69× | 0.56× |
| `linalg.pinv(A)` | 2.2× | 0.98× | 0.89× | 1.77× | 0.69× |
| `linalg.pinvh(S)` | 3.6× | 1.31× | 1.53× | 3.8× | 4.0× |
| `linalg.norm(A)` | 1.03× | 1.02× | 0.84× | 0.59× | 0.63× |
| `linalg.norm(A, 1)` | 1.41× | 1.18× | 0.73× | 0.56× | 0.64× |
| `linalg.norm(A, 2)` | 1.84× | 0.67× | 0.87× | 0.69× | 0.53× |
| `linalg.expm(A)` | 1.22× | 0.78× | 0.77× | 0.20× | 0.53× |
| `linalg.logm(S)` | 9.3× | 2.2× | 0.71× |  |  |
| `linalg.sqrtm(S)` | 0.58× | 0.76× | 1.30× |  |  |
| `linalg.funm(A, xp.exp)` | 5.9× | 3.2× |  |  |  |
| `linalg.signm(S)` | 4.8× | 2.1× | 11× |  |  |
| `linalg.sinm(A)` | 0.93× | 0.51× | 0.47× |  |  |
| `linalg.cosm(A)` | 0.94× | 0.51× | 0.46× |  |  |
| `linalg.tanm(S / 100)` | 3.2× | 1.40× | 1.23× |  |  |
| `linalg.schur(A)` | 1.33× | 1.32× | 1.85× | 0.53× | 0.24× |
| `linalg.hessenberg(A)` | 2.7× | 1.04× | 2.5× | 1.43× | 0.47× |
| `linalg.polar(A)` | 1.52× | 0.79× | 0.95× | 2.2× | 0.76× |
| `linalg.ldl(S)` | 6.8× | 3.7× | 1.23× | 0.55× | 0.21× |
| `linalg.orth(A)` | 2.3× | 0.99× | 0.98× | 0.82× | 0.69× |
| `linalg.null_space(A[:-1])` | 2.4× | 0.95× | 0.90× | 0.76× | 0.66× |
| `linalg.toeplitz(b)` | 1.60× | 1.20× | 0.69× | 0.29× | 0.69× |
| `linalg.circulant(b)` | 1.01× | 0.74× | 0.47× | 0.25× | 0.68× |
| `linalg.hankel(b)` | 1.26× | 0.84× | 0.52× | 0.24× | 0.67× |
| `linalg.hilbert(r)` | 12× | 5.6× | 1.43× | 0.39× | 0.65× |
| `linalg.hadamard(2**int(math.log2(r)))` | 5.8× | 6.8× | 4.2× | 1.21× | 1.22× |
| `linalg.block_diag(A, A)` | 9.9× | 7.9× | 2.9× | 1.34× | 1.05× |
| `linalg.khatri_rao(A, A)` | 1.09× | 1.27× | 4.4× |  |  |
| `linalg.solve_sylvester(S, S, A)` | 1.31× | 0.93× | 1.99× |  |  |
| `linalg.solve_continuous_lyapunov(S, A)` | 1.29× | 0.77× | 1.70× |  |  |
| `linalg.solve_discrete_lyapunov(S / 1000, A)` | 1.81× | 0.95× |  |  |  |
| `linalg.solve_continuous_are(A, A, S, S)` | 1.50× | 0.76× |  |  |  |
| `linalg.bandwidth(A)` | 1.97× | 1.98× | 1.89× | 1.66× | 1.22× |
| `linalg.issymmetric(S)` | 1.35× | 1.18× | 0.74× | 0.45× | 1.18× |
| `linalg.ishermitian(S)` | 1.45× | 1.26× | 0.78× | 0.46× | 1.19× |
| `linalg.matrix_balance(A)` | 1.84× | 1.23× | 0.46× | 0.45× | 0.48× |
| `linalg.companion(x[:r] + 9)` | 2.1× | 1.92× | 1.59× | 1.16× | 1.08× |
| `linalg.dft(r)` | 2.8× | 0.99× | 0.80× | 6.8× | 9.4× |
| `linalg.fractional_matrix_power(S, 0.5)` | 9.7× | 2.4× |  |  |  |
| `linalg.expm_frechet(S / 100, A)` | 4.3× | 2.2× |  |  |  |
| `linalg.qz(A, A)` | 1.35× | 0.62× | 0.59× |  |  |
| `linalg.ordqz(A, S)` | 1.32× | 0.84× |  |  |  |
| `linalg.cosm(S / 100)` | 0.92× | 0.59× |  |  |  |
| `linalg.orthogonal_procrustes(A, S)` | 1.66× | 0.87× | 0.97× | 1.06× | 0.90× |
| `linalg.subspace_angles(T, T + 0.1)` | 3.9× | 1.37× | 0.61× | 3.6× | 1.43× |
| `linalg.inv(Z)` | 1.68× | 1.09× | 1.26× | 0.50× | 0.45× |
| `linalg.solve(Z, c)` | 3.6× | 1.87× | 1.60× | 0.84× | 0.59× |
| `linalg.det(Z)` | 1.72× | 1.47× | 2.4× | 0.77× |  |
| `linalg.lu_factor(Z)` | 2.9× | 1.72× | 2.1× | 0.65× | 0.19× |
| `linalg.svdvals(Z)` | 1.29× | 0.66× | 2.7× | 0.62× | 0.54× |
| `linalg.expm(Z)` | 0.74× | 0.48× | 0.39× |  |  |
| `linalg.norm(Z)` | 1.05× | 1.19× | 1.69× | 1.39× | 0.95× |
| `linalg.qr(Z)` | 1.17× | 0.57× | 4.3× | 1.12× | 0.65× |
| `linalg.pinv(Z)` | 2.4× | 1.00× | 25× | 0.81× | 0.86× |
| `linalg.null_space(T.T)` | 3.5× | 2.4× | 4.4× | 5.6× | 1.99× |
| `linalg.convolution_matrix(h, r)` | 18× | 12× | 2.9× | 0.57× | 0.57× |
| `linalg.coshm(S / 100)` | 1.56× | 0.99× | 0.80× |  |  |
| `linalg.sinhm(S / 100)` | 1.65× | 1.00× | 0.80× |  |  |
| `linalg.tanhm(S / 100)` | 5.0× | 2.4× | 1.61× |  |  |
| `linalg.diagsvd(b, r, r)` | 2.5× | 2.1× | 1.51× | 2.0× | 2.5× |
| `linalg.expm_cond(A)` | 12× |  |  |  |  |
| `linalg.fiedler(b)` | 2.0× | 1.72× | 1.75× | 2.7× | 4.4× |
| `linalg.fiedler_companion(x[:r] + 9)` | 6.7× | 6.4× | 5.0× | 3.4× | 1.48× |
| `linalg.helmert(r)` | 20× | 9.4× | 3.7× | 4.0× | 3.8× |
| `linalg.pascal(r, exact=False)` | 2.5× | 0.10× | 0.01× | 0.00× |  |
| `linalg.leslie(b, b[1:])` | 1.76× | 1.74× | 1.05× | 0.41× | 0.58× |
| `linalg.qr_multiply(A, b)` | 2.1× | 0.78× | 0.99× | 0.69× | 0.41× |
| `linalg.qr_update(*linalg.qr(A), b, b)` | 1.04× | 0.61× | 1.20× | 0.82× | 0.45× |
| `linalg.qr_insert(*linalg.qr(A), b, 0)` | 0.98× | 0.59× | 1.19× | 0.84× | 0.51× |
| `linalg.qr_delete(*linalg.qr(A), 0)` | 1.03× | 0.60× | 1.17× | 0.66× | 0.51× |
| `linalg.solve_discrete_are(S / 10, S, S, S)` | 1.37× | 0.54× |  |  |  |
| `linalg.cossin(linalg.qr(A)[0], p=r // 2, q=r // 2)` | 3.4× | 2.1× | 1.04× |  |  |

| call | one size |
|---|---:|
| `linalg.invhilbert(5)` | 104× |
| `linalg.invpascal(5)` | 16× |

## linalg.blas

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `linalg.blas.ddot(x, x)` | 0.16× | 0.23× | 0.73× | 0.37× | 0.17× |
| `linalg.blas.sdot(x, x)` | 0.12× | 0.20× | 0.73× | 0.86× | 0.54× |
| `linalg.blas.dnrm2(x)` | 0.20× | 0.54× | 1.43× | 2.1× | 1.52× |
| `linalg.blas.snrm2(x)` | 0.09× | 0.19× | 0.58× | 1.00× | 1.03× |
| `linalg.blas.dasum(x)` | 0.17× | 0.24× | 0.37× | 0.45× | 0.13× |
| `linalg.blas.idamax(x)` | 0.15× | 0.19× | 0.30× | 0.21× | 0.39× |
| `linalg.blas.daxpy(O, O)` | 0.11× | 0.15× | 0.32× | 0.18× | 0.07× |
| `linalg.blas.dcopy(x, y)` | 0.10× | 0.13× | 0.38× | 0.28× | 0.53× |
| `linalg.blas.dswap(O, O)` | 0.08× | 0.13× | 0.19× | 0.10× | 0.15× |
| `linalg.blas.drot(O, O, 0.6, 0.8)` | 0.10× | 0.16× | 0.50× | 0.48× | 0.42× |
| `linalg.blas.zdotu(z, z)` | 0.15× | 0.17× | 0.17× | 0.09× | 0.12× |
| `linalg.blas.zdotc(z, z)` | 0.15× | 0.18× | 0.17× | 0.09× | 0.11× |
| `linalg.blas.zaxpy(1j * O, 1j * O)` | 0.18× | 0.07× | 0.04× | 0.08× | 0.18× |
| `linalg.blas.dznrm2(z)` | 0.26× | 0.72× | 1.58× | 1.89× | 1.46× |
| `linalg.blas.get_blas_funcs("dot", (x,))` | 0.15× | 0.15× | 0.15× | 0.14× | 0.15× |
| `linalg.blas.dscal(-1.0, x)` | 0.12× | 0.13× | 0.39× | 0.44× | 0.33× |
| `linalg.blas.zscal(-1.0, z)` | 0.13× | 0.19× | 0.37× | 0.21× | 0.33× |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `linalg.blas.dgemv(1.0, A, b)` | 0.37× | 0.48× | 0.62× | 0.50× | 0.56× |
| `linalg.blas.dger(1.0, b, b)` | 0.42× | 1.91× | 7.4× | 6.5× | 3.0× |
| `linalg.blas.dsymv(1.0, S, b)` | 0.35× | 0.42× | 0.48× | 0.72× | 0.26× |
| `linalg.blas.dtrsv(L, b, lower=1)` | 0.15× | 0.21× | 0.45× | 0.47× | 0.69× |
| `linalg.blas.dtrmv(L, b, lower=1)` | 0.14× | 0.21× | 1.20× | 0.61× | 0.91× |
| `linalg.blas.dgemm(1.0, A, A)` | 0.44× | 0.33× | 0.70× | 0.52× | 0.54× |
| `linalg.blas.dsymm(1.0, S, A)` | 0.50× | 0.44× | 1.02× | 0.50× | 0.49× |
| `linalg.blas.dsyrk(1.0, A)` | 0.16× | 0.52× | 1.50× | 0.64× | 0.30× |
| `linalg.blas.dsyr(1.0, b)` | 0.06× | 0.11× | 1.60× | 2.0× | 0.56× |
| `linalg.blas.dtrsm(1.0, L, A, lower=1)` | 0.24× | 1.06× | 1.36× | 0.62× | 0.26× |
| `linalg.blas.dtrmm(1.0, L, A, lower=1)` | 0.15× | 0.63× | 0.84× | 0.39× | 0.28× |
| `linalg.blas.dgbmv(r, r, 1, 1, 1.0, A[:3], b)` | 0.10× | 0.13× | 0.18× | 0.30× | 0.49× |
| `linalg.blas.dsbmv(1, 1.0, A[:2], b)` | 0.10× | 0.13× | 0.20× | 0.35× | 0.58× |
| `linalg.blas.zgemv(1.0, Z, c)` | 0.36× | 0.41× | 2.7× | 0.67× | 0.27× |
| `linalg.blas.zgemm(1.0, Z, Z)` | 0.79× | 0.56× | 0.81× | 0.49× | 0.43× |
| `linalg.blas.zherk(1.0, Z)` | 0.38× | 0.61× | 1.01× | 0.39× | 0.42× |

| call | one size |
|---|---:|
| `linalg.blas.drotg(3.0, 4.0)` | 0.11× |

## linalg.lapack

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `linalg.lapack.dgtsv(x[1:], x + 9, x[1:], x)` | 0.25× | 0.61× | 0.88× | 0.91× | 0.89× |
| `linalg.lapack.dptsv(x + 9, u[1:], x)` | 0.26× | 0.53× | 0.76× | 0.87× | 0.95× |
| `linalg.lapack.dstev(x, x[1:])` | 1.64× | 51× |  |  |  |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `linalg.lapack.dgetrf(A)` | 0.57× | 0.78× | 0.91× | 0.75× | 0.36× |
| `linalg.lapack.dgetrs(*linalg.lapack.dgetrf(A)[:2], b)` | 0.43× | 0.66× | 0.86× | 0.63× | 0.41× |
| `linalg.lapack.dgesv(A, b)` | 0.48× | 0.73× | 0.93× | 0.98× | 1.11× |
| `linalg.lapack.dgetri(*linalg.lapack.dgetrf(A)[:2])` | 0.54× | 0.76× | 1.17× | 1.09× | 0.84× |
| `linalg.lapack.dpotrf(S)` | 0.32× | 0.31× | 0.63× | 0.64× | 0.19× |
| `linalg.lapack.dpotrs(linalg.lapack.dpotrf(S)[0], b)` | 0.41× | 0.42× | 0.69× | 0.78× | 0.27× |
| `linalg.lapack.dposv(S, b)` | 0.49× | 0.45× | 0.74× | 0.79× | 0.28× |
| `linalg.lapack.dpotri(linalg.lapack.dpotrf(S)[0])` | 1.54× | 1.85× | 1.49× | 0.85× | 0.27× |
| `linalg.lapack.dgeqrf(A)` | 0.32× | 0.54× | 1.60× | 1.45× | 2.3× |
| `linalg.lapack.dgesdd(A)` | 0.75× | 0.70× | 0.83× | 0.70× | 0.63× |
| `linalg.lapack.dgesvd(A)` | 0.70× | 0.99× | 1.87× | 4.0× | 9.8× |
| `linalg.lapack.dsyev(S)` | 0.78× | 0.96× | 1.40× | 2.9× | 6.2× |
| `linalg.lapack.dsyevd(S)` | 0.63× | 0.74× | 0.66× | 0.62× | 0.42× |
| `linalg.lapack.dsyevr(S)` | 0.66× | 0.86× | 1.17× | 1.12× | 0.76× |
| `linalg.lapack.dgeev(A)` | 0.55× | 0.61× | 1.04× | 0.66× | 1.31× |
| `linalg.lapack.dgees(lambda a, b: 0, A)` | 0.65× | 1.08× | 1.74× | 1.09× | 0.48× |
| `linalg.lapack.dgels(A, b)` | 0.35× | 0.45× | 1.38× | 4.7× | 2.8× |
| `linalg.lapack.dgehrd(A)` | 0.39× | 0.58× | 1.63× | 1.51× | 0.96× |
| `linalg.lapack.dtrtrs(L, b, lower=1)` | 0.12× | 0.17× | 0.41× | 0.43× | 0.94× |
| `linalg.lapack.dtrtri(L, lower=1)` | 0.15× | 0.64× | 1.36× | 0.85× | 0.43× |
| `linalg.lapack.dgbtrf(xp.concatenate([A, A, A])[:4], 1, 1)` | 0.19× | 0.31× | 0.62× | 0.82× | 0.98× |
| `linalg.lapack.dlange("1", A)` | 0.16× | 0.31× | 0.68× | 0.62× | 0.99× |
| `linalg.lapack.dsytrf(S)` | 0.35× | 0.49× | 0.63× | 1.05× | 0.66× |
| `linalg.lapack.dgecon(A, 1.0)` | 0.42× | 0.63× | 0.83× | 0.88× | 1.31× |
| `linalg.lapack.zgetrf(Z)` | 0.65× | 0.76× | 1.54× | 0.47× | 0.26× |
| `linalg.lapack.zgesv(Z, c)` | 0.60× | 0.76× | 0.75× | 0.67× | 0.94× |
| `linalg.lapack.zgeev(Z)` | 1.23× | 1.46× | 1.94× | 0.98× | 1.24× |
| `linalg.lapack.get_lapack_funcs("getrf", (A,))` | 0.19× | 0.15× | 0.15× | 0.19× | 0.19× |

| call | one size |
|---|---:|
| `linalg.lapack.dlamch("e")` | 0.01× |
| `linalg.lapack.dlartg(3.0, 4.0)` | 0.06× |
| `linalg.lapack.dgeqrf_lwork(5, 5)` | 0.10× |

## stats

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `stats.norm.pdf(x)` | 9.2× | 2.7× | 0.11× | 0.34× | 0.49× |
| `stats.norm.cdf(x)` | 5.0× | 1.30× | 0.60× | 0.39× | 0.42× |
| `stats.norm.sf(x)` | 5.2× | 1.23× | 0.52× | 0.38× | 0.43× |
| `stats.norm.ppf(u)` | 10× | 2.6× | 1.08× | 0.97× | 1.34× |
| `stats.norm.isf(u)` | 10× | 2.6× | 1.15× | 0.98× | 1.38× |
| `stats.norm.logpdf(x)` | 9.3× | 2.8× | 0.60× | 0.39× | 0.55× |
| `stats.norm.logcdf(x)` | 4.8× | 1.30× | 0.66× | 0.42× | 0.45× |
| `stats.norm.logsf(x)` | 4.6× | 1.27× | 0.61× | 0.45× | 0.43× |
| `stats.norm.cdf(x, 1.0, 2.0)` | 5.6× | 1.49× | 0.65× | 0.46× | 0.55× |
| `stats.norm.stats(x, 2.0)` | 0.64× | 0.76× | 1.33× | 1.65× | 3.1× |
| `stats.norm.mean(x, 2.0)` | 0.64× | 0.71× | 1.19× | 1.68× | 2.7× |
| `stats.norm(1.0, 2.0).cdf(x)` | 2.9× | 2.5× | 1.02× | 0.51× | 0.56× |
| `stats.norm.rvs(size=n, random_state=1)` | 3.1× | 2.7× | 1.70× | 1.34× | 1.43× |
| `stats.norm.fit(x)` | 0.70× | 0.76× | 0.80× | 1.07× | 2.9× |
| `stats.expon.pdf(y)` | 8.5× | 2.5× | 0.55× | 0.32× | 0.44× |
| `stats.expon.cdf(y)` | 6.5× | 2.00× | 0.60× | 0.41× | 0.53× |
| `stats.expon.ppf(u)` | 12× | 2.8× | 0.83× | 0.55× | 0.69× |
| `stats.expon.fit(y)` | 0.93× | 1.08× | 1.03× | 1.08× | 2.4× |
| `stats.uniform.cdf(u)` | 7.6× | 2.3× | 0.91× | 2.0× | 4.2× |
| `stats.uniform.pdf(u)` | 9.1× | 2.8× | 0.96× | 2.1× | 4.4× |
| `stats.t.pdf(x, 5.0)` | 6.5× | 0.61× | 0.67× | 0.36× | 0.41× |
| `stats.t.cdf(x, 5.0)` | 1.98× | 0.52× | 1.30× | 0.70× | 0.73× |
| `stats.t.ppf(u, 5.0)` | 1.29× | 0.41× | 0.75× | 0.37× | 0.37× |
| `stats.t.sf(x, 5.0)` | 2.0× | 0.56× | 1.36× | 0.73× | 0.74× |
| `stats.gamma.pdf(y, 2.5)` | 3.5× | 1.25× | 0.49× | 0.25× | 0.23× |
| `stats.gamma.cdf(y, 2.5)` | 1.59× | 0.45× | 1.02× | 0.68× | 0.65× |
| `stats.gamma.ppf(u, 2.5)` | 1.13× | 0.39× | 0.74× | 0.35× | 0.37× |
| `stats.gamma.fit(y)` | 0.59× | 0.27× | 0.11× | 0.10× |  |
| `stats.beta.pdf(u, 2.0, 3.0)` | 2.8× | 0.37× | 0.83× | 0.49× | 0.48× |
| `stats.beta.cdf(u, 2.0, 3.0)` | 2.1× | 0.29× | 0.52× | 0.28× | 0.30× |
| `stats.beta.ppf(u, 2.0, 3.0)` | 1.00× | 0.37× | 0.69× | 0.39× | 0.37× |
| `stats.chi2.pdf(y, 4.0)` | 4.1× | 1.58× | 0.42× | 0.28× | 0.31× |
| `stats.chi2.cdf(y, 4.0)` | 2.8× | 0.32× | 0.77× | 0.50× | 0.54× |
| `stats.chi2.sf(y, 4.0)` | 2.8× | 0.38× | 0.77× | 0.40× | 0.49× |
| `stats.chi2.ppf(u, 4.0)` | 1.79× | 0.35× | 0.66× | 0.31× | 0.33× |
| `stats.f.pdf(y, 4.0, 6.0)` | 3.5× | 0.37× | 0.58× | 0.39× | 0.42× |
| `stats.f.cdf(y, 4.0, 6.0)` | 2.1× | 0.29× | 0.52× | 0.28× | 0.29× |
| `stats.lognorm.pdf(y, 0.5)` | 1.10× | 1.02× | 0.38× | 0.22× | 0.24× |
| `stats.lognorm.cdf(y, 0.5)` | 2.9× | 1.13× | 0.37× | 0.19× | 0.20× |
| `stats.weibull_min.cdf(y, 1.5)` | 3.4× | 1.17× | 0.45× | 0.25× | 0.30× |
| `stats.weibull_min.pdf(y, 1.5)` | 3.7× | 1.16× | 0.34× | 0.19× | 0.21× |
| `stats.cauchy.cdf(x)` | 6.5× | 1.47× | 0.49× | 0.36× | 0.47× |
| `stats.logistic.cdf(x)` | 6.3× | 1.65× | 0.55× | 0.38× | 0.49× |
| `stats.laplace.cdf(x)` | 8.8× | 2.1× | 0.71× | 0.47× | 0.65× |
| `stats.pareto.cdf(w, 2.5)` | 3.8× | 1.47× | 0.34× | 0.18× | 0.21× |
| `stats.gumbel_r.pdf(x)` | 8.3× | 2.2× | 0.41× | 0.22× | 0.27× |
| `stats.invgamma.cdf(y, 2.5)` | 2.7× | 0.34× | 0.75× | 0.42× | 0.43× |
| `stats.genextreme.cdf(x, 0.2)` | 2.4× | 1.59× | 0.52× | 0.29× | 0.31× |
| `stats.vonmises.cdf(x, 2.0)` | 0.33× | 0.03× | 0.03× |  |  |
| `stats.skewnorm.cdf(x, 2.0)` | 13× | 4.8× | 7.3× |  |  |
| `stats.skewnorm.pdf(x, 2.0)` | 7.9× | 1.62× | 0.53× | 0.30× | 0.29× |
| `stats.triang.cdf(u, 0.3)` | 10× | 5.0× | 1.89× | 4.2× | 8.0× |
| `stats.rice.cdf(y, 1.5)` | 1.78× | 0.36× | 0.72× |  |  |
| `stats.nct.cdf(x, 5.0, 1.0)` | 0.19× | 0.04× | 0.07× |  |  |
| `stats.ncx2.cdf(y, 4.0, 1.0)` | 2.4× | 0.36× | 0.65× |  |  |
| `stats.truncnorm.cdf(x, -1.0, 2.0)` | 17× | 1.13× | 1.04× | 0.42× | 0.47× |
| `stats.truncnorm.ppf(u, -1.0, 2.0)` | 6.4× | 0.48× | 0.50× | 0.26× | 0.26× |
| `stats.johnsonsu.cdf(x, 1.0, 2.0)` | 2.8× | 0.96× | 0.35× | 0.21× | 0.20× |
| `stats.genpareto.cdf(y, 0.2)` | 3.5× | 1.87× | 0.75× | 0.47× | 0.44× |
| `stats.maxwell.cdf(y)` | 1.90× | 0.49× | 0.85× | 0.65× | 0.66× |
| `stats.rayleigh.cdf(y)` | 6.4× | 1.96× | 0.61× | 0.42× | 0.57× |
| `stats.hypsecant.cdf(x)` | 6.1× | 1.42× | 0.30× | 0.24× | 0.22× |
| `stats.studentized_range.cdf(w, 3.0, 10.0)` | 0.84× |  |  |  |  |
| `stats.powerlaw.cdf(u, 2.0)` | 3.7× | 1.79× | 0.45× | 0.30× | 0.38× |
| `stats.invgauss.cdf(y, 1.0)` | 3.9× | 1.50× | 0.66× | 0.40× | 0.46× |
| `stats.erlang.cdf(y, 3)` | 2.5× | 0.37× | 0.83× | 0.52× | 0.53× |
| `stats.binom.pmf(k, 40, 0.3)` | 2.2× | 3.7× | 5.6× | 6.3× | 7.3× |
| `stats.binom.cdf(k, 40, 0.3)` | 2.3× | 3.3× | 4.9× | 5.9× | 6.3× |
| `stats.binom.ppf(u, 40, 0.3)` | 0.56× | 0.24× | 0.41× | 0.21× | 0.20× |
| `stats.poisson.pmf(k, 4.0)` | 5.5× | 3.6× | 2.8× | 3.2× | 3.4× |
| `stats.poisson.cdf(k, 4.0)` | 5.9× | 5.5× | 5.8× | 6.1× | 6.7× |
| `stats.poisson.ppf(u, 4.0)` | 6.3× | 2.2× | 4.6× | 2.7× | 2.8× |
| `stats.geom.pmf(k, 0.3)` | 3.8× | 2.5× | 1.30× | 1.23× | 1.60× |
| `stats.geom.cdf(k, 0.3)` | 4.4× | 2.8× | 1.31× | 1.31× | 2.2× |
| `stats.nbinom.pmf(k, 5, 0.3)` | 2.8× | 3.8× | 4.6× | 5.2× | 5.4× |
| `stats.nbinom.cdf(k, 5, 0.3)` | 3.0× | 3.4× | 4.1× | 4.6× | 4.9× |
| `stats.hypergeom.pmf(k, 60, 20, 30)` | 1.26× | 1.46× | 1.86× | 2.1× | 2.8× |
| `stats.hypergeom.cdf(k, 60, 20, 30)` | 1.23× | 1.91× | 3.7× | 4.7× | 5.0× |
| `stats.randint.cdf(k, 2, 20)` | 2.3× | 1.90× | 1.19× | 1.28× | 1.56× |
| `stats.bernoulli.pmf(k, 0.3)` | 3.2× | 1.90× | 0.91× | 1.01× | 1.18× |
| `stats.zipf.pmf(k, 2.5)` | 3.7× | 2.4× | 1.13× | 1.04× | 1.49× |
| `stats.multivariate_normal.pdf(P, xp.zeros(3), 2.0)` | 0.76× | 0.76× | 0.94× | 1.21× | 1.05× |
| `stats.multivariate_normal.logpdf(P, xp.zeros(3), xp.eye(3))` | 0.68× | 0.75× | 0.95× | 1.27× | 1.00× |
| `stats.multivariate_t.pdf(P, xp.zeros(3), xp.eye(3), 5.0)` | 0.71× | 0.71× | 0.96× | 1.24× | 1.11× |
| `stats.describe(x)` | 4.9× | 5.6× | 7.0× | 6.1× | 14× |
| `stats.skew(x)` | 7.2× | 7.3× | 8.4× | 9.2× | 19× |
| `stats.kurtosis(x)` | 6.7× | 7.7× | 7.6× | 8.6× | 14× |
| `stats.moment(x, 3)` | 5.0× | 5.3× | 7.2× | 8.3× | 19× |
| `stats.zscore(x)` | 2.9× | 2.8× | 0.99× | 0.98× | 1.37× |
| `stats.gmean(y)` | 8.8× | 7.4× | 3.0× | 0.13× | 0.09× |
| `stats.hmean(y)` | 7.3× | 7.7× | 4.4× | 1.53× | 1.99× |
| `stats.pmean(y, 3)` | 7.0× | 4.9× | 1.32× | 0.18× | 0.17× |
| `stats.sem(x)` | 10× | 11× | 6.6× | 1.80× | 2.1× |
| `stats.variation(y)` | 13× | 12× | 7.9× | 2.5× | 2.5× |
| `stats.iqr(x)` | 11× | 9.6× | 3.6× | 1.06× | 0.75× |
| `stats.mode(k)` | 4.8× | 4.3× | 2.3× | 0.62× | 0.35× |
| `stats.median_abs_deviation(x)` | 9.5× | 8.8× | 4.4× | 2.8× | 2.1× |
| `stats.entropy(u)` | 8.3× | 6.2× | 2.7× | 0.24× | 0.23× |
| `stats.trim_mean(x, 0.1)` | 9.8× | 7.8× | 4.4× | 1.85× | 1.56× |
| `stats.tmean(x)` | 6.8× | 5.5× | 2.5× | 0.73× | 0.58× |
| `stats.tstd(x)` | 13× | 11× | 5.6× | 1.55× | 1.41× |
| `stats.gstd(y)` | 1.89× | 1.92× | 1.44× | 0.74× | 1.48× |
| `stats.kstat(x)` | 5.7× | 4.9× | 1.59× | 0.67× | 1.22× |
| `stats.circmean(y)` | 5.8× | 3.6× | 1.21× | 0.43× | 0.43× |
| `stats.circstd(y)` | 7.3× | 4.5× | 1.32× | 0.43× | 0.45× |
| `stats.gzscore(y)` | 2.3× | 2.1× | 0.92× | 0.77× | 1.14× |
| `stats.rankdata(x)` | 3.7× | 2.4× | 1.41× | 2.0× | 1.56× |
| `stats.rankdata(k)` | 2.3× | 2.2× | 1.76× | 2.0× | 1.45× |
| `stats.rankdata(x, "min")` | 3.4× | 2.2× | 1.31× | 1.95× | 1.57× |
| `stats.percentileofscore(x, 0.5)` | 1.00× | 1.05× | 1.19× | 1.75× | 2.7× |
| `stats.scoreatpercentile(x, 30.0)` | 0.48× | 0.59× | 0.82× | 1.40× | 1.64× |
| `stats.quantile(x, 0.3)` | 8.5× | 6.8× | 2.9× | 1.05× | 0.91× |
| `stats.sigmaclip(x)` | 2.3× | 2.7× | 1.96× | 1.47× | 4.4× |
| `stats.boxcox(y)` | 14× | 6.1× | 2.1× | 0.16× | 0.21× |
| `stats.boxcox_llf(0.5, y)` | 13× | 6.4× | 2.4× | 0.21× | 0.23× |
| `stats.boxcox_normmax(y)` | 6.4× | 3.1× | 0.76× | 0.43× | 0.67× |
| `stats.yeojohnson(x)` | 5.0× | 3.9× | 1.36× | 0.12× | 0.11× |
| `stats.differential_entropy(x)` | 9.9× | 6.2× | 2.6× | 1.15× | 1.35× |
| `stats.cumfreq(x)` | 1.32× | 1.82× | 4.9× | 7.6× | 10× |
| `stats.relfreq(x)` | 1.09× | 1.55× | 5.0× | 8.3× | 10× |
| `stats.obrientransform(x, y)` | 1.48× | 1.53× | 1.11× | 0.81× | 1.89× |
| `stats.trimboth(x, 0.1)` | 0.58× | 0.91× | 7.4× | 6.4× | 4.3× |
| `stats.pearsonr(x, y)` | 3.7× | 3.6× | 0.89× | 1.66× | 0.90× |
| `stats.spearmanr(x, y)` | 4.2× | 1.56× | 1.59× | 1.99× | 1.58× |
| `stats.kendalltau(x, y)` | 5.6× | 1.80× | 0.57× | 0.52× | 0.69× |
| `stats.kendalltau(k, x)` | 5.1× | 2.1× | 0.62× | 0.50× | 0.66× |
| `stats.weightedtau(x, y)` | 3.5× | 3.4× | 3.2× | 3.3× |  |
| `stats.linregress(x, y)` | 5.6× | 5.1× | 1.81× | 1.71× | 0.76× |
| `stats.theilslopes(x, y)` | 7.4× | 3.6× |  |  |  |
| `stats.siegelslopes(x, y)` | 5.9× | 1.98× |  |  |  |
| `stats.pointbiserialr(x > 0, y)` | 5.8× | 5.5× | 1.56× | 1.85× | 1.05× |
| `stats.somersd(k, x)` | 39× | 573× |  |  |  |
| `stats.chatterjeexi(x, y)` | 8.7× | 4.0× | 1.78× | 2.0× | 1.78× |
| `stats.ttest_1samp(x, 0.1)` | 6.5× | 6.0× | 4.8× | 1.91× | 2.0× |
| `stats.ttest_ind(x, y)` | 12× | 11× | 2.4× | 1.67× | 2.1× |
| `stats.ttest_ind(x, y, equal_var=False)` | 11× | 10× | 2.8× | 1.69× | 2.0× |
| `stats.ttest_rel(x, y)` | 5.2× | 4.9× | 4.0× | 1.25× | 1.99× |
| `stats.f_oneway(x, y, u)` | 8.6× | 6.8× | 3.5× | 1.80× | 0.78× |
| `stats.alexandergovern(x, y)` | 13× | 12× | 6.3× | 2.4× | 2.7× |
| `stats.kruskal(x, y, u)` | 7.1× | 2.8× | 1.32× | 1.31× | 0.75× |
| `stats.mannwhitneyu(x, y)` | 8.1× | 3.4× | 1.32× | 1.34× | 0.67× |
| `stats.wilcoxon(x, y)` | 8.3× | 5.1× | 1.95× | 1.50× | 1.13× |
| `stats.ranksums(x, y)` | 7.5× | 4.3× | 1.69× | 1.89× | 0.76× |
| `stats.friedmanchisquare(x, y, u)` | 6.4× | 3.0× | 0.68× | 0.59× | 0.80× |
| `stats.bartlett(x, y)` | 11× | 10× | 2.9× | 2.1× | 2.3× |
| `stats.levene(x, y)` | 8.6× | 7.3× | 2.0× | 2.4× | 1.92× |
| `stats.fligner(x, y)` | 8.0× | 4.1× | 0.92× | 0.95× | 0.58× |
| `stats.ansari(x, y)` | 6.8× | 2.9× | 1.27× | 1.14× | 0.71× |
| `stats.mood(x, y)` | 6.5× | 3.1× | 1.31× | 1.25× | 0.68× |
| `stats.brunnermunzel(x, y)` | 7.3× | 3.8× | 1.91× | 2.0× | 1.00× |
| `stats.normaltest(x)` | 14× | 11× | 7.9× | 10× | 16× |
| `stats.skewtest(x)` | 12× | 11× | 6.9× | 7.7× | 14× |
| `stats.kurtosistest(x)` | 12× | 11× | 7.1× | 7.8× | 16× |
| `stats.jarque_bera(x)` | 13× | 12× | 12× | 14× | 29× |
| `stats.shapiro(x)` | 7.5× | 4.6× |  |  |  |
| `stats.anderson(x)` | 8.5× | 3.1× | 1.07× | 0.81× | 0.85× |
| `stats.ks_1samp(x, stats.norm.cdf)` | 5.3× | 4.2× | 0.85× | 0.81× | 0.73× |
| `stats.ks_2samp(x, y)` | 6.8× | 5.6× | 3.3× | 1.05× | 1.14× |
| `stats.kstest(x, "norm")` | 5.0× | 4.1× | 0.86× | 0.65× | 0.66× |
| `stats.cramervonmises(x, "norm")` | 9.0× | 13× | 4.4× | 1.71× |  |
| `stats.cramervonmises_2samp(x, y)` | 11× | 8.2× | 3.3× |  |  |
| `stats.epps_singleton_2samp(x, y)` | 8.6× | 5.9× | 1.80× | 1.24× | 1.40× |
| `stats.chisquare(y)` | 3.0× | 2.9× | 2.4× | 0.91× | 1.39× |
| `stats.power_divergence(y)` | 3.0× | 2.9× | 2.4× | 0.98× | 1.38× |
| `stats.tukey_hsd(x, y, u)` | 8.9× | 0.91× | 6.5× | 0.20× | 0.10× |
| `stats.median_test(x, y)` | 4.9× | 4.5× | 2.9× | 1.85× | 1.06× |
| `stats.combine_pvalues(u)` | 7.5× | 5.9× | 2.4× | 0.22× | 0.47× |
| `stats.false_discovery_control(u)` | 4.1× | 2.8× | 1.29× | 2.0× | 1.59× |
| `stats.wasserstein_distance(x, y)` | 1.62× | 1.41× | 1.36× | 1.66× | 1.59× |
| `stats.energy_distance(x, y)` | 1.38× | 1.23× | 1.21× | 1.55× | 1.49× |
| `stats.ecdf(x).cdf.quantiles` | 2.6× | 2.2× | 1.16× | 1.03× | 1.04× |
| `stats.binned_statistic(x, y)` | 0.90× | 1.09× | 1.43× | 1.59× | 1.85× |
| `stats.binned_statistic(x, y, "median")` | 0.91× | 1.03× | 1.80× | 1.65× | 2.9× |
| `stats.binned_statistic_2d(x, y, u)` | 0.96× | 1.06× | 1.21× | 1.26× | 1.48× |
| `stats.gaussian_kde(x)(x[:100])` | 1.65× | 0.08× | 0.71× | 1.13× | 1.11× |
| `stats.gaussian_kde(x)(x)` | 1.67× | 0.11× |  |  |  |
| `stats.directional_stats(P)` | 0.97× | 1.21× | 1.61× | 1.75× | 1.92× |
| `stats.bootstrap((x,), xp.mean, n_resamples=100, vectorized=True)` | 2.4× | 1.24× |  |  |  |
| `stats.qmc.discrepancy(U3)` | 1.01× | 2.2× |  |  |  |
| `stats.qmc.Sobol(3, scramble=False).random(1 << int(math.log2(n)))` | 2.2× | 1.97× | 0.94× | 0.67× | 0.63× |
| `stats.qmc.Halton(3, scramble=False).random(n)` | 1.08× | 1.14× | 1.12× |  |  |
| `stats.qmc.LatinHypercube(3, rng=1).random(n)` | 1.76× | 1.11× | 0.74× | 1.01× | 1.02× |
| `stats.expectile(x, 0.3)` | 26× | 16× | 4.9× | 1.49× | 0.82× |
| `stats.lmoment(x)` | 8.6× | 5.1× | 2.0× | 1.16× | 1.75× |
| `stats.bayes_mvs(x)` | 1.91× | 1.81× | 2.0× | 1.92× | 2.9× |
| `stats.mstats.winsorize(x, 0.1)` | 0.98× | 0.91× | 0.55× | 0.74× | 1.10× |
| `stats.quantile_test(x)` | 8.2× | 5.3× | 3.3× | 2.4× | 2.4× |
| `stats.ppcc_max(x)` | 3.1× | 1.77× |  |  |  |
| `stats.probplot(x)` | 3.8× | 2.8× | 1.02× | 0.43× | 0.62× |
| `stats.ortho_group.rvs(4, size=n // 9, random_state=1)` | 3.2× | 1.38× |  |  |  |
| `stats.wishart.rvs(5, xp.eye(3), size=n // 9, random_state=1)` | 3.1× | 4.2× |  |  |  |
| `stats.anderson_ksamp([x, y], variant="midrank")` | 1.56× | 1.20× | 0.98× |  |  |
| `stats.circvar(y)` | 7.2× | 4.2× | 1.31× | 0.75× | 1.10× |
| `stats.tmax(x)` | 8.9× | 7.7× | 3.3× | 0.54× | 0.33× |
| `stats.tmin(x)` | 9.0× | 7.5× | 3.0× | 0.55× | 0.31× |
| `stats.tvar(x)` | 12× | 11× | 5.6× | 1.54× | 1.58× |
| `stats.tsem(x)` | 12× | 12× | 6.0× | 1.67× | 1.92× |
| `stats.zmap(x, y)` | 2.5× | 2.4× | 0.75× | 0.70× | 1.14× |
| `stats.trim1(x, 0.1)` | 0.56× | 0.92× | 6.3× | 5.4× | 3.5× |
| `stats.yeojohnson_llf(0.5, x)` | 6.1× | 4.1× | 1.47× | 0.64× | 0.94× |
| `stats.yeojohnson_normmax(x)` | 5.1× | 3.8× | 1.43× | 0.54× | 0.35× |
| `stats.spearmanrho(x, y)` | 11× | 6.1× | 2.1× | 2.3× | 1.43× |
| `stats.logrank(y, w)` | 3.4× | 2.3× | 1.29× |  |  |
| `stats.tiecorrect(x)` | 1.03× | 0.96× | 0.48× | 0.41× | 0.53× |
| `stats.contingency.crosstab(k, k)` | 0.94× | 1.09× | 1.70× | 1.32× | 1.48× |
| `stats.qmc.geometric_discrepancy(U3)` | 2.2× | 1.84× |  |  |  |
| `stats.qmc.scale(U3, [0.0, 0.0, 0.0], [1.0, 2.0, 3.0])` | 1.59× | 1.30× | 0.90× | 0.88× | 2.9× |
| `stats.mstats.mquantiles(x)` | 0.70× | 0.70× | 0.80× | 1.26× | 1.44× |
| `stats.mstats.hdquantiles(x)` | 1.72× | 0.56× |  |  |  |
| `stats.mstats.trimmed_mean(x)` | 0.93× | 0.92× | 0.58× | 0.80× | 1.09× |
| `stats.mstats.plotting_positions(x)` | 0.73× | 0.74× | 0.53× | 0.77× | 1.14× |
| `stats.uniform_direction.rvs(3, size=n // 3, random_state=1)` | 4.7× | 3.3× | 1.71× | 1.41× | 1.47× |
| `stats.special_ortho_group.rvs(4, size=n // 9, random_state=1)` | 2.5× | 1.12× |  |  |  |
| `stats.unitary_group.rvs(4, size=n // 9, random_state=1)` | 2.0× | 0.73× |  |  |  |
| `stats.wasserstein_distance_nd(P, P + 0.1)` | 1.51× |  |  |  |  |
| `stats.alpha.pdf(u, 3.570477051665046)` | 0.66× | 0.19× | 0.47× | 1.24× | 1.80× |
| `stats.alpha.cdf(u, 3.570477051665046)` | 2.2× | 0.21× | 0.66× | 1.43× | 1.77× |
| `stats.anglit.pdf(u)` | 8.8× | 2.5× | 1.12× | 3.0× | 4.5× |
| `stats.anglit.cdf(u)` | 9.2× | 2.7× | 1.25× | 3.2× | 6.1× |
| `stats.arcsine.pdf(u)` | 10× | 3.1× | 1.04× | 2.5× | 5.5× |
| `stats.arcsine.cdf(u)` | 7.2× | 1.79× | 0.61× | 1.50× | 2.2× |
| `stats.argus.pdf(u, 1.0)` | 3.5× | 0.43× |  |  |  |
| `stats.argus.cdf(u, 1.0)` | 2.4× | 0.50× |  |  |  |
| `stats.betaprime.pdf(u, 5, 6)` | 0.63× | 0.30× | 0.72× | 1.80× | 2.2× |
| `stats.betaprime.cdf(u, 5, 6)` | 3.1× | 0.66× | 1.04× | 1.67× | 1.97× |
| `stats.bradford.pdf(u, 0.29891359763170633)` | 4.2× | 2.2× | 0.82× | 2.4× | 4.6× |
| `stats.bradford.cdf(u, 0.29891359763170633)` | 3.7× | 1.99× | 0.69× | 2.3× | 5.3× |
| `stats.burr.pdf(u, 10.5, 4.3)` | 5.0× | 1.58× |  |  |  |
| `stats.burr.cdf(u, 10.5, 4.3)` | 2.6× | 0.98× |  |  |  |
| `stats.burr12.pdf(u, 10, 4)` | 3.2× | 0.23× | 0.72× | 2.2× | 3.0× |
| `stats.burr12.cdf(u, 10, 4)` | 2.9× | 1.03× | 0.75× | 1.71× | 2.4× |
| `stats.chi.pdf(u, 78)` | 3.7× | 0.26× | 0.70× | 1.72× | 2.3× |
| `stats.chi.cdf(u, 78)` | 2.5× | 0.27× | 1.03× | 2.1× | 2.7× |
| `stats.cosine.pdf(u)` | 8.1× | 2.5× | 0.82× | 2.7× | 4.5× |
| `stats.cosine.cdf(u)` | 6.2× | 1.62× | 0.79× | 2.1× | 3.5× |
| `stats.crystalball.pdf(u, 2.0, 3.0)` | 5.8× | 0.45× |  |  |  |
| `stats.crystalball.cdf(u, 2.0, 3.0)` | 5.9× | 0.48× |  |  |  |
| `stats.dgamma.pdf(u, 1.1023326088288166)` | 3.6× | 1.16× | 0.71× | 1.67× | 2.4× |
| `stats.dgamma.cdf(u, 1.1023326088288166)` | 3.0× | 0.42× | 1.42× | 2.8× | 4.1× |
| `stats.dpareto_lognorm.pdf(u, 3, 1.2, 1.5, 2)` | 3.2× | 0.47× |  |  |  |
| `stats.dpareto_lognorm.cdf(u, 3, 1.2, 1.5, 2)` | 9.0× | 1.16× |  |  |  |
| `stats.dweibull.pdf(u, 2.0685080649914673)` | 3.6× | 1.24× | 0.58× | 1.47× | 2.4× |
| `stats.dweibull.cdf(u, 2.0685080649914673)` | 3.9× | 1.48× | 0.60× | 1.54× | 2.4× |
| `stats.exponnorm.pdf(u, 1.5)` | 6.6× | 2.0× | 1.15× | 2.7× | 3.9× |
| `stats.exponnorm.cdf(u, 1.5)` | 6.2× | 1.35× | 1.13× | 2.6× | 3.7× |
| `stats.exponpow.pdf(u, 2.697119160358469)` | 3.7× | 1.27× | 0.58× | 1.63× | 2.1× |
| `stats.exponpow.cdf(u, 2.697119160358469)` | 3.0× | 1.03× | 0.70× | 1.57× | 2.2× |
| `stats.exponweib.pdf(u, 2.8923945291034436, 1.9505288745913174)` | 3.2× | 0.28× | 0.75× | 1.95× | 2.7× |
| `stats.exponweib.cdf(u, 2.8923945291034436, 1.9505288745913174)` | 2.7× | 0.89× | 0.63× | 1.27× | 1.75× |
| `stats.fatiguelife.pdf(u, 29)` | 0.76× | 0.70× | 0.41× | 1.20× | 2.0× |
| `stats.fatiguelife.cdf(u, 29)` | 4.1× | 2.0× | 1.08× | 2.4× | 4.2× |
| `stats.fisk.pdf(u, 3.085754862225318)` | 6.9× | 2.5× | 0.93× | 2.3× | 3.7× |
| `stats.fisk.cdf(u, 3.085754862225318)` | 3.2× | 0.84× | 0.37× | 0.90× | 1.45× |
| `stats.foldcauchy.pdf(u, 4.716467345583189)` | 5.5× | 1.43× | 0.75× | 1.59× | 2.9× |
| `stats.foldcauchy.cdf(u, 4.716467345583189)` | 5.5× | 1.82× | 0.55× | 1.69× | 3.2× |
| `stats.foldnorm.pdf(u, 1.952125337355587)` | 7.1× | 2.3× | 0.65× | 2.7× | 4.9× |
| `stats.foldnorm.cdf(u, 1.952125337355587)` | 3.1× | 0.32× | 0.89× | 1.67× | 1.99× |
| `stats.gausshyper.pdf(u, 13.7637716041307, 3.118963664868143, 2.514598035018302, 5.1811649903971615)` | 0.77× | 0.24× |  |  |  |
| `stats.gausshyper.cdf(u, 13.7637716041307, 3.118963664868143, 2.514598035018302, 5.1811649903971615)` | 2.5× | 1.86× |  |  |  |
| `stats.genexpon.pdf(u, 9.13259764654189, 16.23195660059063, 3.2819552690843983)` | 3.2× | 1.85× |  |  |  |
| `stats.genexpon.cdf(u, 9.13259764654189, 16.23195660059063, 3.2819552690843983)` | 2.8× | 1.38× |  |  |  |
| `stats.gengamma.pdf(u, 4.4162385429431925, 3.119309167924276)` | 5.7× | 1.87× | 0.96× | 2.5× | 4.0× |
| `stats.gengamma.cdf(u, 4.4162385429431925, 3.119309167924276)` | 3.0× | 0.54× | 1.77× | 3.5× | 4.6× |
| `stats.genhalflogistic.pdf(u, 0.7727472780992932)` | 4.2× | 1.82× |  |  |  |
| `stats.genhalflogistic.cdf(u, 0.7727472780992932)` | 3.8× | 1.91× |  |  |  |
| `stats.genhyperbolic.pdf(u, 0.5, 1.5, -0.5)` | 2.2× | 1.05× |  |  |  |
| `stats.genhyperbolic.cdf(u, 0.5, 1.5, -0.5)` | 3.7× | 3.0× |  |  |  |
| `stats.geninvgauss.pdf(u, 2.3, 1.5)` | 3.0× | 1.35× |  |  |  |
| `stats.geninvgauss.cdf(u, 2.3, 1.5)` | 3.8× | 3.3× |  |  |  |
| `stats.genlogistic.pdf(u, 0.41192440799679475)` | 4.4× | 1.55× | 0.78× | 1.97× | 3.6× |
| `stats.genlogistic.cdf(u, 0.41192440799679475)` | 3.8× | 1.37× | 0.45× | 1.51× | 2.3× |
| `stats.gennorm.pdf(u, 1.2988442399460265)` | 4.0× | 1.48× | 0.82× | 2.2× | 2.9× |
| `stats.gennorm.cdf(u, 1.2988442399460265)` | 7.2× | 3.0× | 9.1× | 23× | 22× |
| `stats.halfgennorm.pdf(u, 0.6748054997000371)` | 3.9× | 1.42× | 0.92× | 2.0× | 3.0× |
| `stats.halfgennorm.cdf(u, 0.6748054997000371)` | 2.7× | 0.35× | 1.19× | 2.2× | 2.3× |
| `stats.gibrat.pdf(u)` | 1.26× | 1.17× | 0.53× | 1.71× | 4.0× |
| `stats.gibrat.cdf(u)` | 5.9× | 1.39× | 0.78× | 1.82× | 2.4× |
| `stats.gompertz.pdf(u, 0.9474371307510525)` | 4.3× | 1.64× | 0.64× | 2.1× | 2.9× |
| `stats.gompertz.cdf(u, 0.9474371307510525)` | 3.7× | 1.47× | 1.01× | 2.4× | 3.0× |
| `stats.gumbel_l.pdf(u)` | 8.1× | 2.2× | 0.47× | 1.62× | 3.6× |
| `stats.gumbel_l.cdf(u)` | 6.1× | 1.77× | 0.62× | 2.0× | 3.7× |
| `stats.halfcauchy.pdf(u)` | 9.0× | 2.7× | 1.05× | 2.7× | 5.0× |
| `stats.halfcauchy.cdf(u)` | 7.1× | 2.2× | 0.60× | 2.1× | 3.3× |
| `stats.halflogistic.pdf(u)` | 6.9× | 1.58× | 0.77× | 1.89× | 2.8× |
| `stats.halflogistic.cdf(u)` | 6.6× | 1.64× | 0.59× | 1.74× | 2.9× |
| `stats.halfnorm.pdf(u)` | 9.4× | 2.6× | 0.70× | 2.2× | 4.6× |
| `stats.halfnorm.cdf(u)` | 7.6× | 2.5× | 1.12× | 2.9× | 5.7× |
| `stats.invweibull.pdf(u, 10.58)` | 0.66× | 0.65× | 0.51× | 1.49× | 1.80× |
| `stats.invweibull.cdf(u, 10.58)` | 3.4× | 1.22× | 0.76× | 1.71× | 2.4× |
| `stats.irwinhall.pdf(u, 10)` | 36× | 46× |  |  |  |
| `stats.irwinhall.cdf(u, 10)` | 94× | 105× |  |  |  |
| `stats.jf_skew_t.pdf(u, 8, 4)` | 3.0× | 0.53× |  |  |  |
| `stats.jf_skew_t.cdf(u, 8, 4)` | 1.97× | 0.45× |  |  |  |
| `stats.johnsonsb.pdf(u, 4.317267509914106, 3.1837781130785063)` | 0.71× | 0.72× | 0.58× | 1.70× | 2.7× |
| `stats.johnsonsb.cdf(u, 4.317267509914106, 3.1837781130785063)` | 2.5× | 0.98× | 0.94× | 1.82× | 2.6× |
| `stats.kappa4.pdf(u, 0.0, 0.0)` | 4.0× | 3.3× |  |  |  |
| `stats.kappa4.cdf(u, 0.0, 0.0)` | 5.8× | 4.7× |  |  |  |
| `stats.kappa3.pdf(u, 1.0)` | 3.7× | 1.14× | 0.60× | 1.05× | 2.0× |
| `stats.kappa3.cdf(u, 1.0)` | 3.3× | 0.97× | 0.58× | 1.09× | 1.74× |
| `stats.ksone.pdf(u, 1000)` | 4.9× | 4.1× |  |  |  |
| `stats.ksone.cdf(u, 1000)` | 5.3× | 4.1× |  |  |  |
| `stats.kstwo.pdf(u, 10)` | 38× | 181× |  |  |  |
| `stats.kstwo.cdf(u, 10)` | 34× | 51× |  |  |  |
| `stats.kstwobign.cdf(u)` | 3.9× | 1.06× | 1.17× | 2.2× | 3.0× |
| `stats.landau.pdf(u)` | 1.26× | 0.12× |  |  |  |
| `stats.landau.cdf(u)` | 1.03× | 0.11× |  |  |  |
| `stats.laplace_asymmetric.pdf(u, 2)` | 4.8× | 2.1× | 0.62× | 1.81× | 4.1× |
| `stats.laplace_asymmetric.cdf(u, 2)` | 4.6× | 1.71× | 0.86× | 2.4× | 4.2× |
| `stats.levy.pdf(u)` | 0.68× | 0.71× | 0.36× | 1.26× | 2.9× |
| `stats.levy.cdf(u)` | 6.1× | 1.49× | 1.04× | 2.5× | 3.7× |
| `stats.levy_l.pdf(u)` | 0.47× | 0.58× | 0.96× | 1.64× | 4.1× |
| `stats.levy_l.cdf(u)` | 6.2× | 3.0× | 0.72× | 3.0× | 5.5× |
| `stats.loggamma.pdf(u, 0.4141193182605212)` | 4.2× | 1.76× | 0.67× | 2.5× | 4.2× |
| `stats.loggamma.cdf(u, 0.4141193182605212)` | 2.2× | 1.68× | 3.2× | 4.4× | 3.4× |
| `stats.loglaplace.pdf(u, 3.2505926592051435)` | 4.7× | 1.96× | 0.73× | 1.89× | 3.8× |
| `stats.loglaplace.cdf(u, 3.2505926592051435)` | 4.6× | 2.0× | 0.79× | 1.89× | 3.9× |
| `stats.loguniform.pdf(u, 0.01, 1.25)` | 3.7× | 1.09× | 0.33× | 1.16× | 1.77× |
| `stats.loguniform.cdf(u, 0.01, 1.25)` | 3.8× | 1.61× | 0.30× | 1.71× | 2.8× |
| `stats.lomax.pdf(u, 1.8771398388773268)` | 4.1× | 1.48× | 0.42× | 1.35× | 2.6× |
| `stats.lomax.cdf(u, 1.8771398388773268)` | 3.6× | 1.38× | 0.89× | 2.2× | 3.2× |
| `stats.mielke.pdf(u, 10.4, 4.6)` | 3.4× | 0.33× | 0.63× | 1.41× | 2.3× |
| `stats.mielke.cdf(u, 10.4, 4.6)` | 2.9× | 0.73× | 0.66× | 1.26× | 2.1× |
| `stats.moyal.pdf(u)` | 8.5× | 2.2× | 0.53× | 2.2× | 3.7× |
| `stats.moyal.cdf(u)` | 6.9× | 2.1× | 0.73× | 2.3× | 4.1× |
| `stats.nakagami.pdf(u, 4.967379486666624)` | 4.3× | 1.54× | 1.12× | 3.0× | 4.5× |
| `stats.nakagami.cdf(u, 4.967379486666624)` | 2.5× | 0.41× | 1.52× | 3.0× | 3.7× |
| `stats.ncf.pdf(u, 27, 27, 0.41578441799226107)` | 2.4× | 0.70× |  |  |  |
| `stats.ncf.cdf(u, 27, 27, 0.41578441799226107)` | 1.61× | 1.18× |  |  |  |
| `stats.norminvgauss.pdf(u, 1.25, 0.5)` | 0.75× | 0.36× |  |  |  |
| `stats.norminvgauss.cdf(u, 1.25, 0.5)` | 14× | 15× |  |  |  |
| `stats.pearson3.pdf(u, 0.1)` | 8.9× | 0.51× | 1.45× | 2.7× | 3.7× |
| `stats.pearson3.cdf(u, 0.1)` | 2.1× | 0.78× | 1.03× | 1.25× | 1.20× |
| `stats.powerlognorm.pdf(u, 2.1413923530064087, 0.44639540782048337)` | 0.70× | 0.20× | 0.61× | 1.55× | 2.4× |
| `stats.powerlognorm.cdf(u, 2.1413923530064087, 0.44639540782048337)` | 2.8× | 0.25× | 0.95× | 2.1× | 2.6× |
| `stats.powernorm.pdf(u, 4.445365225459078)` | 4.0× | 1.16× | 0.58× | 1.39× | 2.2× |
| `stats.powernorm.cdf(u, 4.445365225459078)` | 3.0× | 1.12× | 0.82× | 1.57× | 2.5× |
| `stats.rdist.pdf(u, 1.6)` | 3.8× | 0.46× | 1.47× | 2.5× | 3.7× |
| `stats.rdist.cdf(u, 1.6)` | 2.1× | 0.89× | 1.83× | 3.2× | 3.3× |
| `stats.recipinvgauss.pdf(u, 0.6300426780936912)` | 7.5× | 3.1× |  |  |  |
| `stats.recipinvgauss.cdf(u, 0.6300426780936912)` | 3.3× | 0.26× |  |  |  |
| `stats.reciprocal.pdf(u, 0.01, 1.25)` | 3.8× | 1.15× | 0.33× | 0.99× | 1.73× |
| `stats.reciprocal.cdf(u, 0.01, 1.25)` | 3.9× | 1.68× | 0.42× | 1.41× | 2.5× |
| `stats.rel_breitwigner.pdf(u, 36.545206797050334)` | 5.1× | 2.1× |  |  |  |
| `stats.rel_breitwigner.cdf(u, 36.545206797050334)` | 3.0× | 0.45× |  |  |  |
| `stats.semicircular.pdf(u)` | 9.7× | 2.9× | 1.07× | 2.2× | 5.4× |
| `stats.semicircular.cdf(u)` | 1.95× | 0.26× | 0.29× | 0.42× | 0.64× |
| `stats.skewcauchy.pdf(u, 0.5)` | 7.0× | 2.8× | 1.10× | 2.1× | 5.6× |
| `stats.skewcauchy.cdf(u, 0.5)` | 7.0× | 2.5× | 1.03× | 2.6× | 5.2× |
| `stats.trapezoid.pdf(u, 0.2, 0.8)` | 6.2× | 4.0× | 1.55× | 5.0× | 9.9× |
| `stats.trapezoid.cdf(u, 0.2, 0.8)` | 6.0× | 4.1× | 1.37× | 5.0× | 8.6× |
| `stats.truncexpon.pdf(u, 4.690772545681048)` | 4.1× | 1.73× | 0.60× | 1.78× | 3.7× |
| `stats.truncexpon.cdf(u, 4.690772545681048)` | 3.4× | 1.62× | 0.73× | 2.2× | 4.1× |
| `stats.truncpareto.pdf(u, 1.8, 5.3)` | 1.70× | 1.36× | 0.44× | 1.46× | 3.4× |
| `stats.truncpareto.cdf(u, 1.8, 5.3)` | 1.92× | 1.58× | 0.49× | 2.2× | 4.1× |
| `stats.truncweibull_min.pdf(u, 2.5, 0.25, 1.75)` | 2.3× | 0.22× | 0.49× | 0.86× | 1.30× |
| `stats.truncweibull_min.cdf(u, 2.5, 0.25, 1.75)` | 2.4× | 0.35× | 0.46× | 0.84× | 1.26× |
| `stats.tukeylambda.pdf(u, 3.1321477856738267)` | 1.02× | 0.83× |  |  |  |
| `stats.tukeylambda.cdf(u, 3.1321477856738267)` | 3.2× | 1.31× |  |  |  |
| `stats.vonmises_line.pdf(u, 3.99390425810714)` | 5.7× | 2.2× |  |  |  |
| `stats.vonmises_line.cdf(u, 3.99390425810714)` | 0.37× | 0.07× |  |  |  |
| `stats.wald.pdf(u)` | 0.76× | 0.80× | 0.39× | 1.44× | 3.3× |
| `stats.wald.cdf(u)` | 5.7× | 0.44× | 1.58× | 3.2× | 5.5× |
| `stats.weibull_max.pdf(u, 2.8687961709100187)` | 2.1× | 1.54× | 0.40× | 1.36× | 3.6× |
| `stats.weibull_max.cdf(u, 2.8687961709100187)` | 2.4× | 1.94× | 0.67× | 2.2× | 4.6× |
| `stats.wrapcauchy.pdf(u, 0.031071279018614728)` | 4.6× | 2.1× | 0.86× | 2.3× | 4.9× |
| `stats.wrapcauchy.cdf(u, 0.031071279018614728)` | 6.4× | 2.00× | 0.75× | 1.45× | 2.6× |
| `stats.betabinom.pmf(k, 5, 2.3, 0.63)` | 2.6× | 2.5× |  |  |  |
| `stats.betabinom.cdf(k, 5, 2.3, 0.63)` | 13× | 50× |  |  |  |
| `stats.betanbinom.pmf(k, 5, 9.3, 1)` | 3.1× | 5.7× |  |  |  |
| `stats.betanbinom.cdf(k, 5, 9.3, 1)` | 17× | 83× |  |  |  |
| `stats.boltzmann.pmf(k, 1.4, 19)` | 2.7× | 1.82× | 0.98× | 0.90× | 1.40× |
| `stats.boltzmann.cdf(k, 1.4, 19)` | 3.1× | 2.3× | 1.40× | 1.59× | 2.4× |
| `stats.dlaplace.pmf(k, 0.8)` | 4.0× | 2.3× | 1.16× | 1.46× | 1.83× |
| `stats.dlaplace.cdf(k, 0.8)` | 7.6× | 4.5× | 2.0× | 2.2× | 2.5× |
| `stats.nchypergeom_fisher.pmf(k, 140, 80, 60, 0.5)` | 6.9× | 34× |  |  |  |
| `stats.nchypergeom_fisher.cdf(k, 140, 80, 60, 0.5)` | 88× | 284× |  |  |  |
| `stats.nchypergeom_wallenius.pmf(k, 140, 80, 60, 0.5)` | 10× | 42× |  |  |  |
| `stats.nchypergeom_wallenius.cdf(k, 140, 80, 60, 0.5)` | 85× | 293× |  |  |  |
| `stats.logser.pmf(k, 0.6)` | 4.2× | 2.6× | 1.41× | 1.74× | 1.97× |
| `stats.logser.cdf(k, 0.6)` | 35× | 121× | 201× | 360× |  |
| `stats.planck.pmf(k, 0.51)` | 5.8× | 2.6× | 1.15× | 1.17× | 1.74× |
| `stats.planck.cdf(k, 0.51)` | 6.8× | 3.2× | 1.31× | 1.41× | 1.75× |
| `stats.poisson_binom.pmf(k, [0.1, 0.6, 0.7, 0.8])` | 1.44× | 1.50× |  |  |  |
| `stats.poisson_binom.cdf(k, [0.1, 0.6, 0.7, 0.8])` | 1.39× | 1.53× |  |  |  |
| `stats.skellam.pmf(k, 15, 8)` | 13× | 56× |  |  |  |
| `stats.skellam.cdf(k, 15, 8)` | 4.3× | 11× |  |  |  |
| `stats.zipfian.pmf(k, 0.75, 15)` | 2.4× | 5.4× |  |  |  |
| `stats.zipfian.cdf(k, 0.75, 15)` | 2.7× | 5.2× |  |  |  |
| `stats.yulesimon.pmf(k, 11.0)` | 0.73× | 0.33× | 0.95× | 2.1× | 2.7× |
| `stats.yulesimon.cdf(k, 11.0)` | 5.8× | 4.7× | 4.6× | 4.9× | 5.1× |
| `stats.nhypergeom.pmf(k, 20, 7, 1)` | 3.0× | 3.9× |  |  |  |
| `stats.nhypergeom.cdf(k, 20, 7, 1)` | 21× | 122× |  |  |  |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `stats.skew(I, axis=1)` | 7.5× | 7.6× | 8.3× | 11× | 42× |
| `stats.zscore(I, axis=1)` | 2.9× | 2.8× | 1.28× | 2.2× | 3.6× |
| `stats.chi2_contingency(xp.abs(I) + 1)` | 16× | 6.9× | 1.58× | 0.68× | 0.54× |
| `stats.page_trend_test(xp.abs(I))` | 3.5× | 2.1× |  |  |  |
| `stats.permutation_test((x, y), lambda a, b, axis: a.mean(axis) - b.mean(axis), n_resamples=100, vectorized=True)` | 1.24× | 1.15× |  |  |  |
| `stats.contingency.expected_freq(xp.abs(I) + 1)` | 1.00× | 1.06× | 1.17× | 1.33× | 2.6× |
| `stats.contingency.margins(I)` | 1.75× | 1.77× | 1.66× | 1.44× | 1.34× |

| call | one size |
|---|---:|
| `stats.norm.entropy()` | 0.54× |
| `stats.dirichlet.pdf(xp.asarray([0.2, 0.3, 0.5]), [1.0, 2.0, 3.0])` | 0.79× |
| `stats.fisher_exact(TWO)` | 27× |
| `stats.barnard_exact(TWO)` | 12× |
| `stats.boschloo_exact(TWO)` | 14× |
| `stats.binomtest(7, 20, 0.4)` | 6.3× |
| `stats.poisson_means_test(12, 100, 20, 90)` | 1.22× |
| `stats.random_correlation.rvs([0.5, 0.8, 1.2, 1.5], random_state=1)` | 2.8× |
| `stats.ttest_ind_from_stats(1.0, 2.0, 20, 1.5, 2.5, 30)` | 1.22× |
| `stats.multinomial.pmf([3, 4, 5], 12, [0.2, 0.3, 0.5])` | 0.29× |
| `stats.multivariate_hypergeom.pmf([3, 4, 5], [10, 10, 10], 12)` | 0.62× |
| `stats.matrix_normal.pdf(xp.eye(3), xp.zeros((3, 3)))` | 0.85× |
| `stats.multivariate_normal.cdf([0.2, 0.3, 0.5], xp.zeros(3), xp.eye(3) + 0.5)` | 1.02× |
| `stats.contingency.odds_ratio(TWO)` | 0.86× |
| `stats.contingency.relative_risk(7, 20, 3, 15)` | 0.60× |
| `stats.contingency.association(TWO)` | 14× |
| `stats.random_table.pmf(TWO, [9, 12], [10, 11])` | 0.76× |
| `stats.vonmises_fisher.pdf([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0)` | 1.63× |

## signal

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `signal.convolve(x, h)` | 4.0× | 3.3× | 1.72× | 0.85× | 1.22× |
| `signal.convolve(x, h, method="direct")` | 2.2× | 1.95× | 1.39× | 0.77× | 1.34× |
| `signal.correlate(x, h)` | 4.5× | 3.8× | 1.94× | 0.93× | 1.48× |
| `signal.lfilter(ba[0], ba[1], x)` | 0.72× | 0.85× | 0.96× | 1.01× | 0.94× |
| `signal.lfilter(h, 1.0, x)` | 2.2× | 2.1× | 1.55× | 1.86× | 1.32× |
| `signal.sosfilt(sos, x)` | 3.0× | 1.97× | 1.05× | 0.89× | 0.84× |
| `signal.filtfilt(ba[0], ba[1], xx)` | 11× | 6.4× | 1.78× | 1.13× | 0.94× |
| `signal.sosfiltfilt(sos, xx)` | 18× | 13× | 2.7× | 1.33× | 1.02× |
| `signal.savgol_filter(xx, 7, 2)` | 8.9× | 8.9× | 4.8× | 1.37× | 0.57× |
| `signal.medfilt(x, 5)` | 3.6× | 1.63× | 1.09× | 2.2× | 2.3× |
| `signal.wiener(x, 5)` | 11× | 6.3× | 1.67× | 1.13× | 1.11× |
| `signal.order_filter(x, xp.ones(5), 2)` | 3.2× | 1.35× | 1.18× | 2.0× | 2.5× |
| `signal.detrend(x)` | 17× | 12× | 5.6× | 5.1× | 6.8× |
| `signal.detrend(x, type="constant")` | 2.2× | 2.1× | 1.34× | 1.18× | 0.74× |
| `signal.decimate(xx, 2)` | 29× | 21× | 4.8× | 1.16× | 0.68× |
| `signal.resample_poly(x, 3, 2)` | 5.6× | 3.8× | 1.94× | 1.47× | 1.27× |
| `signal.upfirdn(h, x, 3, 2)` | 2.6× | 2.3× | 2.2× | 2.1× | 1.62× |
| `signal.find_peaks(x)` | 1.26× | 1.01× | 1.14× | 0.62× | 0.56× |
| `signal.find_peaks(x, prominence=0.5, width=1)` | 1.45× | 1.18× | 0.94× | 0.81× | 0.71× |
| `signal.argrelextrema(x, xp.greater)` | 0.89× | 0.81× | 0.59× | 0.60× | 0.77× |
| `signal.argrelmax(x)` | 0.88× | 0.80× | 0.58× | 0.63× | 0.79× |
| `signal.peak_prominences(x, signal.argrelmax(x)[0])` | 0.65× | 0.43× | 0.49× | 0.46× | 0.48× |
| `signal.find_peaks_cwt(x, [1, 2, 3])` | 22× | 8.2× |  |  |  |
| `signal.lsim(([1.0], [1.0, 2.0, 3.0]), x, ti)` | 6.5× | 25× | 59× | 87× | 95× |
| `signal.periodogram(x)` | 5.0× | 4.5× | 4.1× | 3.1× | 3.0× |
| `signal.welch(xx)` | 5.1× | 5.4× | 4.5× | 4.4× | 4.7× |
| `signal.csd(xx, xx)` | 4.7× | 5.3× | 4.6× | 4.4× | 3.8× |
| `signal.coherence(xx, xx)` | 4.5× | 5.0× | 5.8× | 4.2× | 4.6× |
| `signal.spectrogram(xx)` | 3.7× | 2.8× | 1.11× | 0.81× | 0.78× |
| `signal.lombscargle(s, x, w[:100])` | 1.62× | 0.42× | 1.79× | 4.1× |  |
| `signal.get_window("hann", n)` | 5.1× | 2.2× | 1.28× | 1.28× | 1.72× |
| `signal.windows.kaiser(n, 5.0)` | 3.9× | 2.3× | 2.1× | 2.2× | 2.2× |
| `signal.windows.hamming(n)` | 7.4× | 2.2× | 1.26× | 1.25× | 1.73× |
| `signal.windows.dpss(n, 3)` | 1.64× | 1.01× |  |  |  |
| `signal.windows.gaussian(n, 3.0)` | 2.7× | 1.25× | 0.74× | 0.79× | 0.98× |
| `signal.windows.tukey(n)` | 9.6× | 2.6× | 1.00× | 0.89× | 1.23× |
| `signal.chirp(s, 1.0, 5.0, 10.0)` | 2.2× | 1.18× | 0.93× | 1.17× | 1.19× |
| `signal.square(x)` | 11× | 7.1× | 6.8× | 6.0× | 4.5× |
| `signal.sawtooth(x)` | 13× | 8.1× | 5.5× | 5.0× | 4.6× |
| `signal.gausspulse(x)` | 1.53× | 1.06× | 0.95× | 1.00× | 1.06× |
| `signal.unit_impulse(n)` | 0.37× | 0.39× | 0.59× | 0.90× | 1.00× |
| `signal.deconvolve(x + 9, h + 9)` | 6.1× |  |  |  |  |
| `signal.cspline1d(x)` | 32× | 17× | 9.9× | 6.4× | 5.7× |
| `signal.qspline1d(x)` | 31× | 17× | 9.5× | 7.1× | 5.6× |
| `signal.cspline1d_eval(x, u * 5)` | 34× | 16× | 8.9× | 9.3× | 9.5× |
| `signal.gauss_spline(x, 3)` | 2.1× | 1.14× | 0.65× | 0.78× | 0.73× |
| `signal.czt(x)` | 2.8× | 1.44× | 1.34× | 1.53× | 1.94× |
| `signal.symiirorder1(x, 0.5, 0.1)` | 16× | 4.8× | 1.69× | 1.31× | 1.21× |
| `signal.vectorstrength(s, 1.0)` | 5.6× | 2.9× | 1.78× | 1.71× | 1.95× |
| `signal.hilbert(x)` | 4.2× | 0.95× | 0.42× | 0.50× | 1.19× |
| `signal.fftconvolve(x, x)` | 5.3× | 2.1× | 1.07× | 1.14× | 1.35× |
| `signal.oaconvolve(x, h)` | 6.0× | 2.6× | 0.64× | 0.52× | 0.71× |
| `signal.resample(x, n // 2 + 1)` | 3.0× | 1.39× | 0.88× | 0.87× | 1.81× |
| `signal.choose_conv_method(x, h)` | 5.6× | 5.9× | 5.8× | 5.8× | 5.8× |
| `signal.windows.blackman(n)` | 6.4× | 1.84× | 1.17× | 1.27× | 1.50× |
| `signal.windows.chebwin(n, 100)` | 5.7× | 1.47× |  |  |  |
| `signal.correlation_lags(n, 5)` | 0.76× | 0.75× | 0.67× | 0.66× | 0.82× |
| `signal.whittaker_henderson(10 * xp.sin(20 * s) + x)` | 7.7× | 1.86× | 1.20× | 0.63× |  |
| `signal.argrelmin(x)` | 0.92× | 0.81× | 0.59× | 0.64× | 0.75× |
| `signal.envelope(x)` | 5.1× | 2.3× | 0.74× | 0.77× | 1.04× |
| `signal.peak_widths(x, signal.argrelmax(x)[0])` | 0.48× | 0.27× | 0.28× | 0.28× | 0.27× |
| `signal.qspline1d_eval(x, u * 5)` | 29× | 12× | 5.4× | 5.0× | 5.3× |
| `signal.stft(xx)` | 2.4× | 1.85× | 0.67× | 0.45× | 0.46× |
| `signal.istft(signal.stft(xx)[2])` | 2.3× | 1.86× | 1.00× | 0.70× | 0.77× |
| `signal.sweep_poly(s, xp.asarray([1.0, 2.0, 3.0]))` | 4.0× | 1.57× | 0.96× | 1.09× | 1.11× |
| `signal.symiirorder2(x, 0.5, 0.3)` | 16× | 8.0× | 2.3× | 1.41× | 1.22× |
| `signal.zoom_fft(x, 0.3)` | 2.6× | 1.41× | 1.36× | 1.53× | 2.2× |
| `signal.windows.boxcar(n)` | 2.2× | 2.4× | 1.87× | 1.54× | 1.05× |
| `signal.windows.parzen(n)` | 13× | 8.8× | 6.0× | 6.3× | 6.5× |
| `signal.windows.bohman(n)` | 7.1× | 2.2× | 1.36× | 1.48× | 1.70× |
| `signal.windows.nuttall(n)` | 5.5× | 1.67× | 1.14× | 1.28× | 1.30× |
| `signal.windows.blackmanharris(n)` | 5.5× | 1.66× | 1.15× | 1.27× | 1.27× |
| `signal.windows.flattop(n)` | 5.2× | 1.57× | 1.11× | 1.20× | 1.27× |
| `signal.windows.barthann(n)` | 3.7× | 1.39× | 0.98× | 1.07× | 1.41× |
| `signal.windows.hann(n)` | 7.4× | 2.2× | 1.27× | 1.32× | 1.73× |
| `signal.windows.triang(n)` | 4.3× | 1.51× | 0.47× | 0.41× | 0.72× |
| `signal.windows.cosine(n)` | 2.3× | 1.17× | 0.93× | 0.95× | 1.14× |
| `signal.windows.bartlett(n)` | 6.4× | 3.5× | 1.87× | 2.1× | 3.5× |
| `signal.windows.kaiser_bessel_derived(2 * n, 5.0)` | 6.0× | 2.6× | 2.1× | 2.0× | 2.1× |
| `signal.windows.general_gaussian(n, 1.5, 7.0)` | 1.55× | 0.59× | 0.42× | 0.42× | 0.58× |
| `signal.windows.general_cosine(n, [0.5, 0.3, 0.2])` | 5.8× | 1.82× | 1.18× | 1.25× | 1.56× |
| `signal.windows.general_hamming(n, 0.6)` | 7.1× | 2.2× | 1.27× | 1.32× | 1.70× |
| `signal.windows.exponential(n)` | 2.8× | 1.09× | 1.18× | 0.79× | 1.01× |
| `signal.windows.taylor(n)` | 16× | 3.1× | 1.09× | 1.00× | 1.31× |
| `signal.windows.lanczos(n)` | 5.3× | 1.28× | 0.54× | 0.52× | 0.76× |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `signal.convolve2d(I, H)` | 0.85× | 2.5× | 5.4× | 5.5× | 3.9× |
| `signal.correlate2d(I, H)` | 0.74× | 2.2× | 4.9× | 5.3× | 3.4× |
| `signal.lfilter(ba[0], ba[1], I, axis=0)` | 0.74× | 1.02× | 1.03× | 0.89× | 1.10× |
| `signal.medfilt2d(I, 3)` | 1.12× | 1.12× | 1.84× | 3.3× | 3.6× |
| `signal.sepfir2d(I, h, h)` | 0.22× | 0.64× | 0.91× | 0.99× | 1.13× |
| `signal.wiener(I, 3)` | 13× | 16× | 1.13× | 1.38× | 1.54× |
| `signal.hilbert2(I)` | 2.8× | 0.89× | 0.35× | 0.84× | 0.84× |
| `signal.cspline2d(I)` |  | 5.6× | 1.83× | 1.39× | 1.44× |
| `signal.qspline2d(I)` | 21× | 5.8× | 1.82× | 1.37× | 1.42× |

| call | one size |
|---|---:|
| `signal.lfilter_zi(*ba)` | 24× |
| `signal.savgol_coeffs(7, 2)` | 12× |
| `signal.butter(4, 0.3)` | 6.2× |
| `signal.butter(4, 0.3, output="sos")` | 13× |
| `signal.cheby1(4, 1, 0.3)` | 5.8× |
| `signal.cheby2(4, 40, 0.3)` | 8.2× |
| `signal.ellip(4, 1, 40, 0.3)` | 8.9× |
| `signal.bessel(4, 0.3)` | 10× |
| `signal.iirnotch(0.3, 30)` | 2.4× |
| `signal.buttord(0.2, 0.3, 3, 40)` | 3.3× |
| `signal.firwin(65, 0.3)` | 4.8× |
| `signal.firwin2(65, [0, 0.5, 1], [1, 1, 0])` | 2.6× |
| `signal.firls(65, [0, 0.3, 0.4, 1], [1, 1, 0, 0])` | 3.5× |
| `signal.remez(65, [0, 0.1, 0.2, 0.5], [1, 0])` | 0.79× |
| `signal.freqz(*ba)` | 2.4× |
| `signal.freqz_sos(sos)` | 2.4× |
| `signal.group_delay(ba)` | 2.0× |
| `signal.minimum_phase(h)` | 1.55× |
| `signal.tf2zpk(*ba)` | 3.7× |
| `signal.zpk2tf(*signal.butter(4, 0.3, output="zpk"))` | 6.4× |
| `signal.tf2sos(*ba)` | 11× |
| `signal.sos2tf(sos)` | 9.0× |
| `signal.tf2ss(*ba)` | 4.0× |
| `signal.cont2discrete(signal.tf2ss([1.0], [1.0, 2.0, 3.0]), 0.1)` | 2.7× |
| `signal.step(([1.0], [1.0, 2.0, 3.0]))` | 4.5× |
| `signal.impulse(([1.0], [1.0, 2.0, 3.0]))` | 3.8× |
| `signal.bode(([1.0], [1.0, 2.0, 3.0]))` | 3.1× |
| `signal.residue(*ba)` | 25× |
| `signal.max_len_seq(5)` | 4.5× |
| `signal.invres([1.0, 2.0], [-1.0, -2.0], [])` | 14× |
| `signal.unique_roots([1.0, 1.0, 2.0])` | 8.8× |
| `signal.place_poles(PA, PB, [-1.0, -2.0])` | 4.0× |
| `signal.iirfilter(4, 0.3, btype="lowpass")` | 6.3× |
| `signal.iirdesign(0.2, 0.3, 1, 40)` | 5.8× |
| `signal.iirpeak(0.3, 30)` | 2.5× |
| `signal.iircomb(0.25, 30)` | 7.5× |
| `signal.cheb1ord(0.2, 0.3, 3, 40)` | 3.3× |
| `signal.cheb2ord(0.2, 0.3, 3, 40)` | 3.4× |
| `signal.ellipord(0.2, 0.3, 3, 40)` | 3.5× |
| `signal.buttap(4)` | 1.46× |
| `signal.cheb1ap(4, 1)` | 2.5× |
| `signal.cheb2ap(4, 40)` | 9.9× |
| `signal.ellipap(4, 1, 40)` | 20× |
| `signal.besselap(4)` | 18× |
| `signal.bilinear([1.0], [1.0, 2.0, 3.0])` | 28× |
| `signal.lp2lp([1.0], [1.0, 2.0, 3.0], 2.0)` | 4.4× |
| `signal.lp2hp([1.0], [1.0, 2.0, 3.0], 2.0)` | 7.0× |
| `signal.lp2bp([1.0], [1.0, 2.0, 3.0], 2.0, 1.0)` | 11× |
| `signal.lp2bs([1.0], [1.0, 2.0, 3.0], 2.0, 1.0)` | 13× |
| `signal.freqs([1.0], [1.0, 2.0, 3.0])` | 8.2× |
| `signal.freqresp(([1.0], [1.0, 2.0, 3.0]))` | 0.80× |
| `signal.gammatone(440, "iir", fs=16000)` | 4.2× |
| `signal.kaiserord(40, 0.1)` | 1.81× |
| `signal.kaiser_beta(40.0)` | 1.72× |
| `signal.lfiltic(ba[0], ba[1], [1.0, 2.0])` | 8.4× |
| `signal.sosfilt_zi(sos)` | 69× |
| `signal.ss2tf(PA, PB, [[1.0, 0.0]], [[0.0]])` | 4.5× |
| `signal.dstep(([1.0], [1.0, 0.5], 1.0))` | 4.0× |
| `signal.dimpulse(([1.0], [1.0, 0.5], 1.0))` | 3.9× |
| `signal.dlsim(([1.0], [1.0, 0.5], 1.0), x[:100])` | 7.4× |
| `signal.dfreqresp(([1.0], [1.0, 0.5], 1.0))` | 1.01× |
| `signal.check_COLA(xp.ones(8), 8, 4)` | 11× |
| `signal.check_NOLA(xp.ones(8), 8, 4)` | 3.8× |
| `signal.firwin_2d((7, 7), ("hamming", "hamming"), fc=0.5)` | 4.8× |

## ndimage

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `ndimage.gaussian_filter1d(x, 1.5)` | 1.72× | 1.54× | 1.18× | 1.06× | 0.93× |
| `ndimage.uniform_filter1d(x, 5)` | 1.50× | 1.24× | 0.87× | 0.90× | 0.78× |
| `ndimage.convolve1d(x, h)` | 1.09× | 1.09× | 0.98× | 0.96× | 0.88× |
| `ndimage.median_filter(x, 5)` | 1.17× | 0.88× | 1.10× | 1.02× | 0.97× |
| `ndimage.maximum_filter1d(x, 5)` | 1.46× | 0.91× | 0.42× | 0.57× | 0.54× |
| `ndimage.zoom(x, 2.0)` | 2.1× | 1.84× | 1.60× | 1.81× | 1.07× |
| `ndimage.shift(x, 1.5)` | 1.67× | 1.71× | 1.58× | 1.58× | 1.08× |
| `ndimage.spline_filter1d(x)` | 0.72× | 0.93× | 0.97× | 0.87× | 0.80× |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `ndimage.gaussian_filter(I, 1.5)` | 1.41× | 1.50× | 1.43× | 1.44× | 1.34× |
| `ndimage.uniform_filter(I, 5)` | 1.02× | 1.31× | 1.48× | 1.35× | 1.09× |
| `ndimage.convolve(I, H)` | 1.05× | 1.73× | 3.0× | 2.9× | 1.75× |
| `ndimage.correlate(I, H)` | 1.12× | 1.90× | 3.1× | 3.0× | 1.75× |
| `ndimage.correlate1d(I, h, axis=0)` | 1.21× | 1.45× | 1.44× | 1.64× | 1.32× |
| `ndimage.correlate1d(I, h, axis=1)` | 1.08× | 1.56× | 1.74× | 1.76× | 1.60× |
| `ndimage.sobel(I)` | 0.87× | 1.06× | 1.21× | 1.13× | 1.00× |
| `ndimage.prewitt(I)` | 0.87× | 1.08× | 1.22× | 1.10× | 0.96× |
| `ndimage.laplace(I)` | 0.62× | 0.77× | 0.99× | 1.16× | 1.12× |
| `ndimage.gaussian_laplace(I, 1.5)` | 1.66× | 1.69× | 1.47× | 1.40× | 1.24× |
| `ndimage.gaussian_gradient_magnitude(I, 1.5)` | 1.46× | 1.50× | 1.34× | 1.31× | 1.22× |
| `ndimage.median_filter(I, 3)` | 1.27× | 1.47× | 1.43× | 1.42× | 1.40× |
| `ndimage.median_filter(I, 5)` | 1.33× | 1.91× | 1.92× | 1.94× | 1.90× |
| `ndimage.percentile_filter(I, 30, 3)` | 1.26× | 1.28× | 1.25× | 1.27× | 1.25× |
| `ndimage.rank_filter(I, 2, 3)` | 1.26× | 1.24× | 1.29× | 1.26× | 1.15× |
| `ndimage.minimum_filter(I, 5)` | 1.07× | 0.93× | 0.52× | 0.53× | 0.56× |
| `ndimage.maximum_filter(I, 5)` | 1.09× | 0.89× | 0.51× | 0.56× | 0.57× |
| `ndimage.minimum_filter1d(I, 5, axis=0)` | 1.47× | 1.10× | 0.49× | 0.56× | 0.62× |
| `ndimage.maximum_filter(I, footprint=CROSS)` | 0.84× | 1.20× | 1.79× | 1.57× | 1.43× |
| `ndimage.generic_filter(I, lambda a: a.max(), 3)` | 0.84× | 0.83× |  |  |  |
| `ndimage.grey_dilation(I, 3)` | 1.11× | 1.03× | 0.65× | 0.68× | 0.66× |
| `ndimage.grey_erosion(I, 3)` | 1.12× | 1.06× | 0.69× | 0.69× | 0.68× |
| `ndimage.grey_opening(I, 3)` | 1.12× | 0.96× | 0.71× | 0.73× | 0.72× |
| `ndimage.grey_closing(I, 3)` | 1.09× | 0.95× | 0.70× | 0.72× | 0.71× |
| `ndimage.grey_dilation(I, footprint=CROSS)` | 0.96× | 1.21× | 1.73× | 1.48× | 1.16× |
| `ndimage.grey_dilation(I, structure=H)` | 0.91× | 1.16× | 1.42× | 1.36× | 0.88× |
| `ndimage.morphological_gradient(I, 3)` | 1.04× | 0.78× | 0.67× | 0.71× | 0.71× |
| `ndimage.morphological_laplace(I, 3)` | 0.94× | 0.72× | 0.65× | 0.67× | 0.71× |
| `ndimage.white_tophat(I, 3)` | 0.97× | 0.87× | 0.70× | 0.71× | 0.70× |
| `ndimage.black_tophat(I, 3)` | 0.97× | 0.83× | 0.69× | 0.71× | 0.70× |
| `ndimage.binary_erosion(M)` | 1.04× | 1.03× | 1.08× | 0.94× | 0.83× |
| `ndimage.binary_dilation(M)` | 1.44× | 1.24× | 1.28× | 0.98× | 0.72× |
| `ndimage.binary_opening(M)` | 0.93× | 0.92× | 0.89× | 0.78× | 0.71× |
| `ndimage.binary_closing(M)` | 0.93× | 0.95× | 1.02× | 0.92× | 0.75× |
| `ndimage.binary_fill_holes(M)` | 1.31× | 1.40× | 1.67× | 1.49× | 1.26× |
| `ndimage.binary_propagation(M & M.T, mask=M)` | 1.44× | 1.43× | 1.13× | 0.97× | 0.84× |
| `ndimage.binary_hit_or_miss(M)` | 0.73× | 0.84× | 0.91× | 0.83× | 0.84× |
| `ndimage.binary_dilation(M, iterations=5)` | 1.62× | 1.49× | 1.36× | 0.99× | 0.74× |
| `ndimage.zoom(I, 1.5)` | 2.0× | 1.66× | 1.51× | 3.4× | 3.2× |
| `ndimage.zoom(I, 1.5, order=1)` | 1.59× | 1.03× | 0.90× | 2.1× | 2.4× |
| `ndimage.zoom(I, 1.5, order=0)` | 1.51× | 0.88× | 0.67× | 1.47× | 1.69× |
| `ndimage.rotate(I, 30.0)` | 1.49× | 1.04× | 0.85× | 2.1× | 2.1× |
| `ndimage.rotate(I, 30.0, reshape=False, order=1)` | 1.08× | 0.68× | 0.52× | 1.30× | 1.85× |
| `ndimage.shift(I, 1.5)` | 1.78× | 1.60× | 1.52× | 2.5× | 2.3× |
| `ndimage.shift(I, 1.5, order=1)` | 1.15× | 0.99× | 0.87× | 1.62× | 2.1× |
| `ndimage.affine_transform(I, R2)` | 1.13× | 0.92× | 0.86× | 1.97× | 2.0× |
| `ndimage.affine_transform(I, R2, order=1)` | 0.74× | 0.56× | 0.49× | 1.33× | 1.49× |
| `ndimage.map_coordinates(I, CO)` | 1.33× | 1.00× | 0.91× | 1.90× | 2.3× |
| `ndimage.map_coordinates(I, CO, order=1)` | 0.80× | 0.56× | 0.48× | 1.21× | 1.55× |
| `ndimage.geometric_transform(I, lambda c: c)` | 1.42× | 1.29× |  |  |  |
| `ndimage.spline_filter(I)` | 1.45× | 1.68× | 1.61× | 1.46× | 1.18× |
| `ndimage.label(M)` | 1.97× | 1.35× | 0.93× | 0.74× | 0.57× |
| `ndimage.find_objects(LB)` | 0.39× | 0.53× | 0.61× | 0.61× | 0.59× |
| `ndimage.sum_labels(I, LB, LI)` | 1.40× | 1.03× | 0.92× | 0.51× | 0.43× |
| `ndimage.mean(I, LB, LI)` | 1.20× | 0.93× | 0.90× | 0.52× | 0.43× |
| `ndimage.variance(I, LB, LI)` | 1.50× | 1.33× | 1.63× | 1.23× | 0.99× |
| `ndimage.standard_deviation(I)` | 0.46× | 0.53× | 0.79× | 1.06× | 2.8× |
| `ndimage.maximum(I, LB, LI)` | 0.69× | 0.74× | 0.98× | 0.96× | 1.13× |
| `ndimage.minimum(I, LB, LI)` | 0.75× | 0.80× | 1.01× | 0.98× | 1.09× |
| `ndimage.median(I, LB, LI)` | 0.96× | 1.69× | 4.8× | 4.2× | 6.4× |
| `ndimage.extrema(I, LB, LI)` | 0.99× | 1.03× | 1.25× | 1.33× | 1.54× |
| `ndimage.center_of_mass(I, LB, LI)` | 1.25× | 0.99× | 0.83× | 0.56× | 0.49× |
| `ndimage.maximum_position(I, LB, LI)` | 1.25× | 1.08× | 1.12× | 1.14× | 1.33× |
| `ndimage.histogram(I, -3.0, 3.0, 10)` | 3.8× | 2.1× | 0.37× | 0.37× | 1.43× |
| `ndimage.sum(I)` | 0.79× | 0.88× | 1.05× | 1.46× | 2.9× |
| `ndimage.mean(I)` | 0.37× | 0.40× | 0.60× | 1.18× | 2.4× |
| `ndimage.value_indices(LB)` | 0.34× | 0.66× | 0.74× | 0.56× | 0.43× |
| `ndimage.labeled_comprehension(I, LB, LI, xp.mean, xp.float64, 0.0)` | 1.17× | 1.27× |  |  |  |
| `ndimage.watershed_ift(I8, MK)` | 1.17× | 1.55× | 1.17× | 1.12× | 1.32× |
| `ndimage.distance_transform_edt(M)` | 1.03× | 0.74× | 0.76× | 0.83× | 0.86× |
| `ndimage.distance_transform_cdt(M)` | 1.27× | 0.79× | 0.74× | 0.61× | 0.55× |
| `ndimage.distance_transform_bf(M)` | 2.3× | 2.1× |  |  |  |
| `ndimage.fourier_gaussian(Z, 1.5)` | 0.94× | 0.98× | 1.05× | 0.97× | 1.13× |
| `ndimage.fourier_uniform(Z, 1.5)` | 0.90× | 0.97× | 1.07× | 0.97× | 0.95× |
| `ndimage.fourier_shift(Z, 1.5)` | 0.89× | 1.04× | 1.03× | 1.04× | 1.04× |
| `ndimage.fourier_ellipsoid(Z, 1.5)` | 0.85× | 0.89× | 0.91× | 0.88× | 1.03× |
| `ndimage.gaussian_filter(Z, 1.5)` | 0.89× | 1.02× | 1.03× | 0.98× | 0.94× |
| `ndimage.shift(Z, 1.5)` | 1.40× | 1.46× | 1.42× | 2.3× | 2.2× |
| `ndimage.convolve(Z, H)` | 0.61× | 1.05× | 1.99× | 1.57× | 0.92× |
| `ndimage.minimum_position(I, LB, LI)` | 1.34× | 1.17× | 1.16× | 1.07× | 1.30× |
| `ndimage.generic_gradient_magnitude(I, ndimage.sobel)` | 0.56× | 0.68× | 0.91× | 0.99× | 0.97× |
| `ndimage.generic_laplace(I, lambda a, axis, *rest: ndimage.correlate1d(a, [1.0, -2.0, 1.0], axis))` | 0.91× | 1.03× | 1.14× | 1.30× | 1.43× |
| `ndimage.vectorized_filter(I, xp.mean, size=3)` | 1.33× | 0.86× | 0.55× | 0.43× | 0.31× |

| call | one size |
|---|---:|
| `ndimage.generate_binary_structure(2, 1)` | 4.5× |
| `ndimage.iterate_structure(CROSS, 3)` | 0.82× |

## interpolate

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `interpolate.CubicSpline(s, x)` | 7.0× | 2.4× | 0.91× | 0.78× | 0.71× |
| `interpolate.CubicSpline(s, x)(q)` | 5.9× | 2.1× | 1.49× | 1.20× | 1.47× |
| `interpolate.PchipInterpolator(s, x)` | 11× | 5.4× | 1.87× | 1.56× | 1.69× |
| `interpolate.PchipInterpolator(s, x)(q)` | 8.6× | 3.6× | 2.1× | 1.41× | 1.88× |
| `interpolate.Akima1DInterpolator(s, x)` | 9.3× | 4.4× | 1.65× | 1.49× | 1.65× |
| `interpolate.Akima1DInterpolator(s, x)(q)` | 6.9× | 3.1× | 1.98× | 1.31× | 1.67× |
| `interpolate.make_interp_spline(s, x)` | 1.52× | 0.94× | 0.71× | 0.62× | 0.62× |
| `interpolate.make_interp_spline(s, x)(q)` | 1.41× | 1.43× | 5.2× | 41× |  |
| `interpolate.make_interp_spline(s, x, k=5)(q)` | 1.44× | 1.46× | 4.8× | 37× |  |
| `interpolate.make_lsq_spline(s, x, xp.concatenate([s[:1]] * 4 + [s[n // 2:n // 2 + 1]] + [s[-1:]] * 4))` | 1.19× | 1.37× | 1.38× | 1.42× | 1.45× |
| `interpolate.make_smoothing_spline(s, x, lam=1.0)` | 14× | 20× | 25× | 28× |  |
| `interpolate.make_splrep(s, x, s=n)(q)` | 2.2× | 5.4× |  |  |  |
| `interpolate.interp1d(s, x)(q)` | 0.74× | 1.06× | 0.96× | 0.92× | 0.91× |
| `interpolate.interp1d(s, x, kind="cubic")(q)` | 1.14× | 1.32× | 4.7× | 45× |  |
| `interpolate.interp1d(s, x, kind="nearest")(q)` | 1.19× | 1.07× | 1.01× | 0.94× | 0.34× |
| `interpolate.splrep(s, x)` | 0.47× | 0.79× | 0.78× | 0.70× | 0.63× |
| `interpolate.splev(q, interpolate.splrep(s, x))` | 0.44× | 1.42× | 5.5× | 48× |  |
| `interpolate.splrep(s, x, s=n)` | 1.67× | 6.6× | 37× |  |  |
| `interpolate.splint(0.2, 0.8, interpolate.splrep(s, x))` | 0.36× | 0.70× | 0.67× | 0.64× | 0.57× |
| `interpolate.splder(interpolate.splrep(s, x))` | 0.57× | 0.77× | 0.71× | 0.67× | 0.61× |
| `interpolate.sproot(interpolate.splrep(s, x))` | 0.16× | 0.27× | 0.29× | 0.26× | 0.25× |
| `interpolate.spalde(0.5, interpolate.splrep(s, x))` | 0.26× | 0.52× | 0.54× | 0.52× | 0.47× |
| `interpolate.insert(0.5, interpolate.splrep(s, x))` | 0.39× | 0.70× | 0.68× | 0.68× | 0.63× |
| `interpolate.splprep([s, x], s=0)` | 0.37× | 0.71× | 0.82× |  |  |
| `interpolate.UnivariateSpline(s, x, s=n)(q)` | 2.1× | 7.1× | 37× |  |  |
| `interpolate.InterpolatedUnivariateSpline(s, x)(q)` | 0.55× | 1.39× | 5.3× | 43× |  |
| `interpolate.LSQUnivariateSpline(s, x, [0.5])(q)` | 0.51× | 1.04× | 1.35× | 1.36× | 1.44× |
| `interpolate.pchip_interpolate(s, x, q)` | 8.2× | 3.4× | 2.0× | 1.25× | 1.88× |
| `interpolate.SmoothBivariateSpline(u, v, x, s=9.0 * n)` | 1.16× | 1.23× | 1.23× |  |  |
| `interpolate.bisplrep(u, v, x, s=9.0 * n)` | 1.05× |  |  |  |  |
| `interpolate.griddata(Q, x[:len(Q)], Q[:9] * 0.5 + 0.2)` | 2.4× | 4.3× | 4.7× |  |  |
| `interpolate.LinearNDInterpolator(Q, x[:len(Q)])` | 0.92× | 1.29× | 1.56× |  |  |
| `interpolate.NearestNDInterpolator(Q, x[:len(Q)])(Q)` | 1.03× | 0.66× | 1.50× | 2.2× | 3.0× |
| `interpolate.CloughTocher2DInterpolator(Q, x[:len(Q)])` | 1.09× | 1.18× |  |  |  |
| `interpolate.RBFInterpolator(Q, x[:len(Q)])(Q)` | 0.70× | 0.80× |  |  |  |
| `interpolate.Rbf(s, x)(q)` | 1.26× | 0.72× |  |  |  |
| `interpolate.PPoly(interpolate.CubicSpline(s, x).c, s)(q)` | 5.1× | 2.2× | 1.45× | 1.18× | 1.42× |
| `interpolate.PPoly(interpolate.CubicSpline(s, x).c, s).antiderivative()(q)` | 4.7× | 2.1× | 1.15× | 1.04× | 1.34× |
| `interpolate.BSpline(interpolate.splrep(s, x)[0], interpolate.splrep(s, x)[1], 3)(q)` | 0.67× | 1.15× | 3.7× | 31× |  |
| `interpolate.AAA(s, xp.exp(s))` | 3.3× | 1.66× |  |  |  |
| `interpolate.CubicHermiteSpline(s, x, x)(q)` | 3.3× | 1.89× | 1.77× | 1.23× | 0.77× |
| `interpolate.CubicSpline(s, x).roots()` | 1.61× | 1.10× | 1.01× | 1.00× | 1.09× |
| `interpolate.FloaterHormannInterpolator(s, x)(q)` | 18× | 11× |  |  |  |
| `interpolate.BarycentricInterpolator(s[:9], x[:9])(s[0] + u * (s[8] - s[0]))` | 3.4× | 2.9× | 2.8× | 3.1× | 4.0× |
| `interpolate.KroghInterpolator(s[:9], x[:9])(s[0] + u * (s[8] - s[0]))` | 3.9× | 1.57× | 0.42× | 0.43× | 0.64× |
| `interpolate.barycentric_interpolate(s[:9], x[:9], s[0] + u * (s[8] - s[0]))` | 4.1× | 3.3× | 2.7× | 3.3× | 3.4× |
| `interpolate.krogh_interpolate(s[:9], x[:9], s[0] + u * (s[8] - s[0]))` | 3.7× | 1.59× | 0.42× | 0.53× | 0.68× |
| `interpolate.splantider(interpolate.splrep(s, x))` | 0.88× | 0.87× | 0.75× | 0.63× | 0.59× |
| `interpolate.make_splprep([s, x], s=n)[0](u)` | 2.1× | 4.9× |  |  |  |
| `interpolate.LSQBivariateSpline(u, v, x, [0.5], [0.0])(0.3, 0.2)` | 0.80× | 1.05× | 1.09× |  |  |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `interpolate.RegularGridInterpolator((g, g), I)(Q)` | 0.73× | 0.85× | 1.77× | 2.1× | 1.52× |
| `interpolate.RegularGridInterpolator((g, g), I, method="nearest")(Q)` | 0.81× | 0.98× | 1.66× | 1.89× | 1.64× |
| `interpolate.RegularGridInterpolator((g, g), I, method="cubic")(Q)` | 6.2× | 5.5× | 5.9× |  |  |
| `interpolate.RectBivariateSpline(g, g, I)` | 1.07× | 1.60× | 1.84× | 2.6× | 2.3× |
| `interpolate.RectBivariateSpline(g, g, I).ev(Q[:, 0], Q[:, 1])` | 0.92× | 1.69× | 1.86× | 4.8× | 7.4× |
| `interpolate.RectBivariateSpline(g, g, I)(g, g)` | 0.95× | 1.42× | 1.54× | 2.7× | 2.2× |
| `interpolate.interpn((g, g), I, Q)` | 1.04× | 1.09× | 1.42× | 2.2× | 1.50× |

## integrate

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `integrate.trapezoid(x)` | 4.7× | 4.2× | 2.8× | 3.3× | 3.8× |
| `integrate.trapezoid(x, s)` | 4.7× | 4.2× | 2.6× | 3.1× | 2.5× |
| `integrate.simpson(x, x=s)` | 84× | 43× | 11× | 6.2× | 5.1× |
| `integrate.simpson(x)` | 57× | 31× | 6.4× | 2.1× | 1.56× |
| `integrate.cumulative_trapezoid(x, s)` | 6.4× | 3.4× | 1.53× | 1.48× | 1.03× |
| `integrate.cumulative_simpson(x, x=s)` | 14× | 9.1× | 5.1× | 5.3× | 5.9× |
| `integrate.romb(x[:2**int(math.log2(n - 1)) + 1])` | 8.8× | 9.4× | 6.2× | 2.2× | 1.15× |
| `integrate.quad_vec(lambda a: a * x, 0.0, 1.0)[0]` | 3.6× | 3.0× | 1.53× | 1.46× | 1.37× |
| `integrate.tanhsinh(xp.exp, 0.0, u).integral` | 2.1× | 0.90× | 0.68× | 0.65× |  |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `integrate.trapezoid(I, axis=0)` | 3.8× | 3.3× | 1.85× | 1.07× | 1.37× |

| call | one size |
|---|---:|
| `integrate.quad(math.exp, 0.0, 1.0)` | 0.78× |
| `integrate.quad(lambda a: math.exp(-a * a), -math.inf, math.inf)` | 1.04× |
| `integrate.dblquad(lambda a, b: a * b, 0.0, 1.0, 0.0, 1.0)` | 0.61× |
| `integrate.fixed_quad(xp.exp, 0.0, 1.0)` | 1.50× |
| `integrate.solve_ivp(lambda t, a: -a, (0.0, 5.0), x[:100]).y` | 2.6× |
| `integrate.solve_ivp(lambda t, a: -a, (0.0, 5.0), x[:100], method="DOP853").y` | 2.5× |
| `integrate.solve_ivp(lambda t, a: -a, (0.0, 5.0), x[:9], method="Radau").y` | 5.9× |
| `integrate.solve_ivp(lambda t, a: -a, (0.0, 5.0), x[:9], method="BDF").y` | 9.2× |
| `integrate.solve_ivp(lambda t, a: -a, (0.0, 5.0), x[:9], method="LSODA").y` | 1.55× |
| `integrate.odeint(lambda a, t: -a, x[:9], xp.linspace(0.0, 5.0, 50))` | 0.44× |
| `integrate.solve_bvp(lambda a, b: xp.vstack([b[1], -b[0]]), lambda a, b: xp.asarray([a[0], b[0] - 1.0]), xp.linspace(0.0, 1.0, 9), xp.zeros((2, 9))).y` | 2.8× |
| `integrate.nsum(lambda k: 1 / k**2, 1.0, xp.inf).sum` | 5.9× |
| `integrate.cubature(lambda a: xp.exp(a[:, 0]), [0.0, 0.0], [1.0, 1.0]).estimate` | 7.6× |
| `integrate.newton_cotes(5)` | 2.3× |
| `integrate.lebedev_rule(5)` | 11× |
| `integrate.quad(lambda a: math.exp(-a), 0.0, math.inf)` | 0.95× |
| `integrate.tplquad(lambda a, b, c: a * b * c, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)` | 0.59× |
| `integrate.nquad(lambda a, b: a * b, [(0.0, 1.0), (0.0, 1.0)])` | 0.64× |
| `integrate.solve_ivp(lambda t, a: -a, (0.0, 5.0), x[:100], method="RK23").y` | 3.1× |

## optimize

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `optimize.newton(lambda a: a**3 - y, w)` | 3.1× | 2.3× | 1.88× | 2.2× | 2.4× |
| `optimize.least_squares(lambda a: a[0] * xp.exp(-a[1] * u) - xp.exp(-u), [2.0, 2.0]).x` | 3.1× | 1.81× | 0.91× | 0.66× | 1.16× |
| `optimize.leastsq(lambda a: a[0] * xp.exp(-a[1] * u) - xp.exp(-u), [2.0, 2.0])[0]` | 0.41× | 0.64× | 0.96× | 0.96× | 1.44× |
| `optimize.rosen(x)` | 1.45× | 1.30× | 1.16× | 0.96× | 2.6× |
| `optimize.rosen_der(x)` | 0.79× | 0.89× | 1.09× | 0.88× | 2.4× |
| `optimize.rosen_hess_prod(x, x)` | 0.69× | 0.75× | 0.95× | 0.76× | 2.0× |
| `optimize.isotonic_regression(x).x` | 1.48× | 0.92× | 0.65× | 0.67× | 0.69× |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `optimize.curve_fit(lambda a, b, c: b * xp.exp(-c * a), u, 2 * xp.exp(-u) + 0.01 * x)[0]` | 1.19× | 1.23× | 0.97× | 0.86× | 1.04× |
| `optimize.nnls(T, t)[0]` | 0.47× | 0.66× | 0.54× | 0.39× | 0.66× |
| `optimize.lsq_linear(T, t).x` | 1.60× | 0.98× | 0.92× | 1.37× | 0.51× |
| `optimize.lsq_linear(T, t, (0.0, 1.0)).x` | 13× | 10× | 5.9× | 11× | 0.84× |
| `optimize.linear_sum_assignment(I)` | 0.54× | 1.01× | 1.03× | 0.99× | 1.00× |
| `optimize.rosen_hess(b)` | 1.38× | 1.45× | 1.34× | 1.18× | 1.57× |
| `optimize.elementwise.find_root(lambda a, c: a**3 - c, (0 * y, 0 * y + 3), args=(y,)).x` | 4.2× | 2.6× | 1.23× | 1.25× | 0.87× |
| `optimize.quadratic_assignment(S, S).fun` | 4.5× | 2.2× |  |  |  |
| `optimize.linear_sum_assignment(T)` | 0.49× | 0.91× | 1.15× | 1.16× | 1.01× |
| `optimize.elementwise.find_minimum(lambda a, c: (a - c)**2, (0 * y - 1, 0 * y, 0 * y + 20), args=(y,)).x` | 2.5× | 1.63× | 1.07× | 1.01× | 0.92× |
| `optimize.elementwise.bracket_root(lambda a, c: a - c, 0 * y, args=(y,)).bracket` | 2.8× | 1.58× | 0.86× | 0.83× | 0.79× |

| call | one size |
|---|---:|
| `optimize.minimize(optimize.rosen, x0).x` | 4.9× |
| `optimize.minimize(optimize.rosen, x0, method="Nelder-Mead", options=dict(maxiter=500)).x` | 2.5× |
| `optimize.minimize(optimize.rosen, x0, method="L-BFGS-B").x` | 2.8× |
| `optimize.minimize(optimize.rosen, x0, method="Powell").x` | 2.3× |
| `optimize.minimize(optimize.rosen, x0, method="CG").x` | 3.9× |
| `optimize.minimize(optimize.rosen, x0, method="SLSQP").x` | 3.8× |
| `optimize.minimize(optimize.rosen, x0, method="BFGS", jac=optimize.rosen_der).x` | 3.1× |
| `optimize.minimize(optimize.rosen, x0, method="Newton-CG", jac=optimize.rosen_der, hess=optimize.rosen_hess).x` | 2.5× |
| `optimize.minimize(optimize.rosen, x0, method="trust-exact", jac=optimize.rosen_der, hess=optimize.rosen_hess).x` | 2.8× |
| `optimize.minimize(optimize.rosen, x0, method="COBYLA").x` | 23× |
| `optimize.minimize(optimize.rosen, x0, method="TNC").x` | 3.5× |
| `optimize.minimize(optimize.rosen, x0, method="trust-constr").x` | 13× |
| `optimize.minimize_scalar(lambda a: (a - 2)**2).x` | 5.5× |
| `optimize.brentq(lambda a: a**3 - 1, 0.0, 3.0)` | 7.0× |
| `optimize.bisect(lambda a: a**3 - 1, 0.0, 3.0)` | 8.6× |
| `optimize.newton(lambda a: a**3 - 2, 1.0)` | 15× |
| `optimize.ridder(lambda a: a**3 - 1.5, 0.0, 3.0)` | 7.5× |
| `optimize.root(lambda a: a**3 - 2, x0).x` | 0.88× |
| `optimize.fsolve(lambda a: a**3 - 2, x0)` | 0.92× |
| `optimize.root_scalar(lambda a: a**3 - 1.5, bracket=(0.0, 3.0)).root` | 1.93× |
| `optimize.toms748(lambda a: a**3 - 1.5, 0.0, 3.0)` | 169× |
| `optimize.fixed_point(xp.cos, 0.5)` | 5.6× |
| `optimize.linprog(-xp.ones(3), xp.asarray([[1.0, 2.0, 1.0], [3.0, 1.0, 2.0]]), [4.0, 5.0]).fun` | 2.8× |
| `optimize.milp(-xp.ones(3), integrality=1, bounds=optimize.Bounds(0, 4)).fun` | 4.8× |
| `optimize.approx_fprime(x[:50], optimize.rosen)` | 1.58× |
| `optimize.differential_evolution(optimize.rosen, [(-2, 2)] * 2, seed=1, maxiter=20).x` | 1.72× |
| `optimize.dual_annealing(optimize.rosen, [(-2, 2)] * 2, seed=1, maxiter=50).x` | 3.0× |
| `optimize.shgo(optimize.rosen, [(-2, 2)] * 2).x` | 4.3× |
| `optimize.direct(optimize.rosen, [(-2.0, 2.1)] * 2).x` | 1.33× |
| `optimize.brute(optimize.rosen, [(-2, 2)] * 2)` | 1.44× |
| `optimize.golden(lambda a: (a - 2)**2)` | 5.7× |
| `optimize.fmin(optimize.rosen, x0, disp=0)` | 2.6× |
| `optimize.fmin_bfgs(optimize.rosen, x0, disp=0)` | 5.2× |
| `optimize.fmin_cg(optimize.rosen, x0, disp=0)` | 3.9× |
| `optimize.fmin_l_bfgs_b(optimize.rosen, x0, optimize.rosen_der)[0]` | 1.04× |
| `optimize.fmin_powell(optimize.rosen, x0, disp=0)` | 2.4× |
| `optimize.fmin_slsqp(optimize.rosen, x0, iprint=0)` | 3.8× |
| `optimize.fmin_tnc(optimize.rosen, x0, optimize.rosen_der, disp=0)[0]` | 1.43× |
| `optimize.fmin_ncg(optimize.rosen, x0, optimize.rosen_der, disp=0)` | 2.8× |
| `optimize.minimize(optimize.rosen, x0, method="COBYQA").x` | 20× |
| `optimize.minimize(optimize.rosen, x0, method="dogleg", jac=optimize.rosen_der, hess=optimize.rosen_hess).x` | 2.4× |
| `optimize.basinhopping(optimize.rosen, x0, niter=5, rng=1).x` | 5.3× |
| `optimize.brent(lambda a: (a - 2)**2)` | 5.4× |
| `optimize.brenth(lambda a: a**3 - 1.5, 0.0, 3.0)` | 7.1× |
| `optimize.fminbound(lambda a: (a - 2)**2, 0.0, 5.0)` | 5.6× |
| `optimize.broyden1(lambda a: a**3 - 2, x0)` | 5.3× |
| `optimize.broyden2(lambda a: a**3 - 2, x0)` | 5.0× |
| `optimize.anderson(lambda a: a**3 - 2, x0)` | 6.8× |
| `optimize.newton_krylov(lambda a: a**3 - 2, x0)` | 7.1× |
| `optimize.diagbroyden(lambda a: a**3 - 2, x0)` | 3.5× |
| `optimize.linearmixing(lambda a: a**3 - 2, x0, iter=5)` | 2.9× |
| `optimize.check_grad(optimize.rosen, optimize.rosen_der, x0)` | 1.86× |
| `optimize.line_search(optimize.rosen, optimize.rosen_der, x0, -optimize.rosen_der(x0))` | 1.80× |

## spatial

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `spatial.cKDTree(P)` | 1.54× | 1.23× | 1.89× | 1.73× | 1.31× |
| `spatial.cKDTree(P).query(P)` | 1.33× | 0.81× | 1.63× | 2.2× | 1.15× |
| `spatial.cKDTree(P).query(P, k=5)` | 1.30× | 1.10× | 1.90× | 2.6× | 1.43× |
| `spatial.cKDTree(P).query_ball_point(P, 0.2)` | 1.25× | 1.61× | 2.0× |  |  |
| `spatial.cKDTree(P).query_pairs(0.1)` | 1.21× | 0.81× | 0.86× |  |  |
| `spatial.cKDTree(P).count_neighbors(spatial.cKDTree(P), 0.2)` | 1.72× | 0.87× | 0.83× | 0.76× |  |
| `spatial.KDTree(P).query(P)` | 1.30× | 0.75× | 1.46× | 2.1× | 1.30× |
| `spatial.cKDTree(P).sparse_distance_matrix(spatial.cKDTree(P), 0.1)` | 0.93× | 0.92× | 0.96× |  |  |
| `spatial.ConvexHull(P[:, :2] + 0).volume` | 1.50× | 1.13× | 1.00× | 0.90× | 0.92× |
| `spatial.ConvexHull(P + 0).volume` | 1.03× | 0.94× | 1.04× | 0.92× | 0.78× |
| `spatial.Delaunay(Q)` | 1.01× | 1.34× | 1.56× |  |  |
| `spatial.Voronoi(Q)` | 0.87× | 1.01× | 1.12× |  |  |
| `spatial.Delaunay(P)` | 1.03× | 1.11× |  |  |  |
| `spatial.geometric_slerp([1.0, 0.0], [0.0, 1.0], u)` | 3.9× | 2.2× | 1.11× | 0.97× | 0.88× |
| `spatial.transform.Rotation.from_quat(P4).as_matrix()` | 3.0× | 2.3× | 1.65× | 1.32× | 0.88× |
| `spatial.transform.Rotation.from_quat(P4).apply(P4[:, :3])` | 3.2× | 2.4× | 1.81× | 1.36× | 0.97× |
| `spatial.transform.Rotation.from_euler("xyz", P).as_quat()` | 10× | 19× | 19× | 16× | 13× |
| `spatial.transform.Rotation.from_rotvec(P).as_euler("xyz")` | 2.5× | 1.34× | 1.13× | 1.06× | 0.93× |
| `(spatial.transform.Rotation.from_quat(P4) * spatial.transform.Rotation.from_quat(P4)).as_quat()` | 5.0× | 9.5× | 12× | 7.2× | 5.6× |
| `spatial.transform.Rotation.from_matrix(spatial.transform.Rotation.from_quat(P4).as_matrix()).as_quat()` | 10× | 8.6× | 7.7× | 6.3× | 4.4× |
| `spatial.SphericalVoronoi(P4[:, :3] / xp.linalg.norm(P4[:, :3], axis=1)[:, None]).vertices` | 2.5× | 1.52× |  |  |  |
| `spatial.transform.Slerp([0.0, 1.0], spatial.transform.Rotation.from_quat(P4[:2]))(u).as_quat()` | 7.5× | 8.1× | 8.5× | 7.7× | 6.3× |
| `spatial.transform.RigidTransform.from_translation(P).apply(P)` | 4.8× | 2.5× | 1.51× | 0.72× | 0.54× |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `spatial.procrustes(T, T * 2 + 0.1 * T**2)` | 4.4× | 2.1× | 1.16× | 4.3× | 1.63× |

| call | one size |
|---|---:|
| `spatial.HalfspaceIntersection(xp.asarray([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 1.0, -1.0]]), xp.asarray([0.2, 0.2])).intersections` | 1.72× |
| `spatial.transform.RotationSpline(s[:9], spatial.transform.Rotation.from_quat(P4[:9]))(s[:1]).as_quat()` | 10× |

## spatial.distance

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `spatial.distance.pdist(P)` | 3.7× | 1.05× | 0.84× |  |  |
| `spatial.distance.cdist(P, P)` | 0.93× | 1.07× | 0.84× |  |  |
| `spatial.distance.squareform(spatial.distance.pdist(P))` | 2.2× | 0.65× | 0.53× |  |  |
| `spatial.distance.euclidean(x, y)` | 1.60× | 1.28× | 0.79× | 0.85× | 1.04× |
| `spatial.distance.sqeuclidean(x, y)` | 0.90× | 0.98× | 0.84× | 1.52× | 3.5× |
| `spatial.distance.cosine(x, y)` | 0.54× | 0.55× | 0.62× | 1.18× | 0.89× |
| `spatial.distance.cityblock(x, y)` | 0.55× | 0.68× | 0.74× | 1.10× | 2.1× |
| `spatial.distance.correlation(x, y)` | 0.73× | 0.77× | 0.92× | 0.86× | 2.3× |
| `spatial.distance.chebyshev(x, y)` | 1.04× | 5.6× | 22× | 16× | 38× |
| `spatial.distance.minkowski(x, y, 3)` | 1.45× | 1.25× | 0.97× | 1.30× | 2.4× |
| `spatial.distance.canberra(x, y)` | 0.60× | 0.75× | 0.82× | 1.22× | 4.3× |
| `spatial.distance.braycurtis(x, y)` | 0.56× | 0.69× | 0.97× | 1.02× | 3.1× |
| `spatial.distance.hamming(x, y)` | 1.77× | 1.54× | 0.99× | 0.92× | 3.1× |
| `spatial.distance.jaccard(x > 0, y > 5)` | 0.84× | 1.00× | 1.27× | 1.60× | 4.3× |
| `spatial.distance.jensenshannon(u, y)` | 0.71× | 0.81× | 0.51× | 1.85× | 0.79× |
| `spatial.distance.seuclidean(x, y, w)` | 1.07× | 1.03× | 0.82× | 0.89× | 1.59× |
| `spatial.distance.dice(x > 0, y > 5)` | 0.60× | 0.71× | 0.94× | 1.42× | 2.3× |
| `spatial.distance.rogerstanimoto(x > 0, y > 5)` | 0.91× | 0.99× | 1.30× | 1.86× | 2.5× |
| `spatial.distance.directed_hausdorff(P, P + 0.1)` | 5.2× | 1.92× | 1.08× | 0.99× | 1.06× |
| `spatial.distance.russellrao(x > 0, y > 5)` | 0.81× | 0.86× | 1.00× | 1.47× | 2.5× |
| `spatial.distance.sokalsneath(x > 0, y > 5)` | 0.79× | 0.85× | 1.03× | 1.48× | 2.2× |
| `spatial.distance.yule(x > 0, y > 5)` | 0.83× | 0.91× | 1.25× | 1.90× | 2.7× |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `spatial.distance.pdist(I)` | 4.5× | 2.0× | 1.41× |  |  |
| `spatial.distance.cdist(I, I)` | 0.66× | 0.89× | 1.59× |  |  |
| `spatial.distance.cdist(I, I, "cosine")` | 0.79× | 0.63× | 1.18× |  |  |
| `spatial.distance.cdist(I, I, "cityblock")` | 0.61× | 0.87× | 1.85× |  |  |
| `spatial.distance.cdist(I, I, "correlation")` | 3.1× | 1.32× | 1.25× |  |  |
| `spatial.distance.cdist(I, I, "sqeuclidean")` | 0.63× | 0.87× | 1.63× |  |  |
| `spatial.distance.cdist(I, I, "chebyshev")` | 0.63× | 0.56× | 1.03× |  |  |
| `spatial.distance.cdist(I, I, "minkowski", p=3)` | 0.94× | 1.02× | 2.3× |  |  |
| `spatial.distance.cdist(M, M, "jaccard")` | 0.65× | 1.24× | 3.1× |  |  |
| `spatial.distance.cdist(M, M, "hamming")` | 0.49× | 0.59× | 1.22× |  |  |
| `spatial.distance.cdist(I, I, "canberra")` | 0.59× | 0.59× | 1.32× |  |  |
| `spatial.distance.cdist(I, I, "braycurtis")` | 0.62× | 0.81× | 1.56× |  |  |
| `spatial.distance.cdist(I, I, "seuclidean")` | 1.82× | 1.24× | 1.23× |  |  |
| `spatial.distance.cdist(I, I, "mahalanobis", VI=S)` | 0.69× | 0.67× | 2.7× |  |  |
| `spatial.distance.mahalanobis(b, b * 2, S)` | 0.41× | 0.35× | 0.43× | 0.85× | 0.93× |
| `spatial.distance.is_valid_dm(S)` | 0.96× | 1.04× | 1.03× | 0.90× | 1.80× |
| `spatial.distance.cdist(xp.abs(I), xp.abs(I), "jensenshannon")` | 0.87× | 0.86× | 1.21× |  |  |
| `spatial.distance.num_obs_dm(S)` | 0.91× | 1.07× | 1.42× | 1.75× | 2.9× |

| call | one size |
|---|---:|
| `spatial.distance.is_valid_y(x[:45])` | 0.43× |
| `spatial.distance.num_obs_y(x[:45])` | 0.45× |

## cluster

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `cluster.vq.kmeans(P, P[:3])` | 5.2× | 2.4× | 1.36× | 1.25× | 1.16× |
| `cluster.vq.kmeans2(P, P[:3] + 0, minit="matrix")` | 1.35× | 1.07× | 1.13× | 1.06× | 1.06× |
| `cluster.vq.vq(P, P[:5])` | 1.51× | 1.13× | 1.28× | 2.1× | 1.76× |
| `cluster.vq.whiten(P)` | 8.6× | 6.5× | 4.8× | 4.8× | 3.4× |
| `cluster.hierarchy.linkage(P, "single")` | 2.7× | 1.12× |  |  |  |
| `cluster.hierarchy.linkage(P, "average")` | 2.5× | 1.09× | 1.04× |  |  |
| `cluster.hierarchy.linkage(P, "ward")` | 2.5× | 1.04× | 1.01× |  |  |
| `cluster.hierarchy.linkage(P, "centroid")` | 2.4× | 1.16× |  |  |  |
| `cluster.hierarchy.linkage(P, "complete")` | 2.5× | 1.05× |  |  |  |
| `cluster.hierarchy.fcluster(cluster.hierarchy.linkage(P, "ward"), 1.0)` | 5.7× | 1.28× |  |  |  |
| `cluster.hierarchy.cophenet(cluster.hierarchy.linkage(P, "ward"))` | 5.1× | 1.24× |  |  |  |
| `cluster.hierarchy.leaves_list(cluster.hierarchy.linkage(P, "ward"))` | 5.7× | 1.19× |  |  |  |
| `cluster.hierarchy.inconsistent(cluster.hierarchy.linkage(P, "ward"))` | 4.6× | 1.24× |  |  |  |
| `cluster.hierarchy.cut_tree(cluster.hierarchy.linkage(P, "ward"), 3)` | 9.3× | 6.2× |  |  |  |
| `cluster.hierarchy.dendrogram(cluster.hierarchy.linkage(P, "ward"), no_plot=True)` | 3.1× | 1.84× |  |  |  |
| `cluster.hierarchy.optimal_leaf_ordering(cluster.hierarchy.linkage(P, "ward"), P)` | 6.5× | 0.72× |  |  |  |
| `cluster.hierarchy.is_monotonic(cluster.hierarchy.linkage(P, "ward"))` | 4.8× | 1.22× |  |  |  |
| `cluster.hierarchy.is_valid_linkage(cluster.hierarchy.linkage(P, "ward"))` | 5.6× | 1.27× |  |  |  |
| `cluster.hierarchy.maxdists(cluster.hierarchy.linkage(P, "ward"))` | 5.2× | 1.21× |  |  |  |
| `cluster.hierarchy.fclusterdata(P, 1.0)` | 5.9× | 1.66× |  |  |  |
| `cluster.hierarchy.is_isomorphic(k, k)` | 2.9× | 0.73× | 0.71× | 0.78× | 1.05× |
| `cluster.hierarchy.to_mlab_linkage(cluster.hierarchy.linkage(P, "ward"))` | 4.3× | 1.19× |  |  |  |
| `cluster.hierarchy.maxinconsts(cluster.hierarchy.linkage(P, "ward"), cluster.hierarchy.inconsistent(cluster.hierarchy.linkage(P, "ward")))` | 4.5× | 1.14× |  |  |  |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `cluster.vq.vq(I, I[:3])` | 1.78× | 1.65× | 0.86× | 0.35× | 0.27× |

## sparse

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `C @ d1` | 0.33× | 0.35× | 0.52× | 0.55× | 0.63× |
| `C.T @ d1` | 0.61× | 0.55× | 0.56× | 0.56× | 0.63× |
| `C @ C` | 0.68× | 0.71× | 0.76× | 0.70× | 0.73× |
| `C + C` | 0.63× | 0.48× | 0.52× | 0.49× | 0.38× |
| `C * C` | 0.66× | 0.49× | 0.53× | 0.48× | 0.37× |
| `C * 2.0` | 0.83× | 0.84× | 0.83× | 1.35× | 1.41× |
| `C.T` | 1.03× | 1.00× | 1.01× | 1.03× | 0.99× |
| `C.tocsc()` | 0.71× | 0.67× | 0.55× | 0.71× | 0.70× |
| `C.tocoo()` | 0.86× | 0.78× | 0.87× | 0.79× | 0.83× |
| `C.toarray()` | 0.50× | 0.91× |  |  |  |
| `C.sum()` | 0.82× | 0.86× | 1.11× | 3.9× | 2.9× |
| `C.sum(axis=0)` | 0.65× | 0.66× | 0.61× | 0.60× | 0.63× |
| `C.sum(axis=1)` | 0.66× | 0.98× | 1.07× | 1.05× | 1.05× |
| `C.max(axis=1)` | 1.17× | 1.44× | 1.84× | 1.83× | 1.92× |
| `C.diagonal()` | 0.41× | 0.49× | 0.50× | 0.48× | 0.47× |
| `C[:5]` | 0.76× | 0.73× | 0.72× | 0.75× | 0.75× |
| `C[:, :5]` | 0.72× | 0.75× | 1.15× | 1.21× | 1.19× |
| `C[xp.arange(3)]` | 0.70× | 0.71× | 0.68× | 0.67× | 0.69× |
| `C[1, 2]` | 1.03× | 0.74× | 0.71× | 0.71× | 0.71× |
| `C.multiply(C.T)` | 0.72× | 0.64× | 0.58× | 0.61× | 0.65× |
| `C @ xp.stack([d1, d1], axis=1)` | 0.49× | 0.44× | 0.57× | 0.61× | 0.70× |
| `abs(C)` | 0.96× | 0.94× | 0.98× | 1.30× | 1.40× |
| `C.power(2)` | 0.85× | 0.84× | 0.84× | 1.39× | 1.46× |
| `C.tolil()` | 0.58× | 0.59× | 0.64× |  |  |
| `C.todok()` | 0.82× | 0.62× | 0.73× |  |  |
| `C.tobsr()` | 0.75× | 0.88× | 0.86× | 0.84× | 0.74× |
| `C.todia()` | 1.27× | 1.17× |  |  |  |
| `sparse.csr_array((cd, (ci, cj)), shape=C.shape)` | 0.56× | 0.51× | 0.58× | 0.54× | 0.55× |
| `sparse.eye_array(n)` | 0.68× | 0.67× | 0.71× | 0.91× | 0.98× |
| `sparse.diags_array([x, x[1:]], offsets=[0, 1])` | 0.64× | 0.64× | 0.69× | 0.90× | 0.99× |
| `sparse.kron(C, sparse.eye_array(3))` | 0.73× | 0.53× | 0.41× | 1.04× | 1.17× |
| `sparse.hstack([C, C])` | 0.72× | 0.64× | 0.61× | 0.53× | 0.50× |
| `sparse.vstack([C, C])` | 0.84× | 0.85× | 0.83× | 0.96× | 1.00× |
| `sparse.block_diag([C, C])` | 0.86× | 0.79× | 0.85× | 1.00× | 1.00× |
| `sparse.tril(C)` | 0.88× | 0.91× | 1.54× | 1.92× | 2.4× |
| `sparse.triu(C)` | 0.88× | 0.93× | 1.55× | 1.87× | 2.3× |
| `sparse.find(C)` | 0.78× | 1.61× | 2.4× | 2.5× | 2.9× |
| `sparse.random_array((n, n), density=1 / n, rng=1)` | 1.40× | 1.10× | 0.84× |  |  |
| `sparse.block_array([[C, None], [None, C]])` | 0.88× | 0.83× | 0.83× | 1.09× | 1.10× |
| `C > 0.5` | 0.50× | 0.50× | 0.53× | 0.57× | 0.52× |
| `C.max()` | 0.39× | 0.45× | 0.60× | 1.90× | 2.1× |
| `C.mean(axis=0)` | 0.75× | 0.71× | 0.69× | 0.72× | 0.75× |
| `C.astype(xp.float32)` | 0.78× | 0.79× | 0.73× | 0.82× | 0.85× |
| `C.copy()` | 0.93× | 0.93× | 0.94× | 0.99× | 0.97× |
| `C.count_nonzero()` | 0.98× | 2.4× | 4.2× | 2.5× | 2.5× |
| `C.nonzero()` | 0.85× | 0.82× | 0.94× | 1.03× | 1.30× |
| `C.eliminate_zeros()` | 1.21× | 2.2× | 22× | 9.3× | 5.7× |
| `C.sort_indices()` | 0.99× | 1.02× | 1.00× | 1.01× | 1.01× |
| `sparse.spdiags(x, 0, n, n)` | 1.17× | 1.16× | 1.13× | 1.15× | 1.14× |
| `sparse.swapaxes(C, 0, 1)` | 0.72× | 0.72× | 0.78× | 0.85× | 0.81× |
| `sparse.permute_dims(C, (1, 0))` | 0.90× | 0.82× | 0.86× | 0.81× | 0.85× |
| `sparse.bmat([[C, None], [None, C]])` | 0.86× | 0.85× | 0.84× | 1.08× | 1.36× |
| `sparse.kronsum(K, K)` | 0.58× |  |  |  |  |
| `sparse.issparse(C)` | 2.8× | 2.5× | 2.8× | 2.8× | 3.0× |
| `sparse.identity(n)` | 0.80× | 0.84× | 0.84× | 0.98× | 1.00× |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `sparse.csr_array(D)` | 0.68× | 0.76× | 1.21× | 2.3× | 2.6× |
| `sparse.csc_array(D)` | 0.69× | 0.74× | 1.27× | 2.4× | 2.6× |
| `sparse.coo_array(D)` | 0.90× | 1.05× | 2.1× | 4.1× | 3.6× |
| `sparse.bsr_array(D)` | 0.75× | 0.80× | 1.06× | 1.69× | 2.3× |
| `sparse.dia_array(D)` | 1.15× | 1.20× | 1.70× |  |  |
| `sparse.lil_array(D)` | 0.74× | 0.73× | 0.81× |  |  |
| `sparse.dok_array(D)` | 0.91× | 0.91× | 1.09× |  |  |

## sparse.linalg

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `sparse.linalg.spsolve(K, x)` | 1.37× | 0.96× | 1.12× | 1.22× | 1.29× |
| `sparse.linalg.splu(K).solve(x)` | 1.32× | 0.96× | 1.10× | 1.19× | 1.23× |
| `sparse.linalg.splu(K)` | 1.26× | 0.95× | 1.12× | 1.25× | 1.24× |
| `sparse.linalg.factorized(K)(x)` | 1.34× | 0.96× | 1.06× | 1.25× | 1.26× |
| `sparse.linalg.spilu(K)` | 1.61× | 1.31× | 1.36× | 1.65× | 1.64× |
| `sparse.linalg.spsolve_triangular(KL, x)` | 31× | 12× | 5.4× | 3.2× | 3.0× |
| `sparse.linalg.cg(K, x)[0]` | 9.9× | 3.3× | 1.08× | 1.19× | 0.68× |
| `sparse.linalg.gmres(K, x)[0]` | 12× | 5.2× | 1.52× | 1.68× | 0.70× |
| `sparse.linalg.bicgstab(K, x)[0]` | 9.8× | 3.5× | 1.09× | 1.06× | 0.67× |
| `sparse.linalg.minres(K, x)[0]` | 14× | 5.3× | 1.65× | 1.43× | 1.01× |
| `sparse.linalg.lsqr(K, x)[0]` | 15× | 4.6× | 1.54× | 1.48× | 1.08× |
| `sparse.linalg.lsmr(K, x)[0]` | 16× | 4.3× | 1.31× | 1.01× | 0.75× |
| `sparse.linalg.eigsh(K, 3)[0]` | 4.0× | 2.1× |  |  |  |
| `sparse.linalg.eigs(K, 3)[0]` | 1.73× | 1.20× |  |  |  |
| `sparse.linalg.svds(K, 3)[1]` | 5.7× | 2.7× |  |  |  |
| `sparse.linalg.norm(K)` | 0.92× | 0.91× | 1.11× | 0.85× | 1.70× |
| `sparse.linalg.expm(K)` | 2.4× | 1.06× |  |  |  |
| `sparse.linalg.expm_multiply(K, x)` | 7.2× | 1.95× | 0.62× |  |  |
| `sparse.linalg.inv(K)` | 6.5× | 2.3× |  |  |  |
| `sparse.linalg.onenormest(K)` | 8.0× | 3.3× | 2.1× |  |  |
| `sparse.linalg.aslinearoperator(K) @ x` | 0.93× | 0.87× | 0.62× | 0.51× | 0.58× |
| `sparse.linalg.bicg(K, x)[0]` | 12× | 4.3× | 1.36× | 1.03× | 0.76× |
| `sparse.linalg.cgs(K, x)[0]` | 9.5× | 3.5× | 1.12× | 0.90× | 0.89× |
| `sparse.linalg.qmr(K, x)[0]` | 15× | 5.3× | 1.62× | 1.24× | 0.84× |
| `sparse.linalg.tfqmr(K, x)[0]` | 13× | 4.5× | 1.34× | 1.13× | 0.86× |
| `sparse.linalg.lgmres(K, x)[0]` | 7.7× | 4.2× | 1.32× | 0.78× | 0.43× |
| `sparse.linalg.gcrotmk(K, x)[0]` | 7.4× | 4.1× | 1.31× | 0.66× | 0.48× |
| `sparse.linalg.matrix_power(K, 3)` | 0.81× | 0.73× | 0.65× | 0.60× | 0.51× |
| `sparse.linalg.spbandwidth(K)` | 0.27× | 0.33× | 0.34× | 0.58× | 0.76× |
| `sparse.linalg.is_sptriangular(KL)` | 0.36× | 0.40× | 0.52× | 0.61× | 0.95× |
| `sparse.linalg.lobpcg(K, x[:, None], tol=1e-8, maxiter=200)[0]` | 12× | 5.7× |  |  |  |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `sparse.linalg.LaplacianNd((r, r)).tosparse()` | 0.81× | 0.77× | 0.53× | 0.42× | 0.42× |

## sparse.csgraph

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `sparse.csgraph.shortest_path(G)` | 1.20× | 4.3× |  |  |  |
| `sparse.csgraph.dijkstra(G, indices=0)` | 0.92× | 1.22× | 1.15× | 0.94× | 0.75× |
| `sparse.csgraph.dijkstra(G)` | 1.22× | 4.2× |  |  |  |
| `sparse.csgraph.bellman_ford(G, indices=0)` | 3.8× | 42× | 586× |  |  |
| `sparse.csgraph.johnson(G)` | 1.33× | 4.7× |  |  |  |
| `sparse.csgraph.floyd_warshall(G)` | 3.9× | 1.81× |  |  |  |
| `sparse.csgraph.connected_components(G)` | 6.1× | 1.86× | 0.96× | 1.01× | 0.89× |
| `sparse.csgraph.minimum_spanning_tree(G)` | 0.77× | 1.17× | 1.34× | 1.20× | 0.59× |
| `sparse.csgraph.breadth_first_order(G, 0)` | 0.86× | 0.78× | 0.93× | 0.87× | 0.91× |
| `sparse.csgraph.depth_first_order(G, 0)` | 0.99× | 0.98× | 1.15× | 1.03× | 1.07× |
| `sparse.csgraph.laplacian(G)` | 0.71× | 0.70× | 0.69× | 0.84× | 0.99× |
| `sparse.csgraph.reverse_cuthill_mckee(G)` | 0.86× | 0.88× | 0.83× | 0.92× | 1.04× |
| `sparse.csgraph.maximum_bipartite_matching(G)` | 1.09× | 1.16× | 1.18× | 0.98× |  |
| `sparse.csgraph.structural_rank(G)` | 1.17× | 1.15× | 1.18× | 0.97× |  |
| `sparse.csgraph.maximum_flow(GI, 0, 1).flow_value` | 2.6× | 1.26× | 1.08× | 1.03× | 1.07× |
| `sparse.csgraph.breadth_first_tree(G, 0)` | 0.92× | 0.94× | 0.96× | 0.98× | 1.14× |
| `sparse.csgraph.min_weight_full_bipartite_matching(C + eye)` | 0.96× | 1.05× |  |  |  |
| `sparse.csgraph.depth_first_tree(G, 0)` | 0.93× | 0.94× | 1.18× | 1.06× | 1.09× |
| `sparse.csgraph.csgraph_to_dense(G)` | 1.28× | 1.08× |  |  |  |
| `sparse.csgraph.yen(G, 0, 1, 2)` | 1.33× |  |  |  |  |
| `sparse.csgraph.construct_dist_matrix(G, sparse.csgraph.shortest_path(G, return_predecessors=True)[1])` | 1.22× |  |  |  |  |

| square matrix | 10×10 | 32×32 | 100×100 |
|---|---:|---:|---:|
| `sparse.csgraph.csgraph_from_dense(D)` | 1.94× | 2.1× | 2.3× |
| `sparse.csgraph.csgraph_masked_from_dense(D)` | 3.2× | 3.2× | 3.0× |

## fft

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `fft.fft(x)` | 1.48× | 1.20× | 0.89× | 1.17× | 1.21× |
| `fft.fft(z)` | 1.59× | 1.01× | 0.91× | 1.36× | 2.3× |
| `fft.ifft(z)` | 1.48× | 1.03× | 0.95× | 1.30× | 2.00× |
| `fft.rfft(x)` | 1.45× | 1.23× | 0.91× | 1.18× | 1.44× |
| `fft.irfft(z)` | 1.21× | 0.56× | 0.63× | 0.75× | 0.79× |
| `fft.dct(x)` | 1.08× | 0.92× | 0.76× | 0.49× | 0.69× |
| `fft.dst(x)` | 1.09× | 0.89× | 0.74× | 0.47× | 0.69× |
| `fft.idct(x)` | 1.11× | 0.94× | 0.78× | 0.53× | 0.68× |
| `fft.dct(x, type=1)` | 0.97× | 0.54× | 0.58× | 0.71× | 0.78× |
| `fft.dct(x, type=4)` | 1.19× | 0.98× | 0.80× | 0.64× | 0.87× |
| `fft.hfft(z)` | 1.20× | 0.55× | 0.62× | 0.77× | 0.80× |
| `fft.fht(y, 0.1, 0.5)` | 1.29× | 0.48× | 0.37× | 0.39× | 0.41× |
| `fft.ifht(y, 0.1, 0.5)` | 1.29× | 0.49× | 0.39× | 0.39× | 0.46× |
| `fft.fftfreq(n)` | 4.2× | 3.2× | 2.1× | 2.6× | 3.2× |
| `fft.rfftfreq(n)` | 2.7× | 2.5× | 1.83× | 1.56× | 2.3× |
| `fft.fftshift(x)` | 11× | 10.0× | 3.3× | 1.51× | 1.06× |
| `fft.ifftshift(x)` | 11× | 9.7× | 3.4× | 1.35× | 1.07× |
| `fft.next_fast_len(n + 2)` | 0.23× | 0.26× | 0.26× | 0.26× | 0.27× |
| `fft.prev_fast_len(n + 2)` | 0.22× | 0.26× | 0.26× | 0.26× | 0.27× |
| `fft.ihfft(x)` | 1.42× | 1.26× | 0.96× | 1.30× | 1.46× |
| `fft.idst(x)` | 1.09× | 0.92× | 0.77× | 0.57× | 0.62× |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `fft.fft2(I)` | 1.13× | 0.65× | 0.38× | 0.77× | 0.94× |
| `fft.rfft2(I)` | 1.16× | 0.76× | 0.48× | 1.10× | 1.42× |
| `fft.fftn(I)` | 1.20× | 0.65× | 0.36× | 0.95× | 1.00× |
| `fft.dctn(I)` | 1.07× | 0.61× | 0.36× | 0.46× | 0.45× |
| `fft.fft(I, axis=0)` | 1.45× | 0.71× | 0.41× | 1.22× | 1.35× |
| `fft.ifft2(Z)` | 1.08× | 0.68× | 0.55× | 1.66× | 1.25× |
| `fft.ifftn(Z)` | 1.13× | 0.66× | 0.56× | 1.35× | 1.38× |
| `fft.irfft2(Z)` | 1.16× | 0.65× | 0.63× | 1.37× | 1.50× |
| `fft.rfftn(I)` | 1.27× | 0.75× | 0.48× | 1.23× | 1.38× |
| `fft.irfftn(Z)` | 1.20× | 0.64× | 0.64× | 1.39× | 1.18× |
| `fft.hfft2(Z)` | 1.04× | 0.65× | 0.66× | 1.36× | 1.29× |
| `fft.ihfft2(I)` | 1.04× | 0.69× | 0.49× | 1.40× | 1.28× |
| `fft.hfftn(Z)` | 1.06× | 0.64× | 0.66× | 1.43× | 1.13× |
| `fft.ihfftn(I)` | 1.09× | 0.69× | 0.49× | 1.52× | 1.06× |
| `fft.idctn(I)` | 1.01× | 0.58× | 0.35× | 0.57× | 0.47× |
| `fft.dstn(I)` | 1.04× | 0.59× | 0.33× | 0.51× | 0.42× |
| `fft.idstn(I)` | 1.00× | 0.60× | 0.37× | 0.47× | 0.49× |

| call | one size |
|---|---:|
| `fft.fhtoffset(0.1, 0.5)` | 4.0× |

## fftpack

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `fftpack.fft(x)` | 1.14× | 1.07× | 0.89× | 1.13× | 1.38× |
| `fftpack.rfft(x)` | 0.69× | 0.78× | 0.78× | 0.92× | 1.07× |
| `fftpack.irfft(x)` | 0.64× | 0.69× | 0.70× | 0.78× | 1.07× |
| `fftpack.dct(x)` | 0.68× | 0.73× | 0.71× | 0.49× | 0.69× |
| `fftpack.diff(x)` | 1.51× | 0.95× | 0.70× | 0.84× | 0.94× |
| `fftpack.hilbert(x)` | 1.68× | 1.09× | 0.78× | 0.88× | 0.97× |
| `fftpack.tilbert(x, 1.0)` | 1.46× | 0.92× | 0.68× | 0.80× | 0.97× |
| `fftpack.next_fast_len(n + 2)` | 0.43× | 0.50× | 0.59× | 0.69× | 0.77× |
| `fftpack.ifft(x)` | 1.19× | 1.11× | 0.92× | 1.05× | 1.41× |
| `fftpack.idct(x)` | 0.69× | 0.74× | 0.74× | 0.53× | 0.60× |
| `fftpack.dst(x)` | 0.67× | 0.73× | 0.72× | 0.50× | 0.64× |
| `fftpack.idst(x)` | 0.68× | 0.73× | 0.75× | 0.54× | 0.58× |
| `fftpack.itilbert(x, 1.0)` | 1.46× | 0.93× | 0.69× | 0.80× | 0.92× |
| `fftpack.ihilbert(x)` | 1.87× | 1.15× | 0.80× | 0.93× | 1.13× |
| `fftpack.cc_diff(x, 2 / n, 1 / n)` | 1.32× | 0.64× | 0.50× | 0.65× | 0.75× |
| `fftpack.sc_diff(x, 2 / n, 1 / n)` | 1.25× | 0.61× | 0.47× | 0.61× | 0.77× |
| `fftpack.cs_diff(x, 2 / n, 1 / n)` | 1.27× | 0.68× | 0.49× | 0.65× | 0.78× |
| `fftpack.ss_diff(x, 2 / n, 1 / n)` | 1.25× | 0.62× | 0.43× | 0.58× | 0.74× |

| square matrix | 10×10 | 32×32 | 100×100 | 316×316 | 1000×1000 |
|---|---:|---:|---:|---:|---:|
| `fftpack.fft2(I)` | 0.98× | 0.59× | 0.41× | 1.04× | 0.84× |
| `fftpack.ifft2(Z)` | 0.94× | 0.62× | 0.66× | 1.49× | 1.23× |
| `fftpack.fftn(I)` | 1.02× | 0.58× | 0.42× | 1.06× | 0.82× |
| `fftpack.ifftn(Z)` | 0.97× | 0.60× | 0.62× | 1.69× | 1.30× |
| `fftpack.dctn(I)` | 0.78× | 0.51× | 0.32× | 0.53× | 0.48× |
| `fftpack.idctn(I)` | 0.75× | 0.49× | 0.33× | 0.40× | 0.44× |
| `fftpack.dstn(I)` | 0.76× | 0.50× | 0.36× | 0.39× | 0.49× |
| `fftpack.idstn(I)` | 0.75× | 0.49× | 0.33× | 0.45× | 0.53× |

## constants

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `constants.convert_temperature(x, "C", "K")` | 0.86× | 0.87× | 0.82× | 1.10× | 2.7× |
| `constants.lambda2nu(y)` | 0.99× | 1.00× | 0.87× | 0.90× | 2.7× |
| `constants.nu2lambda(y)` | 0.96× | 1.01× | 0.86× | 0.89× | 2.5× |

| call | one size |
|---|---:|
| `constants.value("electron mass")` | 0.93× |
| `constants.find("mass")` | 1.05× |
| `constants.precision("electron mass")` | 1.03× |
| `constants.unit("electron mass")` | 0.97× |

## differentiate

| elements | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|
| `differentiate.derivative(xp.exp, u).df` | 2.5× | 1.18× | 0.64× | 0.61× | 0.76× |
| `differentiate.derivative(xp.sin, u).df` | 2.3× | 1.23× | 0.70× | 0.60× | 0.72× |
| `differentiate.jacobian(lambda a: xp.sin(a), u).df` | 1.20× |  |  |  |  |

| call | one size |
|---|---:|
| `differentiate.hessian(lambda a: xp.sum(a**2 * a, axis=0), u[:3]).ddf` | 3.2× |

## Not timed: the result differs from SciPy's

| case | sizes | how | what is known |
|---|---|---|---|
| `special.itairy(x)` | 100, 1,000, 10,000, 100,000, 1,000,000 | part 0: 78 of 100 values differ, most at 14: 0.333103154535479 vs 0.333329223060284 | sciers is the closer one: within 1e-14 of mpmath, SciPy within 7e-4 |
| `special.pbvv(w, y)` | 100, 1,000, 10,000, 100,000 | part 0: 2 of 100 values differ, most at 43: 72.24859752519369 vs 72.24861762683472 | sciers is the closer one: within 1e-13 of mpmath, SciPy within 3e-7 |
| `special.ncfdtri(w, y, 2.0, u)` | 1,000 | 7 of 1000 values differ, most at 553: inf vs 5.208173939717738e+16 | sciers is the closer one: SciPy gives infinity for some quantiles that exist |
| `special.fdtridfd(w, u, y)` | 100, 10,000 | 1 of 100 values differ, most at 56: 1e+100 vs 0.22872602601916495 | sciers is the closer one: put back into fdtr, its value holds to 16 digits, and SciPy gives 1e100 |
| `special.ncfdtridfd(w, u, 2.0, y)` | 100, 1,000 | 14 of 100 values differ, most at 21: 1e-100 vs 1e+100 | sciers is the closer one where an answer exists; where none does, both stop at a bound, not at the same one |
| `special.ncfdtrinc(w, y, u, y)` | 100, 1,000 | 81 of 100 values differ, most at 33: 0.7184415696932862 vs 0.7186450477975435 | sciers is the closer one: put back into ncfdtr, the median error is 5e-15 for sciers, 3e-5 for SciPy |
| `special.nctdtrinc(w, u, y)` | 100, 1,000 | 84 of 100 values differ, most at 97: 14.170759910364412 vs 14.17075304523544 | sciers is the closer one: put back into nctdtr, the median error is 6e-16 for sciers, 1e-8 for SciPy |
| `special.obl_rad2(1, 2, 1.0, u)` | 100, 1,000 | part 0: 100 of 100 values differ, most at 98: -8.92594489390478 vs -14.65534703561199 | sciers is the closer one: the Wronskian holds to 2e-15 for sciers, and not at all for SciPy |
| `special.pro_rad2(1, 2, 1.0, w)` | 100, 1,000 | part 0: 13 of 100 values differ, most at 23: -0.9022256957099556 vs -1.1112283780323704 | sciers is the closer one: the Wronskian holds to 2e-15 for sciers, to 0.12 for SciPy |
| `special.y0_zeros(20)` | one size | part 0: 1 of 20 values differ, most at 4: (13.361097492781417+0j) vs (13.361097473872764+0j) | sciers is the closer one: the fifth zero of SciPy is off by 2e-8 |
| `special.y1_zeros(20)` | one size | part 1: 1 of 20 values differ, most at 4: (0.20654710988218597+0j) vs (0.2065471103565926+0j) | sciers is the closer one: the fifth zero of SciPy is off by 1e-8 |
| `special.y1p_zeros(20)` | one size | part 0: 1 of 20 values differ, most at 3: (13.285758175575985+0j) vs (13.285758156782853+0j) | sciers is the closer one: within 2e-14 of mpmath, SciPy within 2e-8 |
| `linalg.det(Z)` | 1,000,000 | 1 of 1 values differ, most at 0: (inf-infj) vs (nan+nanj) | the determinant is too large for a float: SciPy gives infinities, sciers NaN |
| `stats.levy_stable.pdf(x, 1.5, 0.5)` | 100 | 1 of 100 values differ, most at 39: 0.2541126866022294 vs 0.25461791390591065 | sciers is the closer one: within 1e-15 of mpmath at the value that differs, SciPy within 5e-4 |
| `stats.cramervonmises(x, "norm")` | 1,000,000 | 1 of 1 values differ, most at 0: nan vs 0.0 | the p-value is 0 to all digits: SciPy gives NaN at 1,000,000 elements |
| `fftpack.shift(x, 0.5)` | 100, 1,000, 10,000, 100,000, 1,000,000 | 100 of 100 values differ, most at 90: -0.00798558410091832 vs -0.014190042321397414 | a difference on purpose, for an even number of points: see COMPATIBILITY.md |
| `stats.kstwobign.pdf(u)` | 100, 1,000, 10,000, 100,000, 1,000,000 | 8 of 100 values differ, most at 49: 1.5886641811995994 vs 1.5886641338942933 | sciers is the closer one: within 3e-15 of mpmath, SciPy within 3e-8 |

## Notes

- `interpolate.splev(q, interpolate.splrep(s, x))`: the points `q` are not sorted, for which SciPy takes quadratic time; so for the other splines at `q`.
- `sparse.random_array((n, n), density=1 / n, rng=1)`: stops at 10,000, as sciers runs out of memory at 100,000: it makes n**2 numbers.

## Timed, but the result has no numbers to compare

`linalg.blas.get_blas_funcs("dot", (x,))`, `linalg.lapack.get_lapack_funcs("getrf", (A,))`, `interpolate.LinearNDInterpolator(Q, x[:len(Q)])`, `interpolate.CloughTocher2DInterpolator(Q, x[:len(Q)])`.

## Not timed yet

`cluster.hierarchy.average`, `cluster.hierarchy.centroid`, `cluster.hierarchy.complete`, `cluster.hierarchy.correspond`, `cluster.hierarchy.from_mlab_linkage`, `cluster.hierarchy.is_valid_im`, `cluster.hierarchy.leaders`, `cluster.hierarchy.maxRstat`, `cluster.hierarchy.median`, `cluster.hierarchy.num_obs_linkage`, `cluster.hierarchy.single`, `cluster.hierarchy.to_tree`, `cluster.hierarchy.ward`, `cluster.hierarchy.weighted`, `cluster.vq.py_vq`, `fftpack.fftfreq`, `fftpack.fftshift`, `fftpack.ifftshift`, `fftpack.rfftfreq`, `integrate.qmc_quad`, `interpolate.BPoly`, `interpolate.LSQSphereBivariateSpline`, `interpolate.NdBSpline`, `interpolate.NdPPoly`, `interpolate.RectSphereBivariateSpline`, `interpolate.SmoothSphereBivariateSpline`, `interpolate.bisplev`, `interpolate.generate_knots`, `interpolate.interp2d`, `linalg.cdf2rdf`, `linalg.clarkson_woodruff_transform`, `linalg.find_best_blas_type`, `linalg.get_blas_funcs`, `linalg.get_lapack_funcs`, `linalg.rsf2csf`, `linalg.interpolative.estimate_rank`, `linalg.interpolative.estimate_spectral_norm`, `linalg.interpolative.estimate_spectral_norm_diff`, `linalg.interpolative.id_to_svd`, `linalg.interpolative.interp_decomp`, `linalg.interpolative.reconstruct_interp_matrix`, `linalg.interpolative.reconstruct_matrix_from_id`, `linalg.interpolative.reconstruct_skel_matrix`, `linalg.interpolative.svd`, `ndimage.generic_filter1d`, `optimize.bracket`, `optimize.excitingmixing`, `optimize.fmin_cobyla`, `optimize.elementwise.bracket_minimum`, `signal.CZT`, `signal.ShortTimeFFT`, `signal.ZoomFFT`, `signal.abcd_normalize`, `signal.band_stop_obj`, `signal.bilinear_zpk`, `signal.closest_STFT_dual_window`, `signal.czt_points`, `signal.dbode`, `signal.findfreqs`, `signal.freqs_zpk`, `signal.freqz_zpk`, `signal.invresz`, `signal.kaiser_atten`, `signal.lp2bp_zpk`, `signal.lp2bs_zpk`, `signal.lp2hp_zpk`, `signal.lp2lp_zpk`, `signal.normalize`, `signal.residuez`, `signal.sos2zpk`, `signal.sosfreqz`, `signal.spline_filter`, `signal.ss2zpk`, `signal.zpk2sos`, `signal.zpk2ss`, `sparse.expand_dims`, `sparse.get_index_dtype`, `sparse.matrix_transpose`, `sparse.safely_cast_index_arrays`, `sparse.csgraph.csgraph_from_masked`, `sparse.csgraph.csgraph_to_masked`, `sparse.csgraph.reconstruct_path`, `sparse.linalg.funm_multiply_krylov`, `special.bei_zeros`, `special.beip_zeros`, `special.bernoulli`, `special.berp_zeros`, `special.c_roots`, `special.chebyc`, `special.chebys`, `special.genlaguerre`, `special.hermitenorm`, `special.jnyn_zeros`, `special.kei_zeros`, `special.keip_zeros`, `special.ker_zeros`, `special.kerp_zeros`, `special.obl_ang1_cv`, `special.obl_rad1_cv`, `special.obl_rad2_cv`, `special.pbdn_seq`, `special.pro_ang1_cv`, `special.pro_rad1_cv`, `special.pro_rad2_cv`, `special.roots_chebyc`, `special.roots_chebys`, `special.roots_sh_chebyt`, `special.roots_sh_chebyu`, `special.s_roots`, `special.sh_chebyt`, `special.sh_chebyu`, `special.sh_jacobi`, `special.sh_legendre`, `special.ts_roots`, `special.us_roots`, `stats.Binomial`, `stats.Logistic`, `stats.Mixture`, `stats.Normal`, `stats.Uniform`, `stats.abs`, `stats.binned_statistic_dd`, `stats.bws_test`, `stats.dirichlet_multinomial`, `stats.dunnett`, `stats.estimated_cdf`, `stats.exp`, `stats.fit`, `stats.goodness_of_fit`, `stats.invwishart`, `stats.kstatvar`, `stats.log`, `stats.make_distribution`, `stats.matrix_t`, `stats.monte_carlo_test`, `stats.multiscale_graphcorr`, `stats.mvsdist`, `stats.normal_inverse_gamma`, `stats.order_statistic`, `stats.power`, `stats.rv_histogram`, `stats.sobol_indices`, `stats.truncate`, `stats.qmc.MultinomialQMC`, `stats.qmc.MultivariateNormalQMC`, `stats.qmc.PoissonDisk`, `stats.qmc.update_discrepancy`, `stats.sampling.DiscreteAliasUrn`, `stats.sampling.DiscreteGuideTable`, `stats.sampling.FastGeneratorInversion`, `stats.sampling.NumericalInverseHermite`, `stats.sampling.NumericalInversePolynomial`, `stats.sampling.RatioUniforms`, `stats.sampling.SimpleRatioUniforms`, `stats.sampling.TransformedDensityRejection`.

## Not in sciers

SciPy deprecates these: `interpolate.approximate_taylor_polynomial`, `interpolate.lagrange`, `interpolate.pade`, `spatial.distance_matrix`, `spatial.minkowski_distance`, `spatial.minkowski_distance_p`, `spatial.tsearch`.

## Aliases

The same function under another name, timed once: `linalg.solve_lyapunov` is `linalg.solve_continuous_lyapunov`, `signal.windows.get_window` is `signal.get_window`, `special.cg_roots` is `special.roots_gegenbauer`, `special.h_roots` is `special.roots_hermite`, `special.he_roots` is `special.roots_hermitenorm`, `special.j_roots` is `special.roots_jacobi`, `special.js_roots` is `special.roots_sh_jacobi`, `special.l_roots` is `special.roots_laguerre`, `special.la_roots` is `special.roots_genlaguerre`, `special.p_roots` is `special.roots_legendre`, `special.ps_roots` is `special.roots_sh_legendre`, `special.t_roots` is `special.roots_chebyt`, `special.u_roots` is `special.roots_chebyu`, `stats.contingency.chi2_contingency` is `stats.chi2_contingency`, `stats.mstats.chisquare` is `stats.chisquare`, `stats.mstats.gmean` is `stats.gmean`, `stats.mstats.hmean` is `stats.hmean`, `stats.mstats.meppf` is `stats.mstats.plotting_positions`, `stats.mstats.zmap` is `stats.zmap`, `stats.mstats.zscore` is `stats.zscore`.

## Not timed: nothing to time

- A type or class: nothing to time by itself: `cluster.hierarchy.ClusterNode`, `cluster.hierarchy.DisjointSet`, `integrate.BDF`, `integrate.DOP853`, `integrate.DenseOutput`, `integrate.LSODA`, `integrate.OdeSolution`, `integrate.OdeSolver`, `integrate.RK23`, `integrate.RK45`, `integrate.Radau`, `integrate.complex_ode`, `integrate.ode`, `interpolate.BivariateSpline`, `optimize.BFGS`, `optimize.BroydenFirst`, `optimize.HessianUpdateStrategy`, `optimize.InverseJacobian`, `optimize.KrylovJacobian`, `optimize.LbfgsInvHessProduct`, `optimize.LinearConstraint`, `optimize.NonlinearConstraint`, `optimize.OptimizeResult`, `optimize.RootResults`, `optimize.SR1`, `signal.StateSpace`, `signal.TransferFunction`, `signal.ZerosPolesGain`, `signal.dlti`, `signal.lti`, `sparse.sparray`, `sparse.spmatrix`, `sparse.linalg.LinearOperator`, `sparse.linalg.SuperLU`, `spatial.Rectangle`, `stats.BootstrapMethod`, `stats.CensoredData`, `stats.Covariance`, `stats.MonteCarloMethod`, `stats.PermutationMethod`, `stats.rv_continuous`, `stats.rv_discrete`, `stats.qmc.QMCEngine`.
- An exception or warning: `cluster.hierarchy.ClusterWarning`, `cluster.vq.ClusterError`, `constants.ConstantWarning`, `integrate.IntegrationWarning`, `integrate.ODEintWarning`, `linalg.LinAlgError`, `linalg.LinAlgWarning`, `optimize.NoConvergence`, `optimize.OptimizeWarning`, `signal.BadCoefficients`, `sparse.SparseEfficiencyWarning`, `sparse.SparseWarning`, `sparse.csgraph.NegativeCycleError`, `sparse.linalg.ArpackError`, `sparse.linalg.ArpackNoConvergence`, `sparse.linalg.MatrixRankWarning`, `spatial.QhullError`, `special.SpecialFunctionError`, `special.SpecialFunctionWarning`, `stats.ConstantInputWarning`, `stats.DegenerateDataWarning`, `stats.FitError`, `stats.NearConstantInputWarning`, `stats.sampling.UNURANError`.
- Configuration or state: `cluster.hierarchy.set_link_color_palette`, `fft.get_workers`, `fft.register_backend`, `fft.set_backend`, `fft.set_global_backend`, `fft.set_workers`, `fft.skip_backend`, `optimize.linprog_verbose_callback`, `optimize.show_options`, `sparse.linalg.use_solver`, `special.errstate`, `special.geterr`, `special.seterr`.
- An older name or an older class of what is timed under its newer one: `sparse.bsr_matrix`, `sparse.coo_matrix`, `sparse.csc_matrix`, `sparse.csr_matrix`, `sparse.dia_matrix`, `sparse.diags`, `sparse.dok_matrix`, `sparse.eye`, `sparse.isspmatrix`, `sparse.isspmatrix_bsr`, `sparse.isspmatrix_coo`, `sparse.isspmatrix_csc`, `sparse.isspmatrix_csr`, `sparse.isspmatrix_dia`, `sparse.isspmatrix_dok`, `sparse.isspmatrix_lil`, `sparse.lil_matrix`, `sparse.rand`, `sparse.random`.
- File I/O: `sparse.load_npz`, `sparse.save_npz`.
- Plotting: `spatial.convex_hull_plot_2d`, `spatial.delaunay_plot_2d`, `spatial.voronoi_plot_2d`, `stats.boxcox_normplot`, `stats.ppcc_plot`, `stats.yeojohnson_normplot`.
- A masked-array version of a function of stats; some of `stats.mstats` are timed, not all of them: `stats.mstats.argstoarray`, `stats.mstats.brunnermunzel`, `stats.mstats.compare_medians_ms`, `stats.mstats.count_tied_groups`, `stats.mstats.describe`, `stats.mstats.f_oneway`, `stats.mstats.find_repeats`, `stats.mstats.friedmanchisquare`, `stats.mstats.hdmedian`, `stats.mstats.hdquantiles_sd`, `stats.mstats.idealfourths`, `stats.mstats.kendalltau`, `stats.mstats.kendalltau_seasonal`, `stats.mstats.kruskal`, `stats.mstats.kruskalwallis`, `stats.mstats.ks_1samp`, `stats.mstats.ks_2samp`, `stats.mstats.ks_twosamp`, `stats.mstats.kstest`, `stats.mstats.kurtosis`, `stats.mstats.kurtosistest`, `stats.mstats.linregress`, `stats.mstats.mannwhitneyu`, `stats.mstats.median_cihs`, `stats.mstats.mjci`, `stats.mstats.mode`, `stats.mstats.moment`, `stats.mstats.mquantiles_cimj`, `stats.mstats.msign`, `stats.mstats.normaltest`, `stats.mstats.obrientransform`, `stats.mstats.pearsonr`, `stats.mstats.pointbiserialr`, `stats.mstats.rankdata`, `stats.mstats.rsh`, `stats.mstats.scoreatpercentile`, `stats.mstats.sem`, `stats.mstats.sen_seasonal_slopes`, `stats.mstats.siegelslopes`, `stats.mstats.skew`, `stats.mstats.skewtest`, `stats.mstats.spearmanr`, `stats.mstats.theilslopes`, `stats.mstats.tmax`, `stats.mstats.tmean`, `stats.mstats.tmin`, `stats.mstats.trim`, `stats.mstats.trima`, `stats.mstats.trimboth`, `stats.mstats.trimmed_mean_ci`, `stats.mstats.trimmed_std`, `stats.mstats.trimmed_stde`, `stats.mstats.trimmed_var`, `stats.mstats.trimr`, `stats.mstats.trimtail`, `stats.mstats.tsem`, `stats.mstats.ttest_1samp`, `stats.mstats.ttest_ind`, `stats.mstats.ttest_onesamp`, `stats.mstats.ttest_rel`, `stats.mstats.tvar`, `stats.mstats.variation`.
