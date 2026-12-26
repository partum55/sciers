"""The continuous distributions that need series, integrals or special functions of their own, ``argus`` to
``vonmises``. Their functions are in the Rust core; here are their parameters, their samplers, their moments and their
own ways to fit, which follow ``_continuous_distns.py`` of SciPy (see THIRD_PARTY.md).
"""

import numers as _nm

from ... import optimize as _optimize
from ... import special as _sc
from ._closed import invgauss
from ._continuous import _call_super_mom, _check_fit_input_parameters, _positive, chi2, norm
from ._core import call, from_core
from ._elementary import _from_zero, _NoShapes, _OneShape, _real
from ._infrastructure import _ShapeInfo, _skew, _vectorize_rvs_over_shapes, rv_continuous

__all__ = ["argus", "crystalball", "gausshyper", "genhyperbolic", "geninvgauss", "irwinhall", "jf_skew_t", "ksone",
           "kstwo", "kstwobign", "landau", "ncf", "nct", "ncx2", "norminvgauss", "pearson3", "rel_breitwigner",
           "rice", "skewnorm", "vonmises", "vonmises_line"]

_SQRT_PI = _nm.sqrt(_nm.pi)


def _count(name):
    return _ShapeInfo(name, True, (1, _nm.inf), (True, False))


@from_core("chi", without="_stats _entropy")
class argus_gen(_OneShape):
    """The ARGUS distribution."""

    _shape = "chi"

    def _stats(self, chi):
        # The higher moments have no formula here; the generic methods integrate them.
        mean, variance, _, _ = call("argus", "stats", chi)
        return mean, variance, None, None

    def _rvs(self, chi, size=None, random_state=None):
        return _vectorize_rvs_over_shapes(self._rvs_one)(chi, size=size, random_state=random_state)

    def _rvs_one(self, chi, size, random_state):
        chi = float(_nm.asarray(chi))
        total = int(_nm.prod(size))
        x = _nm.zeros(total)
        done = 0
        square = chi * chi
        # Three rejection methods, for a small, a middle and a large curvature.
        while done < total:
            k = total - done
            if chi <= 0.5:
                u = random_state.uniform(size=k)
                z = random_state.uniform(size=k) ** (2 / 3)
                accept = _nm.log(u) <= -square / 2 * z
                drawn = _nm.sqrt(1 - z[accept])
            elif chi <= 1.8:
                u = random_state.uniform(size=k)
                v = random_state.uniform(size=k)
                z = 2 * _nm.log(_nm.exp(-square / 2) * (1 - v) + v) / square
                drawn = _nm.sqrt(1 + z[u**2 + z <= 0])
            else:
                g = random_state.standard_gamma(1.5, size=k)
                drawn = g[g <= square / 2]
            x[done:done + len(drawn)] = drawn
            done += len(drawn)
        if chi > 1.8:
            x = _nm.sqrt(1 - 2 * x / square)
        return x.reshape(size)


@from_core("beta m", without="_stats _entropy")
class crystalball_gen(rv_continuous):
    """The Crystal Ball distribution."""

    def _argcheck(self, beta, m):
        return (m > 1) & (beta > 0)

    def _shape_info(self):
        return [_positive("beta"), _ShapeInfo("m", False, (1, _nm.inf), (False, False))]

    def _fitstart(self, data):
        return super()._fitstart(data, args=(1, 1.5))

    def _munp(self, n, beta, m):
        def moment(n, beta, m):
            mass = m / beta / (m - 1) * _nm.exp(-(beta**2) / 2.0) + _nm.sqrt(2 * _nm.pi) * norm.cdf(beta)
            start = m / beta - beta
            core = 2 ** ((n - 1) / 2.0) * _sc.gamma((n + 1) / 2) * (
                1.0 + (-1) ** n * _sc.gammainc((n + 1) / 2, beta**2 / 2))
            # The tail, term by term of the binomial formula. Its powers of `m / beta` are taken as one.
            tail = 0.0
            for k in range(n + 1):
                tail += (_sc.comb(n, k) * start ** (n - k) * (-1) ** k / (m - k - 1) * (m / beta) ** (k + 1)
                         * _nm.exp(-(beta**2) / 2.0))
            return (tail + core) / mass

        n = int(n)
        beta, m = _nm.broadcast_arrays(_nm.asarray(beta, dtype=_nm.float64), _nm.asarray(m, dtype=_nm.float64))
        out = _nm.full(beta.shape, _nm.inf)
        flat = out.ravel()
        for i, (b, order) in enumerate(zip(beta.ravel().tolist(), m.ravel().tolist())):
            if n + 1 < order:
                flat[i] = moment(n, b, order)
        return flat.reshape(beta.shape)


@from_core("a b c z", without="_stats _entropy")
class gausshyper_gen(rv_continuous):
    """Gauss's hypergeometric distribution."""

    def _argcheck(self, a, b, c, z):
        return (a > 0) & (b > 0) & ~_nm.isnan(c) & (z > -1)

    def _shape_info(self):
        return [_positive("a"), _positive("b"), _real("c"), _ShapeInfo("z", False, (-1, _nm.inf), (False, False))]

    def _munp(self, n, a, b, c, z):
        ratio = _sc.beta(n + a, b) / _sc.beta(a, b)
        return ratio * _sc.hyp2f1(c, a + n, a + b + n, -z) / _sc.hyp2f1(c, a, a + b, -z)


@from_core("p a b", without="_stats _entropy")
class genhyperbolic_gen(rv_continuous):
    """The generalized hyperbolic distribution."""

    def _argcheck(self, p, a, b):
        return ((_nm.abs(b) < a) & (p >= 0)) | ((_nm.abs(b) <= a) & (p < 0))

    def _shape_info(self):
        return [_real("p"), _from_zero("a"), _real("b")]

    def _fitstart(self, data):
        return super()._fitstart(data, args=(1, 1, 0.5))

    def _rvs(self, p, a, b, size=None, random_state=None):
        root = _nm.float_power(_nm.float_power(a, 2) - _nm.float_power(b, 2), 0.5)
        mixing = geninvgauss.rvs(p=p, b=root, scale=1 / root, size=size, random_state=random_state)
        return b * mixing + _nm.sqrt(mixing) * norm.rvs(size=size, random_state=random_state)

    def _stats(self, p, a, b):
        p, a, b = _nm.broadcast_arrays(p, a, b)
        root = _nm.float_power(_nm.float_power(a, 2) - _nm.float_power(b, 2), 0.5)
        t = 1 / root
        # Ratios of the Bessel function `K`, in which the scaling of `kve` cancels.
        orders = _nm.arange(5.0).reshape((5,) + (1,) * p.ndim)
        k0, k1, k2, k3, k4 = _sc.kve(p + orders, root)
        r1, r2, r3, r4 = (k / k0 for k in (k1, k2, k3, k4))
        mean = b * t * r1
        var = t * r1 + b**2 * t**2 * (r2 - r1**2)
        third = b**3 * t**3 * (r3 - 3 * r2 * r1 + 2 * r1**3) + 3 * b * t**2 * (r2 - r1**2)
        fourth = (b**4 * t**4 * (r4 - 4 * r3 * r1 + 6 * r2 * r1**2 - 3 * r1**4)
                  + b**2 * t**3 * (6 * r3 - 12 * r2 * r1 + 6 * r1**3) + 3 * t**2 * r2)
        return mean, var, third * var ** (-1.5), fourth * var ** (-2) - 3


@from_core("p b", without="_stats _entropy")
class geninvgauss_gen(rv_continuous):
    """The generalized inverse Gaussian distribution."""

    def _argcheck(self, p, b):
        return ~_nm.isnan(p) & (b > 0)

    def _shape_info(self):
        return [_real("p"), _positive("b")]

    def _logquasipdf(self, x, p, b):
        x = _nm.asarray(x, dtype=_nm.float64)
        with _nm.errstate(divide="ignore", invalid="ignore"):
            return _nm.where(x > 0, (p - 1) * _nm.log(x) - b * (x + 1 / x) / 2, -_nm.inf)

    def _rvs(self, p, b, size=None, random_state=None):
        return _vectorize_rvs_over_shapes(self._rvs_one)(p, b, size=size, random_state=random_state)

    def _mode(self, p, b):
        if p < 1:
            return b / (_nm.sqrt((p - 1) ** 2 + b**2) + 1 - p)
        return (_nm.sqrt((1 - p) ** 2 + b**2) - (1 - p)) / b

    def _rvs_one(self, p, b, size, random_state):
        # The rejection methods of Hörmann and Leydold, "Generating generalized inverse Gaussian random variates".
        p, b = float(_nm.asarray(p)), float(_nm.asarray(b))
        invert = p < 0
        p = abs(p)
        mode = self._mode(p, b)
        total = int(_nm.prod(size))
        x = _nm.zeros(total)
        done = 0

        def accepted(drawn, i):
            nonlocal done
            x[done:done + len(drawn)] = drawn
            done += len(drawn)
            if done == 0 and i * total >= 50000:
                raise RuntimeError(f"Not a single random variate could be generated in {i * total} attempts. Sampling "
                                   "does not appear to work for the provided parameters.")

        i = 1
        if p >= 1 or b > 1 or b >= min(0.5, 2 * _nm.sqrt(1 - p) / 3):
            # Ratio of uniforms, shifted to the mode where the density is concentrated away from 0.
            if p >= 1 or b > 1:
                a2 = -2 * (p + 1) / b - mode
                a1 = 2 * mode * (p - 1) / b - 1
                p1 = a1 - a2**2 / 3
                q1 = 2 * a2**3 / 27 - a2 * a1 / 3 + mode
                phi = _nm.arccos(-q1 * _nm.sqrt(-27 / p1**3) / 2)
                s1 = -_nm.sqrt(-4 * p1 / 3)
                first = s1 * _nm.cos(phi / 3 + _nm.pi / 3) - a2 / 3
                second = -s1 * _nm.cos(phi / 3) - a2 / 3
                shift = self._logquasipdf(mode, p, b)
                low = (first - mode) * _nm.exp(0.5 * (self._logquasipdf(first, p, b) - shift))
                high = (second - mode) * _nm.exp(0.5 * (self._logquasipdf(second, p, b) - shift))
                top, centre = 1.0, mode
            else:
                top = _nm.exp(0.5 * self._logquasipdf(mode, p, b))
                right = (1 + p + _nm.sqrt((1 + p) ** 2 + b**2)) / b
                shift, centre, low = 0.0, 0.0, 0.0
                high = right * _nm.exp(0.5 * self._logquasipdf(right, p, b))
            if low >= high:
                raise ValueError("vmin must be smaller than vmax.")
            if top <= 0:
                raise ValueError("umax must be positive.")
            while done < total:
                k = total - done
                u = top * random_state.uniform(size=k)
                drawn = (low + (high - low) * random_state.uniform(size=k)) / u + centre
                accepted(drawn[2 * _nm.log(u) <= self._logquasipdf(drawn, p, b) - shift], i)
                i += 1
        else:
            # Three pieces that lie above the density: flat, a power and an exponential.
            x0 = b / (1 - p)
            xs = max(x0, 2 / b)
            k1 = _nm.exp(self._logquasipdf(mode, p, b))
            a1 = k1 * x0
            k2, a2 = 0.0, 0.0
            if x0 < 2 / b:
                k2 = _nm.exp(-b)
                a2 = k2 * ((2 / b) ** p - x0**p) / p if p > 0 else k2 * _nm.log(2 / b**2)
            k3 = xs ** (p - 1)
            a3 = 2 * k3 * _nm.exp(-xs * b / 2) / b
            area = a1 + a2 + a3
            while done < total:
                k = total - done
                u = random_state.uniform(size=k)
                v = area * random_state.uniform(size=k)
                first = v <= a1
                second = ~first & (v <= a1 + a2)
                third = ~(first | second)
                drawn, height = _nm.zeros(k), _nm.zeros(k)
                drawn[first] = x0 * v[first] / a1
                height[first] = k1
                if second.any():
                    drawn[second] = ((x0**p + (v[second] - a1) * p / k2) ** (1 / p) if p > 0
                                     else b * _nm.exp((v[second] - a1) * _nm.exp(b)))
                    height[second] = k2 * drawn[second] ** (p - 1)
                z = _nm.exp(-xs * b / 2) - b * (v[third] - a1 - a2) / (2 * k3)
                drawn[third] = -2 / b * _nm.log(z)
                height[third] = k3 * _nm.exp(-drawn[third] * b / 2)
                accepted(drawn[_nm.log(u * height) <= self._logquasipdf(drawn, p, b)], i)
                i += 1
        if invert:
            x = 1 / x
        return x.reshape(size)

    def _munp(self, n, p, b):
        with _nm.errstate(all="ignore"):
            return _sc.kve(p + n, b) / _sc.kve(p, b)


@from_core("n", without="_entropy")
class irwinhall_gen(rv_continuous):
    """The Irwin-Hall (uniform sum) distribution."""

    def _argcheck(self, n):
        return (n > 0) & (_nm.floor(n) == n)

    def _get_support(self, n):
        return 0, n

    def _shape_info(self):
        return [_count("n")]

    def _munp(self, order, n):
        # The moments from the cumulants, which are those of one uniform variable `n` times.
        order = int(order)
        n = _nm.asarray(n, dtype=_nm.float64)
        bernoulli = _sc.bernoulli(max(order, 1)).tolist()
        cumulants = [0.0, 0.5] + [bernoulli[r] / r for r in range(2, order + 1)]
        moments = [_nm.ones_like(n)]
        for k in range(1, order + 1):
            moments.append(sum(_sc.comb(k - 1, j - 1) * cumulants[j] * n * moments[k - j] for j in range(1, k + 1)))
        return moments[order]

    def _rvs(self, n, size=None, random_state=None):
        @_vectorize_rvs_over_shapes
        def one(n, size, random_state):
            n = int(_nm.floor(n))
            return random_state.uniform(size=(n, *size)).sum(axis=0)

        return one(n, size=size, random_state=random_state)

    def fit(self, data, *args, **kwds):
        raise NotImplementedError("The generic `fit` implementation is unreliable for this distribution, and no custom "
                                  "implementation is available. Consider using `scipy.stats.fit`.")


@from_core("a b", without="_stats _entropy")
class jf_skew_t_gen(rv_continuous):
    """The skew t distribution of Jones and Faddy."""

    def _shape_info(self):
        return [_positive("a"), _positive("b")]

    def _rvs(self, a, b, size=None, random_state=None):
        drawn = random_state.beta(a, b, size)
        return (2 * drawn - 1) * _nm.sqrt(a + b) / (2 * _nm.sqrt(drawn * (1 - drawn)))

    def _munp(self, n, a, b):
        n = int(n)
        a, b = _nm.broadcast_arrays(_nm.asarray(a, dtype=_nm.float64), _nm.asarray(b, dtype=_nm.float64))
        indices = _nm.arange(n + 1.0).reshape((-1,) + (1,) * a.ndim)
        with _nm.errstate(all="ignore"):
            terms = _sc.comb(n, indices) * (-1.0) ** indices * _sc.beta(a + 0.5 * n - indices, b - 0.5 * n + indices)
            moment = (a + b) ** (0.5 * n) / (2.0**n * _sc.beta(a, b)) * _nm.sum(terms, axis=0)
            return _nm.where((a > 0.5 * n) & (b > 0.5 * n), moment, _nm.nan)


class _Smirnov(rv_continuous):
    def _argcheck(self, n):
        return (n >= 1) & (n == _nm.round(n))

    def _shape_info(self):
        return [_count("n")]


@from_core("n", without="_stats _entropy")
class ksone_gen(_Smirnov):
    """The one-sided Kolmogorov-Smirnov statistic of ``n`` points."""


@from_core("n", without="_stats _entropy")
class kstwo_gen(_Smirnov):
    """The two-sided Kolmogorov-Smirnov statistic of ``n`` points."""

    def _get_support(self, n):
        return 0.5 / _nm.asarray(n, dtype=_nm.float64)[()], 1.0


@from_core(without="_stats _entropy")
class kstwobign_gen(_NoShapes):
    """The limit of the two-sided Kolmogorov-Smirnov statistic, scaled."""


@from_core()
class landau_gen(_NoShapes):
    """The Landau distribution."""

    def _munp(self, n):
        return _nm.nan if n > 0 else 1

    def _fitstart(self, data, args=None):
        p25, p50, p75 = _nm.percentile(data, [25, 50, 75])
        return p50, (p75 - p25) / 2

    def _rvs(self, size=None, random_state=None):
        # The method of Chambers, Mallows and Stuck for stable variables of index 1.
        half = _nm.pi / 2
        angle = random_state.uniform(-half, half, size=size)
        weight = random_state.standard_exponential(size=size)
        return 2 / _nm.pi * ((half + angle) * _nm.tan(angle)
                             - _nm.log(half * weight * _nm.cos(angle) / (half + angle)))


@from_core("dfn dfd nc", without="_entropy")
class ncf_gen(rv_continuous):
    """The noncentral F distribution."""

    def _argcheck(self, dfn, dfd, nc):
        return (dfn > 0) & (dfd > 0) & (nc >= 0)

    def _shape_info(self):
        return [_positive("dfn"), _positive("dfd"), _from_zero("nc")]

    def _rvs(self, dfn, dfd, nc, size=None, random_state=None):
        return random_state.noncentral_f(dfn, dfd, nc, size)


@from_core("df nc", without="_entropy")
class nct_gen(rv_continuous):
    """The noncentral Student's t distribution."""

    def _argcheck(self, df, nc):
        return (df > 0) & ~_nm.isnan(nc)

    def _shape_info(self):
        return [_positive("df"), _real("nc")]

    def _rvs(self, df, nc, size=None, random_state=None):
        normal = norm.rvs(loc=nc, size=size, random_state=random_state)
        square = chi2.rvs(df, size=size, random_state=random_state)
        return normal * _nm.sqrt(df) / _nm.sqrt(square)


@from_core("df nc", without="_entropy")
class ncx2_gen(rv_continuous):
    """The noncentral chi-square distribution."""

    def _argcheck(self, df, nc):
        return (df > 0) & _nm.isfinite(df) & (nc >= 0)

    def _shape_info(self):
        return [_positive("df"), _from_zero("nc")]

    def _rvs(self, df, nc, size=None, random_state=None):
        return random_state.noncentral_chisquare(df, nc, size)


@from_core("a b", without="_entropy")
class norminvgauss_gen(rv_continuous):
    """The normal inverse Gaussian distribution."""

    _support_mask = rv_continuous._open_support_mask

    def _argcheck(self, a, b):
        return (a > 0) & (_nm.abs(b) < a)

    def _shape_info(self):
        return [_positive("a"), _real("b")]

    def _fitstart(self, data):
        return super()._fitstart(data, args=(1, 0.5))

    def _rvs(self, a, b, size=None, random_state=None):
        root = _nm.sqrt((a + b) * (a - b))
        mixing = invgauss.rvs(mu=1 / root, size=size, random_state=random_state)
        return b * mixing + _nm.sqrt(mixing) * norm.rvs(size=size, random_state=random_state)


@from_core("skew", without="_entropy")
class pearson3_gen(rv_continuous):
    """Pearson's distribution of type III."""

    def _argcheck(self, skew):
        return _nm.isfinite(skew)

    def _shape_info(self):
        return [_real("skew")]

    def _rvs(self, skew, size=None, random_state=None):
        skew = _nm.broadcast_to(skew, size or (1,))
        normal = _nm.abs(skew) < 1.6e-5
        out = _nm.empty(skew.shape)
        count = int(normal.sum())
        out[normal] = random_state.standard_normal(count)
        slope = 2.0 / skew[~normal]
        out[~normal] = random_state.standard_gamma(slope**2, skew.size - count) / slope - slope
        return out[0] if size == () else out

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        if kwds.get("method", None) == "MM":
            raise NotImplementedError("Fit `method='MM'` is not available for the Pearson3 distribution. Please try "
                                      "the default `method='MLE'`.")
        return super().fit(data, *args, **kwds)


@from_core("rho", without="_stats _entropy")
class rel_breitwigner_gen(_OneShape):
    """The relativistic Breit-Wigner distribution."""

    _shape = "rho"

    def _munp(self, n, rho):
        if n == 0:
            return 1.0
        rho = _nm.asarray(rho, dtype=_nm.float64)
        ratio = 1 + 1 / rho**2
        if n == 1:
            factor = _nm.sqrt(2 * ratio / (1 + _nm.sqrt(ratio))) / _nm.pi * rho
            return factor * (_nm.pi / 2 + _nm.arctan(rho))
        if n == 2:
            factor = _nm.sqrt(ratio / (2 * (1 + _nm.sqrt(ratio)))) * rho
            return 2 * factor * _nm.real((1 - rho * 1j) / _nm.sqrt(-1 - 1j / rho))
        return _nm.inf

    def _stats(self, rho):
        return None, None, _nm.nan, _nm.nan

    def fit(self, data, *args, **kwds):
        data, _, floc, fscale = _check_fit_input_parameters(self, data, args, kwds)
        censored = hasattr(data, "num_censored")
        if censored and data.num_censored() == 0:
            data, censored = data._uncensored, False
        if floc is None or censored:
            return super().fit(data, *args, **kwds)
        # With a known location the quartiles give a place to start.
        if fscale is None:
            p25, p50, p75 = _nm.quantile(data - floc, [0.25, 0.5, 0.75])
            args = args or [p50 / (p75 - p25)]
            kwds.setdefault("scale", p75 - p25)
        else:
            args = args or [_nm.median(data - floc) / fscale]
        return super().fit(data, *args, **kwds)


@from_core("b", without="_stats _entropy")
class rice_gen(rv_continuous):
    """The Rice distribution."""

    def _argcheck(self, b):
        return b >= 0

    def _shape_info(self):
        return [_from_zero("b")]

    def _rvs(self, b, size=None, random_state=None):
        point = b / _nm.sqrt(2) + random_state.standard_normal(size=(2,) + size)
        return _nm.sqrt((point * point).sum(axis=0))

    def _munp(self, n, b):
        half = n / 2.0
        square = b * b / 2.0
        return 2.0**half * _nm.exp(-square) * _sc.gamma(1 + half) * _sc.hyp1f1(1 + half, 1, square)


# The polynomials in the square of `delta` that the odd moments of the skew-normal distribution are made of.
_ODD_MOMENTS = {
    1: [1], 3: [3, -1], 5: [15, -10, 3], 7: [105, -105, 63, -15], 9: [945, -1260, 1134, -540, 105],
    11: [10395, -17325, 20790, -14850, 5775, -945],
    13: [135135, -270270, 405405, -386100, 225225, -73710, 10395],
    15: [2027025, -4729725, 8513505, -10135125, 7882875, -3869775, 1091475, -135135],
    17: [34459425, -91891800, 192972780, -275675400, 268017750, -175429800, 74220300, -18378360, 2027025],
    19: [654729075, -1964187225, 4714049340, -7856748900, 9166207050, -7499623950, 4230557100, -1571349780,
         346621275, -34459425],
}


@from_core("a", without="_entropy")
class skewnorm_gen(rv_continuous):
    """The skew-normal distribution."""

    def _argcheck(self, a):
        return _nm.isfinite(a)

    def _shape_info(self):
        return [_real("a")]

    def _rvs(self, a, size=None, random_state=None):
        u0 = random_state.normal(size=size)
        v = random_state.normal(size=size)
        d = a / _nm.sqrt(1 + a**2)
        u1 = d * u0 + v * _nm.sqrt(1 - d**2)
        return _nm.where(u0 >= 0, u1, -u1)

    def _munp(self, order, a):
        order = int(order)
        if order % 2 == 0:
            return _sc.gamma((order + 1) / 2) * 2 ** (order / 2) / _SQRT_PI
        if order > 19:
            raise NotImplementedError("skewnorm noncentral moments not implemented for odd orders greater than 19.")
        delta = a / _nm.sqrt(1 + _nm.asarray(a, dtype=_nm.float64) ** 2)
        square, total = delta**2, 0.0
        for coefficient in reversed(_ODD_MOMENTS[order]):
            total = total * square + coefficient
        return delta * total * _nm.sqrt(2 / _nm.pi)

    def fit(self, data, *args, **kwds):
        if kwds.pop("superfit", False):
            return super().fit(data, *args, **kwds)
        if hasattr(data, "num_censored"):
            if data.num_censored() != 0:
                return super().fit(data, *args, **kwds)
            data = data._uncensored
        data, fa, floc, fscale = _check_fit_input_parameters(self, data, args, kwds)
        method = kwds.get("method", "mle").lower()

        def skew_of(d):
            return (4 - _nm.pi) / 2 * ((d * _nm.sqrt(2 / _nm.pi)) ** 3 / (1 - 2 * d**2 / _nm.pi) ** 1.5)

        a = loc = scale = None
        if method != "mm":
            a = args[0] if len(args) else None
            loc, scale = kwds.pop("loc", None), kwds.pop("scale", None)
        # The start: the shape from the skewness of the data, then the scale from their variance.
        if fa is None and a is None:
            s = _skew(data)
            highest = 0.99 if method == "mle" else skew_of(1)
            s = _nm.clip(s, -highest, highest)
            power = _nm.abs(s) ** (2 / 3)
            d = _nm.sign(s) * _nm.sqrt(_nm.pi / 2 * power / (power + ((4 - _nm.pi) / 2) ** (2 / 3)))
            with _nm.errstate(divide="ignore"):
                a = _nm.sqrt(_nm.divide(d**2, 1 - d**2)) * _nm.sign(s)
        else:
            a = fa if fa is not None else a
            d = a / _nm.sqrt(1 + a**2)
        if fscale is not None:
            scale = fscale
        elif scale is None:
            scale = _nm.sqrt(_nm.var(data) / (1 - 2 * d**2 / _nm.pi))
        if floc is not None:
            loc = floc
        elif loc is None:
            loc = _nm.mean(data) - scale * d * _nm.sqrt(2 / _nm.pi)
        if method == "mm":
            return a, loc, scale
        return super().fit(data, a, loc=loc, scale=scale, **kwds)


@from_core("kappa", without="_stats")
class vonmises_gen(rv_continuous):
    """The von Mises distribution of angles."""

    def _shape_info(self):
        return [_from_zero("kappa")]

    def _argcheck(self, kappa):
        return kappa >= 0

    def _rvs(self, kappa, size=None, random_state=None):
        # The sampler of ``RandomState`` does not end where the square of ``kappa`` overflows. That far out the
        # distribution is normal, of variance ``1 / kappa``, so the draws of a smaller ``kappa`` are scaled.
        capped = _nm.minimum(kappa, 1e15)
        with _nm.errstate(divide="ignore"):
            narrower = _nm.where(kappa > 1e15, _nm.sqrt(1e15 / _nm.asarray(kappa)), 1.0)
        return random_state.vonmises(0.0, capped, size=size) * narrower

    def rvs(self, *args, **kwds):
        return _nm.mod(super().rvs(*args, **kwds) + _nm.pi, 2 * _nm.pi) - _nm.pi

    def expect(self, func=None, args=(), loc=0, scale=1, lb=None, ub=None, conditional=False, **kwds):
        """The expectation, by default over the turn of the circle centred at ``loc``."""
        lb = loc - _nm.pi if lb is None else lb
        ub = loc + _nm.pi if ub is None else ub
        return super().expect(func, args, loc, scale, lb, ub, conditional, **kwds)

    @_call_super_mom
    def fit(self, data, *args, **kwds):
        if kwds.pop("superfit", False):
            return super().fit(data, *args, **kwds)
        data, fshape, floc, _ = _check_fit_input_parameters(self, data, args, kwds)
        # On a line the angles are not wrapped, and the generic fit applies.
        if self.a == -_nm.pi:
            return super().fit(data, *args, **kwds)
        data = _nm.mod(data, 2 * _nm.pi)
        loc = floc
        if loc is None:
            loc = _nm.mod(_nm.arctan2(_nm.sum(_nm.sin(data)), _nm.sum(_nm.cos(data))), 2 * _nm.pi)
        kappa = fshape
        if kappa is None:
            r = _nm.sum(_nm.cos(loc - data)) / len(data)
            if r == 1:
                kappa = 1e16
            elif r > 0:
                def excess(kappa):
                    return _sc.i1e(kappa) / _sc.i0e(kappa) - r

                low = r / (1 - r) / (1 + r)
                high = 2 * low
                if excess(low) >= 0:
                    kappa = low
                elif excess(high) <= 0:
                    kappa = high
                else:
                    kappa = _optimize.root_scalar(excess, method="brentq", bracket=(low, high)).root
            else:
                kappa = _nm.finfo(_nm.float64).tiny
        return kappa, _nm.mod(loc + _nm.pi, 2 * _nm.pi) - _nm.pi, 1


argus = argus_gen(name="argus", a=0.0, b=1.0)
crystalball = crystalball_gen(name="crystalball", longname="A Crystalball Function")
gausshyper = gausshyper_gen(a=0.0, b=1.0, name="gausshyper")
genhyperbolic = genhyperbolic_gen(name="genhyperbolic")
geninvgauss = geninvgauss_gen(a=0.0, name="geninvgauss")
irwinhall = irwinhall_gen(name="irwinhall")
jf_skew_t = jf_skew_t_gen(name="jf_skew_t")
ksone = ksone_gen(a=0.0, b=1.0, name="ksone")
kstwo = kstwo_gen(momtype=0, a=0.0, b=1.0, name="kstwo")
kstwobign = kstwobign_gen(a=0.0, name="kstwobign")
landau = landau_gen(name="landau")
ncf = ncf_gen(a=0.0, name="ncf")
nct = nct_gen(name="nct")
ncx2 = ncx2_gen(a=0.0, name="ncx2")
norminvgauss = norminvgauss_gen(name="norminvgauss")
pearson3 = pearson3_gen(name="pearson3")
rel_breitwigner = rel_breitwigner_gen(a=0.0, name="rel_breitwigner")
rice = rice_gen(a=0.0, name="rice")
skewnorm = skewnorm_gen(name="skewnorm")
vonmises = vonmises_gen(name="vonmises")
vonmises_line = vonmises_gen(a=-_nm.pi, b=_nm.pi, name="vonmises_line")
