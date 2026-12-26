"""Quasi-Monte Carlo engines and the discrepancy of samples."""

import copy
import functools
import math
import numbers
import os
import warnings
from abc import ABC, abstractmethod

import numers as _nm

from ... import special
from ..._rng import default_rng, is_numpy_generator
from ..._sciers import _hull
from ..._sciers import _stats_statistics as _rs
from ...sparse import csgraph
from ...spatial import distance
from ...spatial._qhull import _call

__all__ = [
    "Halton", "LatinHypercube", "MultinomialQMC", "MultivariateNormalQMC", "PoissonDisk", "QMCEngine", "Sobol",
    "discrepancy", "geometric_discrepancy", "scale", "update_discrepancy",
]

_UNSET = object()


def check_random_state(seed=None):
    """A generator: ``seed`` itself if it is one, else a new ``Generator`` from it."""
    if seed is None or isinstance(seed, (numbers.Integral, _nm.integer)) or is_numpy_generator(seed):
        return default_rng(seed)
    if isinstance(seed, (_nm.random.RandomState, _nm.random.Generator)):
        return seed
    raise ValueError(f"{seed!r} cannot be used to seed a numpy.random.Generator instance")


def _given(rng, seed):
    """The generator of the arguments ``rng`` and, its old name, ``seed``."""
    if seed is _UNSET:
        return default_rng(None if rng is _UNSET else rng)
    if rng is not _UNSET:
        raise TypeError("got multiple values for argument now known as `rng`. Specify one of `rng` or `seed`.")
    return seed


def _integers(rng, low, high=None, size=None, dtype=_nm.int64, endpoint=False):
    if isinstance(rng, _nm.random.Generator):
        return rng.integers(low, high=high, size=size, dtype=dtype, endpoint=endpoint)
    if high is None:
        low, high = 0, low
    return rng.randint(low, high=high + 1 if endpoint else high, size=size, dtype=dtype)


def _validate_workers(workers):
    workers = int(workers)
    if workers == -1:
        workers = os.cpu_count()
        if workers is None:
            raise NotImplementedError("Cannot determine the number of cpus using os.cpu_count(), cannot use -1 for "
                                      "the number of workers")
        return workers
    if workers <= 0:
        raise ValueError(f"Invalid number of workers: {workers}, must be -1 or > 0")
    return workers


def _validate_bounds(l_bounds, u_bounds, d):
    try:
        lower, upper = _nm.broadcast_to(l_bounds, d), _nm.broadcast_to(u_bounds, d)
    except ValueError as e:
        raise ValueError("'l_bounds' and 'u_bounds' must be broadcastable and respect the sample dimension") from e
    if not _nm.all(lower < upper):
        raise ValueError("Bounds are not consistent 'l_bounds' < 'u_bounds'")
    return lower, upper


def scale(sample, l_bounds, u_bounds, *, reverse=False):
    """A sample of the unit cube in the box from ``l_bounds`` to ``u_bounds``, or the other way with ``reverse``."""
    sample = _nm.asarray(sample)
    if sample.ndim != 2:
        raise ValueError("Sample is not a 2D array")
    lower, upper = _validate_bounds(l_bounds, u_bounds, sample.shape[1])
    if not reverse:
        if sample.max() > 1.0 or sample.min() < 0.0:
            raise ValueError("Sample is not in unit hypercube")
        return sample * (upper - lower) + lower
    if not (_nm.all(sample >= lower) and _nm.all(sample <= upper)):
        raise ValueError("Sample is out of bounds")
    return (sample - lower) / (upper - lower)


def _in_cube(sample):
    sample = _nm.asarray(sample, dtype=_nm.float64)
    if sample.ndim != 2:
        raise ValueError("Sample is not a 2D array")
    if sample.max() > 1.0 or sample.min() < 0.0:
        raise ValueError("Sample is not in unit hypercube")
    return sample


def discrepancy(sample, *, iterative=False, method="CD", workers=1):
    """How far the points of ``sample`` in the unit cube are from uniform: the lower, the more uniform.

    ``method`` is ``"CD"`` (centered), ``"WD"`` (wrap around), ``"MD"`` (mixture) or ``"L2-star"``. With
    ``iterative``, one point more is counted, for :func:`update_discrepancy`.
    """
    sample = _in_cube(sample)
    _validate_workers(workers)
    value = _rs.discrepancy(sample, sample.shape[1], str(method), bool(iterative))
    if value is None:
        raise ValueError(f"{method!r} is not a valid method. It must be one of {{'CD', 'WD', 'MD', 'L2-star'}}")
    return value


def geometric_discrepancy(sample, method="mindist", metric="euclidean"):
    """The least distance between two points of ``sample``, or the mean edge of their minimum spanning tree."""
    sample = _in_cube(sample)
    if sample.shape[0] < 2:
        raise ValueError("Sample must contain at least two points")
    distances = distance.pdist(sample, metric=metric)
    if _nm.any(distances == 0.0):
        warnings.warn("Sample contains duplicate points.", stacklevel=2)
    if method == "mindist":
        return _nm.min(distances[distances != 0])
    if method == "mst":
        edges = csgraph.minimum_spanning_tree(distance.squareform(distances)).data
        return _nm.mean(edges[edges != 0])
    raise ValueError(f"{method!r} is not a valid method. It must be one of {{'mindist', 'mst'}}")


def update_discrepancy(x_new, sample, initial_disc):
    """The centered discrepancy of ``sample`` with the point ``x_new``, from that of ``sample`` with ``iterative``."""
    sample = _nm.asarray(sample, dtype=_nm.float64)
    x_new = _nm.asarray(x_new, dtype=_nm.float64)
    if sample.ndim != 2:
        raise ValueError("Sample is not a 2D array")
    if sample.max() > 1.0 or sample.min() < 0.0:
        raise ValueError("Sample is not in unit hypercube")
    if x_new.ndim != 1:
        raise ValueError("x_new is not a 1D array")
    if not (_nm.all(x_new >= 0) and _nm.all(x_new <= 1)):
        raise ValueError("x_new is not in unit hypercube")
    if x_new.shape[0] != sample.shape[1]:
        raise ValueError("x_new and sample must be broadcastable")
    return _rs.update_discrepancy(x_new, sample, float(initial_disc))


def primes_from_2_to(n):
    """The primes below ``n``, for ``n >= 6``."""
    sieve = _nm.ones(n // 3 + (n % 6 == 2), dtype=bool)
    for i in range(1, math.isqrt(n) // 3 + 1):
        k = 3 * i + 1 | 1
        sieve[k * k // 3::2 * k] = False
        sieve[k * (k - 2 * (i & 1) + 4) // 3::2 * k] = False
    return _nm.concatenate([_nm.asarray([2, 3]), (3 * _nm.nonzero(sieve)[0][1:] + 1) | 1])


def n_primes(n):
    """The first ``n`` primes, as a list."""
    n = int(n)
    limit = max(30, int(n * (math.log(n + 1) + math.log(math.log(n + 3)) + 1)))
    primes = primes_from_2_to(limit)
    while len(primes) < n:
        limit *= 2
        primes = primes_from_2_to(limit)
    return primes[:n].tolist()


def _digit_permutations(base, rng):
    """One random permutation of the digits of ``base`` for every place that a double holds."""
    rng = check_random_state(rng)
    count = math.ceil(54 / math.log2(base)) - 1
    permutations = _nm.repeat(_nm.arange(base)[None], count, axis=0)
    for row in permutations:
        rng.shuffle(row)
    return permutations


def van_der_corput(n, base=2, *, start_index=0, scramble=False, permutations=None, rng=None, workers=1):
    """The terms ``start_index`` to ``start_index + n`` of the van der Corput sequence of ``base``."""
    if base < 2:
        raise ValueError("'base' must be at least 2")
    if scramble:
        if permutations is None:
            permutations = _digit_permutations(base, rng)
        permutations = _nm.asarray(permutations).astype(_nm.uint64)
        if permutations.ndim != 2 or permutations.shape[1] != base or (permutations >= base).any():
            raise ValueError("`permutations` must hold a permutation of the digits of `base` in every row")
    else:
        permutations = None
    return _rs.van_der_corput(int(n), int(base), int(start_index), permutations)


class QMCEngine(ABC):
    """The base class of the quasi-Monte Carlo engines: subclass it and define ``_random``.

    ``optimization="random-cd"`` lowers the centered discrepancy of each sample by exchanging coordinates, and ``"lloyd"``
    spreads the points out by moving them to the middle of their Voronoi regions.
    """

    @abstractmethod
    def __init__(self, d, *, optimization=None, rng=_UNSET, seed=_UNSET):
        self._initialize(d, optimization=optimization, rng=_given(rng, seed))

    def _initialize(self, d, *, optimization=None, rng=None):
        if not isinstance(d, (int, _nm.integer)) or isinstance(d, bool) or d < 0:
            raise ValueError("d must be a non-negative integer value")
        self.d = d
        if isinstance(rng, _nm.random.Generator):
            self.rng = rng.spawn(1)[0]
        else:
            self.rng = check_random_state(rng)
        self.rng_seed = copy.deepcopy(self.rng)
        self.num_generated = 0
        self.optimization_method = None
        self._optimization = optimization  # SciPy's distributions make more engines like a given one
        if optimization is not None:
            name = optimization.lower()
            if name not in ("random-cd", "lloyd"):
                raise ValueError(f"{optimization!r} is not a valid optimization method. It must be one of "
                                 "{'random-cd', 'lloyd'}")
            # As in SciPy, the optimizer keeps this generator after `reset` too.
            self.optimization_method = (  # picklable, unlike a lambda
                _lloyd if name == "lloyd" else functools.partial(_random_cd, rng=self.rng))

    @abstractmethod
    def _random(self, n=1, *, workers=1):
        """The next ``n`` points."""

    def random(self, n=1, *, workers=1):
        """``n`` points of the unit cube, as rows."""
        sample = self._random(n, workers=workers)
        if self.optimization_method is not None:
            sample = self.optimization_method(sample)
        self.num_generated += n
        return sample

    def integers(self, l_bounds, *, u_bounds=None, n=1, endpoint=False, workers=1):
        """``n`` points of integers from ``l_bounds`` to below ``u_bounds``."""
        if u_bounds is None:
            l_bounds, u_bounds = 0, l_bounds
        u_bounds, l_bounds = _nm.atleast_1d(u_bounds), _nm.atleast_1d(l_bounds)
        if endpoint:
            u_bounds = u_bounds + 1
        if not (_nm.issubdtype(l_bounds.dtype, _nm.integer) and _nm.issubdtype(u_bounds.dtype, _nm.integer)):
            raise ValueError("'u_bounds' and 'l_bounds' must be integers or array-like of integers")
        sample = self.random(n=n, workers=workers) if isinstance(self, Halton) else self.random(n=n)
        sample = scale(sample, l_bounds=l_bounds, u_bounds=u_bounds)
        return _nm.floor(sample).astype(_nm.int64)

    def reset(self):
        """Starts the engine anew."""
        self.rng = check_random_state(copy.deepcopy(self.rng_seed))
        self.num_generated = 0
        return self

    def fast_forward(self, n):
        """Passes over ``n`` points."""
        self.random(n=n)
        return self


class Halton(QMCEngine):
    """The Halton sequence: a van der Corput sequence of another prime base in every dimension, scrambled by
    random permutations of the digits unless ``scramble`` is false.
    """

    def __init__(self, d, *, scramble=True, optimization=None, rng=_UNSET, seed=_UNSET):
        self._init_quad = {"d": d, "scramble": True, "optimization": optimization}
        self._initialize(d, optimization=optimization, rng=_given(rng, seed))
        self.base = n_primes(d) if d else []
        self.scramble = scramble
        self._permutations = [_digit_permutations(base, self.rng) if scramble else None for base in self.base]

    def _random(self, n=1, *, workers=1):
        workers = _validate_workers(workers)
        sample = _nm.empty((n, self.d))
        for i, (base, permutations) in enumerate(zip(self.base, self._permutations, strict=True)):
            sample[:, i] = van_der_corput(n, base, start_index=self.num_generated, scramble=self.scramble,
                                          permutations=permutations, workers=workers)
        return sample


class LatinHypercube(QMCEngine):
    """Latin hypercube sampling: every one of ``n`` strata of every dimension holds one point, or, with
    ``strength=2``, the points are stratified in every pair of dimensions, by an orthogonal array.
    """

    def __init__(self, d, *, scramble=True, strength=1, optimization=None, rng=_UNSET, seed=_UNSET):
        self._init_quad = {"d": d, "scramble": True, "strength": strength, "optimization": optimization}
        self._initialize(d, optimization=optimization, rng=_given(rng, seed))
        self.scramble = scramble
        if strength not in (1, 2):
            raise ValueError(f"{strength!r} is not a valid strength. It must be one of {{1, 2}}")
        self.lhs_method = self._random_lhs if strength == 1 else self._random_oa_lhs

    def _random(self, n=1, *, workers=1):
        return self.lhs_method(n)

    def _random_lhs(self, n=1):
        offsets = self.rng.uniform(size=(n, self.d)) if self.scramble else 0.5
        strata = _nm.tile(_nm.arange(1, n + 1), (int(self.d), 1))
        for i in range(self.d):
            self.rng.shuffle(strata[i, :])
        return (strata.T - offsets) / n

    def _random_oa_lhs(self, n=4):
        p = math.isqrt(n)
        primes = primes_from_2_to(p + 1).tolist()
        if p not in primes or n != p * p:
            raise ValueError("n is not the square of a prime number. Close values are "
                             f"{_nm.asarray(primes[-2:]) ** 2}")
        if self.d > p + 1:
            raise ValueError("n is too small for d. Must be n > (d-1)**2")
        array = _nm.zeros((n, p + 1), dtype=_nm.int64)
        array[:, 0] = _nm.tile(_nm.arange(p), p)
        array[:, 1] = _nm.repeat(_nm.arange(p), p)
        for q in range(1, p):
            array[:, 2 + q - 1] = (array[:, 0] + q * array[:, 1]) % p
        for j in range(p + 1):
            array[:, j] = self.rng.permutation(p)[array[:, j]]
        sample = _nm.zeros((n, p + 1))
        engine = LatinHypercube(d=1, scramble=self.scramble, strength=1, rng=self.rng)
        for j in range(p + 1):
            for k in range(p):
                chosen = array[:, j] == k
                sample[:, j][chosen] = engine.random(p).ravel() + array[:, j][chosen]
        sample /= p
        return sample[:, :self.d]


class Sobol(QMCEngine):
    """Sobol' sequences with Joe and Kuo's direction numbers, of at most 21201 dimensions.

    ``scramble`` applies a random left matrix scramble and digital shift. ``bits``, 30 if not given and at most 64,
    bounds the number of points by ``2**bits``.
    """

    MAXDIM = 21201

    def __init__(self, d, *, scramble=True, bits=None, rng=_UNSET, seed=_UNSET, optimization=None):
        self._init_quad = {"d": d, "scramble": True, "bits": bits, "optimization": optimization}
        self._initialize(d, optimization=optimization, rng=_given(rng, seed))
        if d > self.MAXDIM:
            raise ValueError(f"Maximum supported dimensionality is {self.MAXDIM}.")
        self.bits = 30 if bits is None else bits
        self.scramble = scramble
        if self.bits > 64:
            raise ValueError("Maximum supported 'bits' is 64")
        self.dtype_i = _nm.uint32 if self.bits <= 32 else _nm.uint64
        self.maxn = 2**self.bits
        self._engine = _rs.Sobol(int(d), self.bits)
        if scramble:
            shift = _integers(self.rng, 2, size=(d, self.bits), dtype=self.dtype_i)
            matrices = _integers(self.rng, 2, size=(d, self.bits, self.bits), dtype=self.dtype_i)
            self._engine.scramble(shift.astype(_nm.uint64), matrices.astype(_nm.uint64))

    def _random(self, n=1, *, workers=1):
        total = self.num_generated + n
        if total > self.maxn:
            hint = "Consider increasing `bits`." if self.bits != 64 else ""
            raise ValueError(f"At most 2**{self.bits}={self.maxn} distinct points can be generated. "
                             f"{self.num_generated} points have been previously generated, then: "
                             f"n={self.num_generated}+{n}={total}. {hint}")
        if n and self.num_generated == 0 and n & (n - 1):
            warnings.warn("The balance properties of Sobol' points require n to be a power of 2.", stacklevel=3)
        return self._engine.draw(int(n))

    def random_base2(self, m):
        """``2**m`` points, which keep the sequence balanced."""
        if m > self.bits:  # ``2**m`` itself could be too large to compute
            raise ValueError(f"At most 2**{self.bits}={2**self.bits} distinct points can be generated.")
        total = self.num_generated + 2**m
        if total & (total - 1):
            raise ValueError("The balance properties of Sobol' points require n to be a power of 2. "
                             f"{self.num_generated} points have been previously generated, then: "
                             f"n={self.num_generated}+2**{m}={total}. If you still want to do this, the function "
                             "'Sobol.random()' can be used.")
        return self.random(2**m)

    def reset(self):
        super().reset()
        self._engine.reset()
        return self

    def __getstate__(self):
        return {**self.__dict__, "_engine": self._engine.parts()}

    def __setstate__(self, state):
        engine = _rs.Sobol.restore(int(state["d"]), state["bits"], *state.pop("_engine"))
        self.__dict__.update(state, _engine=engine)

    def fast_forward(self, n):
        self._engine.skip(int(n))
        self.num_generated += n
        return self


class PoissonDisk(QMCEngine):
    """Poisson disk sampling by Bridson's algorithm: points of the box no two of which are within ``radius``.

    ``random`` may return fewer points than asked for, when no more fit.
    """

    def __init__(self, d, *, radius=0.05, hypersphere="volume", ncandidates=30, optimization=None, rng=_UNSET,
                 seed=_UNSET, l_bounds=None, u_bounds=None):
        self._init_quad = {"d": d, "radius": radius, "hypersphere": hypersphere, "ncandidates": ncandidates,
                           "optimization": optimization}
        self._initialize(d, optimization=optimization, rng=_given(rng, seed))
        methods = {"volume": self._hypersphere_volume_sample, "surface": self._hypersphere_surface_sample}
        if hypersphere not in methods:
            raise ValueError(f"{hypersphere!r} is not a valid hypersphere sampling method. It must be one of "
                             "{'volume', 'surface'}")
        self.hypersphere_method = methods[hypersphere]
        self.radius_factor = 2 if hypersphere == "volume" else 1.001
        self.radius = radius
        self.radius_squared = radius**2
        self.ncandidates = ncandidates
        u_bounds = _nm.ones(d) if u_bounds is None else u_bounds
        l_bounds = _nm.zeros(d) if l_bounds is None else l_bounds
        self.l_bounds, self.u_bounds = _validate_bounds(l_bounds, u_bounds, int(d))
        self.cell_size = radius / math.sqrt(d) if d else math.inf
        self.grid_size = _nm.ceil((self.u_bounds - self.l_bounds) / self.cell_size).astype(_nm.int64)
        self._initialize_grid_pool()

    def _initialize_grid_pool(self):
        self.sample_pool = []
        self.sample_grid = _nm.empty((*self.grid_size.tolist(), self.d), dtype=_nm.float32)
        self.sample_grid.fill(_nm.nan)

    def _random(self, n=1, *, workers=1):
        if n == 0 or self.d == 0:
            return _nm.empty((n, self.d))
        lower, upper = self.l_bounds.tolist(), self.u_bounds.tolist()
        sizes = self.grid_size.tolist()
        found = []

        def cell(point):
            return [int((x - lo) / self.cell_size) for x, lo in zip(point, lower, strict=True)]

        def crowded(candidate, point):
            indices = cell(point)
            if not math.isnan(self.sample_grid[(*indices, 0)]):
                return True
            near = tuple(slice(max(i - 2, 0), min(i + 3, size)) for i, size in zip(indices, sizes, strict=True))
            gaps = _nm.sum(_nm.square(candidate - self.sample_grid[near]), axis=self.d)
            return bool((gaps < self.radius_squared).any())

        def add(candidate, point):
            self.sample_pool.append(candidate)
            self.sample_grid[tuple(cell(point))] = candidate
            found.append(candidate)

        drawn = 0
        if not self.sample_pool:
            first = self.rng.uniform(self.l_bounds, self.u_bounds)
            add(first, first.tolist())
            drawn = 1
        while self.sample_pool and drawn < n:
            index = int(_integers(self.rng, len(self.sample_pool)))
            center = self.sample_pool.pop(index)
            candidates = self.hypersphere_method(center, self.radius * self.radius_factor, self.ncandidates)
            for candidate, point in zip(candidates, candidates.tolist(), strict=True):
                inside = all(lo <= x <= hi for x, lo, hi in zip(point, lower, upper, strict=True))
                if inside and not crowded(candidate, point):
                    add(candidate, point)
                    drawn += 1
                    if drawn >= n:
                        break
        self.num_generated += drawn
        return _nm.array(found)

    def fill_space(self):
        """Points until no more fit."""
        return self.random(math.inf)

    def reset(self):
        super().reset()
        self._initialize_grid_pool()
        return self

    def _hypersphere_volume_sample(self, center, radius, candidates=1):
        x = self.rng.standard_normal(size=(candidates, self.d))
        squares = _nm.sum(x**2, axis=1)
        length = radius * special.gammainc(self.d / 2, squares / 2) ** (1 / self.d) / _nm.sqrt(squares)
        return center + x * length[:, None]

    def _hypersphere_surface_sample(self, center, radius, candidates=1):
        x = self.rng.standard_normal(size=(candidates, self.d))
        x /= _nm.linalg.norm(x, axis=1)[:, None]
        return center + x * radius


class MultivariateNormalQMC:
    """Quasi-random points of a multivariate normal distribution, from a scrambled Sobol' sequence or ``engine``.

    The covariance is given by ``cov``, or by ``cov_root`` with ``cov = cov_root.T @ cov_root``.
    ``inv_transform`` takes the inverse of the normal distribution function, else the Box-Muller transform.
    """

    def __init__(self, mean, cov=None, *, cov_root=None, inv_transform=True, engine=None, rng=_UNSET, seed=_UNSET):
        rng = _given(rng, seed)
        mean = _nm.asarray(_nm.atleast_1d(mean))
        d = mean.shape[0]
        if cov is not None:
            cov = _nm.asarray(_nm.atleast_2d(cov))
            if d != cov.shape[0]:
                raise ValueError("Dimension mismatch between mean and covariance.")
            if not _nm.allclose(cov, cov.T):
                raise ValueError("Covariance matrix is not symmetric.")
            try:
                cov_root = _nm.linalg.cholesky(cov).T
            except _nm.linalg.LinAlgError:
                values, vectors = _nm.linalg.eigh(cov)
                if not _nm.all(values >= -1.0e-8):
                    raise ValueError("Covariance matrix not PSD.") from None
                cov_root = (vectors * _nm.sqrt(_nm.clip(values, 0.0, None))).T
        elif cov_root is not None:
            cov_root = _nm.atleast_2d(cov_root)
            if d != cov_root.shape[0]:
                raise ValueError("Dimension mismatch between mean and covariance.")
        self._inv_transform = inv_transform
        dimensions = d if inv_transform else 2 * math.ceil(d / 2)
        if engine is None:
            keyword = "seed" if isinstance(rng, _nm.random.RandomState) else "rng"
            engine = Sobol(d=dimensions, scramble=True, bits=30, **{keyword: rng})
        elif not isinstance(engine, QMCEngine):
            raise ValueError("`engine` must be an instance of `scipy.stats.qmc.QMCEngine` or `None`.")
        elif engine.d != dimensions:
            raise ValueError("Dimension of `engine` must be consistent with dimensions of mean and covariance. If "
                             "`inv_transform` is False, it must be an even number.")
        self.engine, self._mean, self._corr_matrix, self._d = engine, mean, cov_root, d

    def random(self, n=1):
        """``n`` points, as rows."""
        base = self._standard_normal_samples(n)
        if self._corr_matrix is not None:
            return base @ self._corr_matrix + self._mean
        return base + self._mean

    def _standard_normal_samples(self, n=1):
        samples = self.engine.random(n)
        if self._inv_transform:
            return special.ndtri(0.5 + (1 - 1e-10) * (samples - 0.5))
        even = _nm.arange(0, samples.shape[-1], 2)
        radii = _nm.sqrt(-2 * _nm.log(samples[:, even]))
        angles = 2 * math.pi * samples[:, 1 + even]
        both = _nm.stack([radii * _nm.cos(angles), radii * _nm.sin(angles)], -1).reshape(n, -1)
        return both[:, :self._d]


class MultinomialQMC:
    """Quasi-random counts of a multinomial distribution of ``n_trials`` trials, from a scrambled Sobol'
    sequence or ``engine``.
    """

    def __init__(self, pvals, n_trials, *, engine=None, rng=_UNSET, seed=_UNSET):
        rng = _given(rng, seed)
        self.pvals = _nm.atleast_1d(_nm.asarray(pvals))
        if _nm.min(pvals) < 0:
            raise ValueError("Elements of pvals must be non-negative.")
        if not _nm.isclose(_nm.sum(pvals), 1):
            raise ValueError("Elements of pvals must sum to 1.")
        self.n_trials = n_trials
        if engine is None:
            keyword = "seed" if isinstance(rng, _nm.random.RandomState) else "rng"
            engine = Sobol(d=1, scramble=True, bits=30, **{keyword: rng})
        elif not isinstance(engine, QMCEngine):
            raise ValueError("`engine` must be an instance of `scipy.stats.qmc.QMCEngine` or `None`.")
        elif engine.d != 1:
            raise ValueError("Dimension of `engine` must be 1.")
        self.engine = engine

    def random(self, n=1):
        """``n`` rows of counts."""
        sample = _nm.empty((n, len(self.pvals)))
        p = self.pvals.astype(_nm.float64).tolist()
        for i in range(n):
            draws = _nm.ascontiguousarray(self.engine.random(self.n_trials).ravel(), dtype=_nm.float64)
            sample[i] = _rs.categorize(draws, p)
        return sample


def _lloyd(sample, tol=1e-5, maxiter=10):
    """Moves the points of ``sample`` towards the means of the vertices of their Voronoi regions, first by twice the way
    and in the end by all of it, until the least distance changes by less than ``tol``. Steps out of the unit cube are not
    taken.
    """
    sample = _nm.array(sample, dtype=_nm.float64)
    if sample.ndim != 2:
        raise ValueError("`sample` is not a 2D array")
    if sample.shape[1] < 2:
        raise ValueError("`sample` dimension is not >= 2")
    if sample.max() > 1.0 or sample.min() < 0.0:
        raise ValueError("`sample` is not in unit hypercube")
    least = distance.pdist(sample, "cityblock").min()
    for i in range(maxiter):
        # Joggled, so that equal points come apart.
        means = _call(_hull.Delaunay, sample, False, 0.0).region_means()
        moved = sample + (means - sample) * (0.1 ** (i / maxiter) + 0.9)
        inside = ((moved >= 0) & (moved <= 1)).all(axis=1)
        sample[inside] = moved[inside]
        before, least = least, distance.pdist(sample, "cityblock").min()
        if abs(least - before) < tol:
            break
    return sample


def _random_cd(sample, rng, n_iters=10_000, n_nochange=100):
    """Exchanges coordinates of two points of ``sample`` for as long as that lowers the centered discrepancy."""
    n, d = sample.shape
    if d == 0 or n == 0:
        return _nm.empty((n, d))
    if d == 1 or n == 1:
        return sample
    sample = _nm.ascontiguousarray(sample, dtype=_nm.float64)
    best = discrepancy(sample)
    unchanged = 0
    for _ in range(n_iters):
        column = int(_integers(rng, 0, d - 1, endpoint=True))
        first = int(_integers(rng, 0, n - 1, endpoint=True))
        second = int(_integers(rng, 0, n - 1, endpoint=True))
        value = _rs.swapped_discrepancy(sample, d, [first, second, column], best)
        if value < best:
            sample[first, column], sample[second, column] = float(sample[second, column]), float(sample[first, column])
            best, unchanged = value, 0
        else:
            unchanged += 1
            if unchanged >= n_nochange:
                break
    return sample
