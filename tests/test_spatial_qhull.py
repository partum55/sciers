"""The hulls, triangulations and diagrams of ``sciers.spatial`` against ``scipy.spatial`` and their definitions."""

import itertools
import math
import multiprocessing
import pickle
import sys
import types
from fractions import Fraction

import numers as nm
import numpy as np
import pytest
import sciers.spatial as ss
import scipy.spatial as sp

SIZES = {2: 400, 3: 200, 4: 80, 5: 40, 6: 20}


def points(d, n=None, seed=0):
    return np.random.default_rng([seed, d]).random((n or SIZES[d], d))


def grid(d, m):
    return np.stack(np.meshgrid(*[np.arange(m) / (m - 1)] * d), -1).reshape(-1, d)


def sets(rows):
    return set(map(tuple, np.sort(np.asarray(rows), axis=1).tolist()))


def volumes(x, simplices):
    return np.linalg.det(x[simplices[:, :-1]] - x[simplices[:, -1:]]) / math.factorial(x.shape[1])


def check_neighbors(s, near):
    """Each simplex shares all vertices but the opposite one with its neighbour."""
    for i, k in itertools.product(range(len(s)), range(s.shape[1])):
        if near[i, k] >= 0:
            assert i in near[near[i, k]]
            assert set(s[i]) & set(s[near[i, k]]) == set(s[i]) - {s[i, k]}


def check_delaunay(tri, x, volume, tol=1e-9):
    """The simplices fill the hull, and no point is inside of one's sphere."""
    s, near = np.asarray(tri.simplices), np.asarray(tri.neighbors)
    v = volumes(x, s)
    np.testing.assert_allclose(abs(v).sum(), volume, rtol=1e-9)
    if x.shape[1] == 2:
        assert (v >= 0).all()
    check_neighbors(s, near)
    size = np.ptp(x)
    thick = abs(v) > 1e-9 * size ** x.shape[1]
    corner = x[s[thick, 0]]
    sides = x[s[thick, 1:]] - corner[:, None]
    center = np.linalg.solve(2 * sides, (sides**2).sum(-1)[..., None])[..., 0]
    radius = (center**2).sum(-1)
    depth = radius[:, None] - ((x[None] - (corner + center)[:, None])**2).sum(-1)
    assert (depth <= tol * np.maximum(radius, size**2)[:, None]).all()


@pytest.mark.parametrize("d", SIZES)
@pytest.mark.parametrize("furthest", [False, True])
def test_delaunay_general_position(d, furthest):
    x = points(d)
    ours, theirs = ss.Delaunay(x, furthest_site=furthest), sp.Delaunay(x, furthest_site=furthest)
    assert sets(ours.simplices) == sets(theirs.simplices)
    assert sets(ours.convex_hull) == sets(theirs.convex_hull)
    check_neighbors(np.asarray(ours.simplices), np.asarray(ours.neighbors))
    np.testing.assert_allclose(ours.paraboloid_scale, theirs.paraboloid_scale, rtol=1e-12)
    np.testing.assert_allclose(ours.paraboloid_shift, theirs.paraboloid_shift, rtol=1e-12, atol=1e-14)
    order = [np.lexsort(np.sort(np.asarray(t.simplices), axis=1).T) for t in (ours, theirs)]
    np.testing.assert_allclose(np.asarray(ours.equations)[order[0]], theirs.equations[order[1]], atol=1e-9)
    np.testing.assert_array_equal(ours.min_bound, theirs.min_bound)
    np.testing.assert_array_equal(ours.max_bound, theirs.max_bound)
    assert (ours.npoints, ours.ndim, ours.nsimplex) == (theirs.npoints, theirs.ndim, theirs.nsimplex)


@pytest.mark.parametrize("d", SIZES)
def test_hull_general_position(d):
    x = np.random.default_rng(d).normal(size=(SIZES[d] * 3, d))
    ours, theirs = ss.ConvexHull(x), sp.ConvexHull(x)
    assert sets(ours.simplices) == sets(theirs.simplices)
    np.testing.assert_allclose([ours.volume, ours.area], [theirs.volume, theirs.area], rtol=1e-11)
    if d == 2:
        k = list(np.asarray(ours.vertices)).index(theirs.vertices[0])
        np.testing.assert_array_equal(np.roll(ours.vertices, -k), theirs.vertices)
    else:
        np.testing.assert_array_equal(ours.vertices, theirs.vertices)
    s, equations = np.asarray(ours.simplices), np.asarray(ours.equations)
    check_neighbors(s, np.asarray(ours.neighbors))
    assert (x @ equations[:, :-1].T + equations[:, -1]).max() < 1e-13
    np.testing.assert_allclose((x[s] * equations[:, None, :-1]).sum(-1), -np.repeat(equations[:, -1:], d, 1), atol=1e-13)
    np.testing.assert_allclose((equations[:, :-1]**2).sum(1), 1, rtol=1e-14)


@pytest.mark.parametrize(("d", "m"), [(2, 9), (3, 5), (4, 4), (5, 3), (6, 2)])
@pytest.mark.parametrize("copies", [1, 2])
def test_grids(d, m, copies):
    x = np.concatenate([grid(d, m)] * copies)
    tri = ss.Delaunay(x)
    check_delaunay(tri, x, 1.0)
    assert len(np.unique(tri.simplices)) == m**d
    assert np.isfinite(np.asarray(tri.transform)).all()
    coplanar = np.asarray(tri.coplanar)
    assert len(coplanar) == (copies - 1) * m**d
    for p, simplex, vertex in coplanar:
        assert (x[p] == x[vertex]).all() and vertex in np.asarray(tri.simplices)[simplex]
    hull = ss.ConvexHull(x)
    assert len(hull.vertices) == 2**d
    np.testing.assert_allclose([hull.volume, hull.area], [1, 2 * d], rtol=1e-13)


@pytest.mark.parametrize("n", [5, 8, 30])
def test_cocircular(n):
    t = 2 * np.pi * np.arange(n) / n
    x = np.c_[np.cos(t), np.sin(t)]
    area = n / 2 * np.sin(2 * np.pi / n)
    check_delaunay(ss.Delaunay(x), x, area)
    hull = ss.ConvexHull(x)
    assert sorted(np.asarray(hull.vertices)) == list(range(n))
    np.testing.assert_allclose([hull.volume, hull.area], [area, 2 * n * np.sin(np.pi / n)])
    vor = ss.Voronoi(x)
    np.testing.assert_allclose(vor.vertices, [[0, 0]], atol=1e-14)
    assert len(vor.ridge_points) == n


def det(m):
    """The determinant of a matrix of fractions."""
    if not m:
        return 1
    pivot = next((i for i, row in enumerate(m) if row[0]), None)
    if pivot is None:
        return 0
    top, rest = m[pivot], m[:pivot] + m[pivot + 1:]
    return (-1)**pivot * top[0] * det([[a - row[0] / top[0] * b for a, b in zip(row[1:], top[1:])] for row in rest])


@pytest.mark.parametrize("lift", [0, 1, -1])
def test_exact(lift):
    """In rational arithmetic no point is beyond a facet of a hull or in the sphere of a simplex."""
    rng = np.random.default_rng(8)
    for trial in range(45):
        d, n = trial % 3 + 2, int(rng.integers(6, 13))
        x = [rng.random((n, d)), rng.integers(0, 4, (n, d)) / 3, 10**rng.uniform(-9, 9, (n, d))][trial % 9 // 3]
        try:
            found = ss.Delaunay(x, furthest_site=lift < 0) if lift else ss.ConvexHull(x)
        except ss.QhullError:
            continue
        rows = [[Fraction(v) for v in p] for p in x.tolist()]
        lifted = [[*p, lift * sum(v * v for v in p)] if lift else p for p in rows]
        for s in found.simplices.tolist():
            facet = [[a - b for a, b in zip(lifted[i], lifted[s[0]])] for i in s[1:]]
            beyond = [det([*facet, [a - b for a, b in zip(p, lifted[s[0]])]]) for p in lifted]
            assert min(beyond) >= 0 or max(beyond) <= 0
            assert not lift or det([row[:-1] for row in facet]) != 0


def test_nearly_coplanar():
    rng = np.random.default_rng(3)
    for size in (1e-9, 1e-13, 1e-15, 1e-16):
        x = np.c_[rng.random((60, 2)), size * rng.random(60)]
        hull = ss.ConvexHull(x)
        equations = np.asarray(hull.equations)
        assert (x @ equations[:, :-1].T + equations[:, -1]).max() < 1e-14
        np.testing.assert_allclose(hull.area, 2 * ss.ConvexHull(x[:, :2]).volume, rtol=1e-7)
        tri = ss.Delaunay(x)
        assert len(np.unique(tri.simplices)) == 60
        check_neighbors(np.asarray(tri.simplices), np.asarray(tri.neighbors))
        np.testing.assert_allclose(abs(volumes(x, np.asarray(tri.simplices))).sum(), hull.volume, rtol=1e-3)


@pytest.mark.parametrize("scale", [1e-150, 1e-100, 1e-20, 1e20, 1e100, 1e150])
@pytest.mark.parametrize("d", [2, 3])
def test_scales(d, scale):
    x = points(d, 50)
    unit = ss.Delaunay(x)
    assert sets(ss.Delaunay(x * scale).simplices) == sets(ss.Delaunay(x * scale / scale).simplices) == sets(unit.simplices)
    hull = ss.ConvexHull(x * scale)
    assert sets(hull.simplices) == sets(ss.ConvexHull(x).simplices)
    if abs(d * math.log10(scale)) < 300:
        np.testing.assert_allclose(hull.volume, ss.ConvexHull(x).volume * scale**d, rtol=1e-12)
    vor = np.asarray(ss.Voronoi(x * scale).vertices) / scale
    np.testing.assert_allclose(vor, ss.Voronoi(x).vertices, rtol=1e-6, atol=1e-6)


def test_mixed_scales():
    x = points(3, 100)
    stretched = ss.ConvexHull(x * [1e-150, 1, 1e150])
    assert sets(stretched.simplices) == sets(ss.ConvexHull(x).simplices)
    np.testing.assert_allclose(stretched.volume, ss.ConvexHull(x).volume, rtol=1e-11)
    far = np.r_[x, [[1e150, 0, 0], [0, -1e150, 0]]]
    hull = ss.ConvexHull(far)
    assert {100, 101} <= set(np.asarray(hull.vertices))
    tri = ss.Delaunay(far)
    assert len(np.unique(tri.simplices)) == 102
    check_neighbors(np.asarray(tri.simplices), np.asarray(tri.neighbors))


@pytest.mark.parametrize("d", SIZES)
@pytest.mark.parametrize("lattice", [False, True])
def test_incremental(d, lattice):
    x = np.random.default_rng(d).permutation(grid(d, 3 if d < 5 else 2)) if lattice else points(d)
    steps = [x[: d + 3], x[d + 3: d + 4], x[d + 4: len(x) // 2 + 5], x[len(x) // 2 + 5:]]
    for kind in (ss.Delaunay, ss.ConvexHull, ss.Voronoi):
        whole = kind(x)
        for restart in (False, True):
            try:
                grown = kind(steps[0], incremental=True)
            except ss.QhullError:  # the first points of a grid may lie in one plane
                continue
            for step in steps[1:]:
                grown.add_points(step, restart=restart)
            np.testing.assert_array_equal(grown.points, x)
            if kind is ss.Voronoi:
                assert sets(grown.ridge_points) == sets(whole.ridge_points)
            elif lattice and kind is ss.Delaunay:
                check_delaunay(grown, x, 1.0)
                assert sets(grown.simplices) == sets(whole.simplices)
            elif lattice:
                np.testing.assert_allclose([grown.volume, grown.area], [1, 2 * d])
                assert sorted(np.asarray(grown.vertices)) == sorted(np.asarray(whole.vertices))
            else:
                assert sets(grown.simplices) == sets(whole.simplices)
            grown.close()
            with pytest.raises(RuntimeError):
                grown.add_points(x[:1])
    with pytest.raises(RuntimeError):
        ss.Delaunay(x).add_points(x[:1])


@pytest.mark.parametrize("d", SIZES)
def test_find_simplex(d):
    x = points(d)
    ours, theirs = ss.Delaunay(x), sp.Delaunay(x)
    q = np.random.default_rng(1).uniform(-0.1, 1.1, (3, 100, d))
    found, expected = np.asarray(ours.find_simplex(q)), theirs.find_simplex(q)
    np.testing.assert_array_equal(found < 0, expected < 0)
    inside = found >= 0
    np.testing.assert_array_equal(np.sort(np.asarray(ours.simplices)[found[inside]]),
                                  np.sort(theirs.simplices[expected[inside]]))
    # By the transform, the point is a mean of the vertices.
    t = np.asarray(ours.transform)[found[inside]]
    c = np.einsum("nij,nj->ni", t[:, :d], q[inside] - t[:, d])
    c = np.c_[c, 1 - c.sum(1)]
    assert c.min(initial=0) > -1e-10
    np.testing.assert_allclose((c[..., None] * x[np.asarray(ours.simplices)[found[inside]]]).sum(1), q[inside], atol=1e-10)
    # The simplex whose plane is the highest above a point holds it.
    np.testing.assert_allclose(np.asarray(ours.plane_distance(q)).max(-1), theirs.plane_distance(q).max(-1), atol=1e-10)
    np.testing.assert_allclose(ours.lift_points(q), theirs.lift_points(q), atol=1e-13)
    at = np.asarray(ours.simplices)[np.asarray(ours.find_simplex(x))]
    assert (at == np.arange(len(x))[:, None]).any(1).all()


@pytest.mark.parametrize("d", SIZES)
def test_vertex_attributes(d):
    x = points(d)
    ours, theirs = ss.Delaunay(x), sp.Delaunay(x)
    assert (np.asarray(ours.simplices)[np.asarray(ours.vertex_to_simplex)] == np.arange(len(x))[:, None]).any(1).all()
    (start, near), (their_start, their_near) = ours.vertex_neighbor_vertices, theirs.vertex_neighbor_vertices
    np.testing.assert_array_equal(start, their_start)
    for i in range(len(x)):
        assert set(near[start[i]:start[i + 1]].tolist()) == set(their_near[start[i]:start[i + 1]])


def ridges(vor):
    """The corners of the ridge of each pair of points."""
    v = np.asarray(vor.vertices)
    return {tuple(sorted(np.asarray(p).tolist())): sorted(np.round(v[i], 6).tolist() if i >= 0 else [np.inf] for i in r)
            for p, r in zip(vor.ridge_points, vor.ridge_vertices)}


@pytest.mark.parametrize("d", [2, 3, 4])
@pytest.mark.parametrize("furthest", [False, True])
def test_voronoi_general_position(d, furthest):
    x = points(d, 60)
    ours, theirs = ss.Voronoi(x, furthest_site=furthest), sp.Voronoi(x, furthest_site=furthest)
    a, b = ridges(ours), ridges(theirs)
    # Qhull leaves out ridges to infinity with few corners.
    edges = {pair for s in sp.Delaunay(x, furthest_site=furthest).simplices for pair in itertools.combinations(sorted(s), 2)}
    assert a.keys() == edges and b.keys() <= edges
    assert all(len(a[pair]) <= d and [np.inf] in a[pair] for pair in edges - b.keys())
    for pair, corners in b.items():
        assert len(corners) == len(a[pair])
    np.testing.assert_allclose(sorted(np.asarray(ours.vertices).tolist()), sorted(theirs.vertices.tolist()), rtol=1e-6)
    for i in range(len(x)):
        mine, other = ours.regions[int(ours.point_region[i])], theirs.regions[theirs.point_region[i]]
        assert len(mine) == len(other)
        near = np.asarray(ours.vertices)[[v for v in mine if v >= 0]]
        distances = np.linalg.norm(near[:, None] - x, axis=-1)
        best = distances.max(1) if furthest else distances.min(1)
        np.testing.assert_allclose(distances[:, i], best, rtol=1e-6)


@pytest.mark.parametrize("angle", [0, 0.3, 1.1])
def test_voronoi_of_grids(angle):
    c, s = np.cos(angle), np.sin(angle)
    x = grid(2, 8) @ [[c, -s], [s, c]]
    ours, theirs = ss.Voronoi(x), sp.Voronoi(x)
    assert ours.vertices.shape == theirs.vertices.shape == (49, 2)
    assert sets(ours.ridge_points) == sets(theirs.ridge_points)
    assert all(len(r) == 2 for r in ours.ridge_vertices)
    cube = ss.Voronoi(grid(3, 4))
    assert cube.vertices.shape == (27, 3)
    assert len(cube.ridge_points) == 3 * 3 * 16
    assert sorted({len(r) for r in cube.ridge_vertices}) == [2, 3, 4]


def test_voronoi_duplicates():
    x = np.r_[points(2, 20), points(2, 20)[:5]]
    vor = ss.Voronoi(x)
    np.testing.assert_array_equal(vor.point_region[20:], vor.point_region[:5])
    assert sets(vor.ridge_points) == sets(ss.Voronoi(x[:20]).ridge_points)


@pytest.mark.parametrize("d", [2, 3, 4, 5])
def test_halfspaces(d):
    rng = np.random.default_rng(d)
    a = rng.normal(size=(40, d))
    h = np.c_[a / np.linalg.norm(a, axis=1)[:, None], -rng.uniform(1, 1.5, 40)]
    inside = np.full(d, 0.01)
    ours, theirs = ss.HalfspaceIntersection(h, inside), sp.HalfspaceIntersection(h, inside)
    np.testing.assert_allclose(sorted(np.asarray(ours.intersections).tolist()), sorted(theirs.intersections.tolist()), rtol=1e-7)
    assert {tuple(sorted(f)) for f in ours.dual_facets} == {tuple(sorted(f)) for f in theirs.dual_facets}
    np.testing.assert_array_equal(ours.dual_vertices, theirs.dual_vertices)
    np.testing.assert_allclose(ours.dual_points, theirs.dual_points, rtol=1e-14)
    np.testing.assert_allclose([ours.dual_volume, ours.dual_area], [theirs.dual_volume, theirs.dual_area], rtol=1e-11)
    grown = ss.HalfspaceIntersection(h[:30], inside, incremental=True)
    grown.add_halfspaces(h[30:])
    np.testing.assert_allclose(sorted(np.asarray(grown.intersections).tolist()),
                               sorted(np.asarray(ours.intersections).tolist()), rtol=1e-9)
    with pytest.raises(ss.QhullError):
        ss.HalfspaceIntersection(h, np.full(d, 5.0))


@pytest.mark.parametrize("d", [2, 3, 4])
def test_halfspaces_of_a_cube(d):
    h = np.r_[np.c_[np.eye(d), -np.ones(d)], np.c_[-np.eye(d), np.zeros(d)]]
    cut = ss.HalfspaceIntersection(h, np.full(d, 0.5))
    assert sorted(np.asarray(cut.intersections).tolist()) == sorted(map(list, itertools.product([0.0, 1.0], repeat=d)))


@pytest.mark.parametrize("d", [2, 3, 4])
def test_spherical_voronoi(d):
    x = np.random.default_rng(d).normal(size=(30, d))
    center = np.arange(d) / 3
    x = 2.5 * x / np.linalg.norm(x, axis=1)[:, None] + center
    ours, theirs = ss.SphericalVoronoi(x, 2.5, center), sp.SphericalVoronoi(x, 2.5, center)
    np.testing.assert_allclose(sorted(np.asarray(ours.vertices).tolist()), sorted(theirs.vertices.tolist()), rtol=1e-9)
    assert [len(r) for r in ours.regions] == [len(r) for r in theirs.regions]
    if d < 4:
        areas = ours.calculate_areas(), theirs.calculate_areas()
        if d == 2:  # of the simplices
            areas = map(sorted, areas)
        np.testing.assert_allclose(*areas, rtol=1e-9)
    if d == 3:
        ours.sort_vertices_of_regions()
        theirs.sort_vertices_of_regions()
        for a, b in zip(ours.regions, theirs.regions, strict=True):
            a, b = np.asarray(ours.vertices)[a], theirs.vertices[b]
            at = np.argmin(((b - a[0])**2).sum(1))
            b = np.roll(b, -at, axis=0)
            assert np.allclose(a, b) or np.allclose(a[1:], b[:0:-1])


def test_coplanar():
    x = np.r_[grid(3, 6), np.random.default_rng(2).random((500, 3))]
    for p in (x, x * [1, 0.01, 100]):
        ours, theirs = (m.ConvexHull(p, qhull_options="Qc") for m in (ss, sp))
        coplanar = np.asarray(ours.coplanar)
        assert set(coplanar[:, 0].tolist()) == set(theirs.coplanar[:, 0].tolist())
        assert all(v in ours.simplices[f] for _, f, v in coplanar.tolist())


def test_options():
    x = points(2, 30)
    q = np.r_[x, [[1.5, 0.5]]]
    ours, theirs = ss.ConvexHull(q, qhull_options="QG30"), sp.ConvexHull(q, qhull_options="QG30")
    assert sets(ours.simplices) == sets(theirs.simplices)
    assert sets(np.asarray(ours.simplices)[np.asarray(ours.good)]) == sets(theirs.simplices[theirs.good])
    opposite = ss.ConvexHull(q, qhull_options="QG-30")
    np.testing.assert_array_equal(opposite.good, ~np.asarray(ours.good))
    assert ss.ConvexHull(x).good is None
    line = np.c_[np.arange(6.0), np.arange(6.0)]
    assert ss.Delaunay(line, qhull_options="QJ").nsimplex > 0
    assert sets(ss.Delaunay(x, qhull_options="Qbb Qc Qz Q12 Qx Pp").simplices) == sets(ss.Delaunay(x).simplices)
    for kind in (ss.ConvexHull, ss.Delaunay, ss.Voronoi):
        with pytest.raises(NotImplementedError):
            kind(x, qhull_options="Qt FA QR3")
    with pytest.raises(ValueError):
        ss.Delaunay(x, incremental=True, qhull_options="Qbb Qz")


@pytest.mark.parametrize("name", ["ConvexHull", "Delaunay", "Voronoi"])
def test_refused(name):
    ours, theirs = getattr(ss, name), getattr(sp, name)
    x = points(3, 10)
    bad = [np.empty((0, 2)), np.ones((5, 1)), x[:3], np.r_[x[:4], [[np.nan] * 3]], np.r_[x, [[np.inf] * 3]],
           np.c_[np.arange(9.0), 2 * np.arange(9.0)], np.ones((6, 2)), np.c_[x[:, :2], np.zeros(10)], np.zeros((4, 3))]
    for p in bad:
        with pytest.raises((ValueError, sp.QhullError)) as expected:
            theirs(p)
        with pytest.raises(ss.QhullError if expected.type is sp.QhullError else ValueError):
            ours(p)
    with pytest.raises(ValueError):
        ours(np.ones(5))
    with pytest.raises(ValueError):
        ours(nm.ma.array(points(2, 5)))


def test_kinds_of_input():
    x = (100 * points(2, 40)).astype(int)
    expected = sets(ss.ConvexHull(x.astype(float)).simplices)
    for p in (x, x.astype(np.float32), x.tolist(), np.asfortranarray(x), x.astype(float)[::-1][::-1]):
        hull = ss.ConvexHull(p)
        assert sets(hull.simplices) == expected
        assert hull.points.dtype == nm.float64 and hull.simplices.dtype == nm.int32


@pytest.mark.parametrize("make", [ss.ConvexHull, ss.Delaunay, ss.Voronoi, lambda x: ss.SphericalVoronoi(x)])
def test_pickle(make):
    x = points(3, 20) - 0.5
    x /= np.linalg.norm(x, axis=1)[:, None]
    a = make(x)
    b = pickle.loads(pickle.dumps(a))
    np.testing.assert_array_equal(a.points, b.points)
    if isinstance(a, ss.Delaunay):
        np.testing.assert_array_equal(a.find_simplex(x / 2), b.find_simplex(x / 2))


VALUES = [math.nan, math.inf, -math.inf, 0.0, -0.0, 5e-324, 1e-300, -1e-300, 1e300, -1e300, 1.7e308, 1e10, 1.0, -1.0]


def special(queue):
    rng = np.random.default_rng(5)
    for trial in range(150):
        d = int(rng.integers(2, 4 if trial % 10 else 5))
        x = rng.choice(VALUES[3:] if trial % 4 else VALUES, (int(rng.integers(1, 25)), d))
        for kind in (ss.ConvexHull, ss.Delaunay, ss.Voronoi):
            try:
                found = kind(x)
            except (ValueError, ss.QhullError):
                continue
            assert np.isfinite(x).all(), x
            if kind is ss.Voronoi:
                continue
            check_neighbors(np.asarray(found.simplices), np.asarray(found.neighbors))
            if kind is ss.Delaunay:
                assert len(np.unique(found.simplices)) == len(np.unique(x + 0.0, axis=0))
                found.find_simplex(rng.choice(VALUES, (20, d)))
                assert found.transform.shape == (found.nsimplex, d + 1, d)
        try:
            ss.HalfspaceIntersection(x, np.zeros(d - 1))
        except (ValueError, ss.QhullError):
            pass
    queue.put("done")


def test_special_values():
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=special, args=(queue,))
    process.start()
    process.join(120)
    alive = process.is_alive()
    if alive:
        process.kill()
    assert not alive and process.exitcode == 0
    assert queue.get(timeout=5) == "done"


class Axes:
    """The part of Matplotlib's axes that the plots use."""

    figure = "figure"

    def __init__(self):
        self.lines, self.collections, self.triangles, self.limits = [], [], None, {}

    def plot(self, x, y, *args, **kwargs):
        self.lines.append((np.asarray(x), np.asarray(y)))

    def triplot(self, x, y, triangles):
        self.triangles = np.asarray(triangles)

    def add_collection(self, c):
        self.collections.append(c)

    def set_xlim(self, *x):
        self.limits["x"] = x

    def set_ylim(self, *x):
        self.limits["y"] = x


def test_plots(monkeypatch):
    collections = types.ModuleType("matplotlib.collections")
    collections.LineCollection = lambda segments, **kwargs: (segments, kwargs)
    monkeypatch.setitem(sys.modules, "matplotlib", types.ModuleType("matplotlib"))
    monkeypatch.setitem(sys.modules, "matplotlib.collections", collections)
    x = np.array([[24.059986986012, 10.971011721360075], [32.49044143557785, 10.970258360366753],
                  [23.79023081978914, 13.108487516946218], [26.38325791238833, 12.93241352743668],
                  [21.53334398353175, 13.346107628161008]])
    ax, tri = Axes(), ss.Delaunay(x)
    assert ss.delaunay_plot_2d(tri, ax=ax) == "figure"
    np.testing.assert_array_equal(ax.triangles, tri.simplices)
    margin = 0.1 * np.ptp(x, axis=0)
    np.testing.assert_allclose([ax.limits["x"], ax.limits["y"]], np.c_[x.min(0) - margin, x.max(0) + margin])
    ax, hull = Axes(), ss.ConvexHull(x)
    ss.convex_hull_plot_2d(hull, ax=ax)
    np.testing.assert_array_equal(ax.collections[0][0], x[np.asarray(hull.simplices)])
    ax = Axes()
    ss.voronoi_plot_2d(ss.Voronoi(x), ax=ax, line_colors="red", show_vertices=False)
    assert len(ax.lines) == 1
    # From SciPy's own test.
    expected = [[[22.51805823, 11.8621754], [-12.09266506, -24.95694485]], [[28.274979, 8.335027], [28.270463, -42.19763338]],
                [[28.27497869, 8.33502697], [43.73223829, 56.44555501]], [[29.53092448, 78.46952378], [33.82572726, 128.81934455]]]
    segments, style = ax.collections[1]
    np.testing.assert_allclose(sorted(segments, key=lambda s: (round(s[0][0], 3), s[1][0])), expected, rtol=1e-6)
    assert style["colors"] == "red" and style["linestyle"] == "dashed"
    for plot, kind in ((ss.delaunay_plot_2d, ss.Delaunay), (ss.convex_hull_plot_2d, ss.ConvexHull), (ss.voronoi_plot_2d, ss.Voronoi)):
        with pytest.raises(ValueError):
            plot(kind(points(3, 10)), ax=Axes())


@pytest.mark.parametrize(("d", "n"), [(2, 40), (3, 40), (5, 30)])
def test_lloyd(d, n):
    """Against the definition, by SciPy's diagrams. Its own steps use ``QJ``, whose diagrams have a site of the point at
    infinity that ``Qz`` adds.
    """
    from sciers.stats import qmc

    plain = np.asarray(qmc.Halton(d, rng=2).random(n))
    a = np.asarray(qmc.Halton(d, rng=2, optimization="lloyd").random(n))
    b, least = plain.copy(), sp.distance.pdist(plain, "cityblock").min()
    for i in range(10):
        vor = sp.Voronoi(b)
        means = np.array([vor.vertices[[v for v in vor.regions[r] if v >= 0]].mean(axis=0) for r in vor.point_region])
        moved = b + (means - b) * (0.1**(i / 10) + 0.9)
        b = np.where(((moved >= 0) & (moved <= 1)).all(axis=1, keepdims=True), moved, b)
        before, least = least, sp.distance.pdist(b, "cityblock").min()
        if abs(least - before) < 1e-5:
            break
    np.testing.assert_allclose(a, b, atol=1e-4)
    assert qmc.geometric_discrepancy(a) >= qmc.geometric_discrepancy(plain)
    with pytest.raises(ValueError):
        qmc.Halton(1, optimization="lloyd").random(5)


@pytest.mark.parametrize("kind", ["ConvexHull", "Delaunay", "Voronoi"])
def test_masked_points_of_numpy_are_refused(kind):
    with pytest.raises(ValueError, match="masked array"):
        getattr(ss, kind)(np.ma.masked_array(np.random.rand(9, 2), mask=np.eye(9, 2)))
