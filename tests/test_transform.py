"""``sciers.spatial.transform`` compared with SciPy."""

import copy
import pickle
import warnings

import numers as nm
import numpy as np
import pytest
from numpy.testing import assert_allclose
from sciers.spatial.transform import RigidTransform, Rotation, RotationSpline, Slerp
from scipy.spatial import transform as theirs

RNG = np.random.default_rng(0)
QUATS = RNG.normal(size=(7, 4))
# Also with the singularities of the conversions: no turn, half turns and tiny ones.
SPECIAL = np.array([[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [1e-9, 0, 0, 1], [1, 1, 0, 0],
                    [0, 1, 0, 1], [0, 0, -1, -1]], float)
ALL = np.concatenate([QUATS, SPECIAL])
VECTORS = RNG.normal(size=(len(ALL), 3))


def same(ours, expected, tol=1e-12):
    assert np.shape(ours) == np.shape(expected)
    assert_allclose(np.asarray(ours), np.asarray(expected), rtol=tol, atol=tol)


def pair(q=ALL):
    return Rotation.from_quat(q), theirs.Rotation.from_quat(q)


@pytest.mark.parametrize("quat", [ALL, ALL[0], ALL.reshape(3, 5, 4), ALL[:0]], ids=["stack", "single", "2d", "empty"])
def test_conversions(quat):
    r, s = pair(quat)
    assert r.shape == s.shape and r.single == s.single
    for canonical in (False, True):
        same(r.as_quat(canonical), s.as_quat(canonical))
        same(r.as_quat(canonical, scalar_first=True), s.as_quat(canonical, scalar_first=True))
    same(r.as_matrix(), s.as_matrix())
    same(r.as_rotvec(), s.as_rotvec())
    same(r.as_rotvec(degrees=True), s.as_rotvec(degrees=True))
    same(r.as_mrp(), s.as_mrp())
    same(r.magnitude(), s.magnitude())
    same(r.inv().as_quat(), s.inv().as_quat())
    for n in (0, 1, -1, 2, 0.3, -2.5):
        same((r ** n).as_quat(), (s ** n).as_quat())
    if quat.size:
        same(Rotation.from_matrix(s.as_matrix()).as_quat(), theirs.Rotation.from_matrix(s.as_matrix()).as_quat())
        same(Rotation.from_rotvec(s.as_rotvec()).as_quat(), theirs.Rotation.from_rotvec(s.as_rotvec()).as_quat())
        same(Rotation.from_mrp(s.as_mrp()).as_quat(), theirs.Rotation.from_mrp(s.as_mrp()).as_quat())


def test_skewed_matrices_are_orthogonalized():
    m = theirs.Rotation.from_quat(QUATS).as_matrix() + 0.05 * RNG.normal(size=(len(QUATS), 3, 3))
    same(Rotation.from_matrix(m).as_matrix(), theirs.Rotation.from_matrix(m).as_matrix())
    with pytest.raises(ValueError, match="Non-positive determinant"):
        Rotation.from_matrix(np.diag([1, 1, -1]))


SEQUENCES = ["xyz", "zyx", "xzx", "XYZ", "ZXZ", "YXZ"]


@pytest.mark.parametrize("seq", SEQUENCES)
def test_euler(seq):
    r, s = pair()
    for degrees in (False, True):
        with warnings.catch_warnings(record=True) as ours:
            warnings.simplefilter("always")
            a = r.as_euler(seq, degrees)
        with warnings.catch_warnings(record=True) as expected:
            warnings.simplefilter("always")
            b = s.as_euler(seq, degrees)
        assert len(ours) == len(expected)
        same(a, b, 1e-10)
    angles = RNG.uniform(-3, 3, (4, 3))
    same(Rotation.from_euler(seq, angles).as_quat(), theirs.Rotation.from_euler(seq, angles).as_quat())
    same(Rotation.from_euler(seq[:1], 30, True).as_quat(), theirs.Rotation.from_euler(seq[:1], 30, True).as_quat())


@pytest.mark.parametrize("order", ["e", "intrinsic"])
def test_davenport(order):
    r, s = pair(QUATS)
    axes = theirs.Rotation.from_quat(QUATS[0]).apply([[1, 0, 0], [0, 1, 0], [1, 0, 0]])
    for a in (axes, np.eye(3), -np.eye(3)[::-1]):
        same(r.as_davenport(a, order), s.as_davenport(a, order), 1e-10)
    angles = RNG.uniform(-3, 3, (5, 3))
    same(Rotation.from_davenport(axes, order, angles).as_quat(),
         theirs.Rotation.from_davenport(axes, order, angles).as_quat())
    same(Rotation.from_davenport(axes[0], order, 0.5).as_quat(),
         theirs.Rotation.from_davenport(axes[0], order, 0.5).as_quat())
    with pytest.raises(ValueError, match="orthogonal"):
        Rotation.from_davenport([[1, 0, 0], [1, 1, 0]], order, [1, 2])


@pytest.mark.parametrize("left,right", [((4,), (4,)), ((), (5, 4)), ((3, 4), ()), ((2, 1, 4), (3, 4))])
def test_composition_and_apply_broadcast(left, right):
    p, q = (RNG.normal(size=(*s[:-1], 4) if s else (4,)) for s in (left, right))
    a, b = Rotation.from_quat(p), theirs.Rotation.from_quat(p)
    c, d = Rotation.from_quat(q), theirs.Rotation.from_quat(q)
    same((a * c).as_quat(), (b * d).as_quat())
    assert np.array_equal(a.approx_equal(c, atol=1.5), b.approx_equal(d, atol=1.5))
    v = RNG.normal(size=c.shape + (3,))
    for inverse in (False, True):
        same(a.apply(v, inverse), b.apply(v, inverse))


def test_mean_reduce_and_groups():
    r, s = pair()
    weights = RNG.uniform(size=len(ALL))
    assert (r.mean().inv() * Rotation.from_quat(s.mean().as_quat())).magnitude() < 1e-12
    assert (r.mean(weights).inv() * Rotation.from_quat(s.mean(weights).as_quat())).magnitude() < 1e-12
    grid = ALL.reshape(3, 5, 4)
    for axis in (None, 0, -1, (0, 1), ()):
        ours, expected = pair(grid)[0].mean(axis=axis), pair(grid)[1].mean(axis=axis)
        assert ours.shape == expected.shape
        same(ours.as_matrix(), expected.as_matrix(), 1e-10)
    for group in ("I", "O", "T", "C1", "C5", "D4"):
        for axis in "xyZ":
            same(Rotation.create_group(group, axis).as_quat(), theirs.Rotation.create_group(group, axis).as_quat())
    left, right = Rotation.create_group("T"), Rotation.create_group("C3")
    ours = pair(QUATS)[0].reduce(left, right, return_indices=True)
    expected = pair(QUATS)[1].reduce(theirs.Rotation.create_group("T"), theirs.Rotation.create_group("C3"),
                                     return_indices=True)
    same(ours[0].as_matrix(), expected[0].as_matrix())
    same(ours[0].magnitude(), expected[0].magnitude())


@pytest.mark.parametrize("weights", [None, [1, 2, 3, 4, 5], [np.inf, 1, 1, 1, 1], [1, 1, np.inf, 1, 1]])
def test_align_vectors(weights):
    a, b = VECTORS[:5], VECTORS[5:10]
    ours, expected = (cls.align_vectors(a, b, weights) for cls in (Rotation, theirs.Rotation))
    same(ours[0].as_matrix(), expected[0].as_matrix(), 1e-10)
    same(ours[1], expected[1], 1e-10)
    if weights is None or np.isfinite(weights).all():
        ours, expected = (cls.align_vectors(a, b, weights, True) for cls in (Rotation, theirs.Rotation))
        same(ours[2], expected[2], 1e-10)


@pytest.mark.parametrize("b", [[1, 0, 0], [-1, 0, 0], [-1, 1e-5, 0], [1, 1e-6, 0]])
def test_align_one_vector(b):
    ours, expected = (cls.align_vectors([1, 0, 0], b) for cls in (Rotation, theirs.Rotation))
    same(ours[0].as_matrix(), expected[0].as_matrix(), 1e-10)
    same(ours[1], expected[1])
    with pytest.warns(UserWarning, match="not uniquely"):
        Rotation.align_vectors([b, b], [b, b])


def test_random_streams_are_those_of_numpy():
    same(Rotation.random(4, rng=1).as_quat(), theirs.Rotation.random(4, rng=1).as_quat())
    same(Rotation.random(4, random_state=1).as_quat(), theirs.Rotation.random(4, random_state=1).as_quat())
    same(Rotation.random(4, 1).as_quat(), theirs.Rotation.random(4, 1).as_quat())
    same(Rotation.random(rng=np.random.default_rng(2), shape=(2, 3)).as_quat(),
         theirs.Rotation.random(rng=np.random.default_rng(2), shape=(2, 3)).as_quat())
    assert Rotation.random().single


def test_indexing_concatenation_and_copies():
    r, s = pair()
    mask = np.arange(len(ALL)) % 3 == 0
    for index in (2, -1, slice(1, 6, 2), mask, np.array([3, 0, 3]), [1, 2], None, nm.asarray([1, 0])):
        other = np.asarray(index) if isinstance(index, nm.Array) else index
        same(r[index].as_quat(), s[other].as_quat())
    assert len(r) == len(ALL) and len(list(r)) == len(ALL)
    assert np.shape(np.array(r, dtype=object)) == (len(ALL),)
    r[1:3] = r[4:6]
    s[1:3] = s[4:6]
    same(r.as_quat(), s.as_quat())
    same(Rotation.concatenate([r[0], r[1:4]]).as_quat(), theirs.Rotation.concatenate([s[0], s[1:4]]).as_quat())
    for other in (pickle.loads(pickle.dumps(r)), copy.deepcopy(r), Rotation.identity(len(ALL)) * r):
        same(other.as_matrix(), r.as_matrix())
    assert repr(Rotation.identity()) == repr(theirs.Rotation.identity())
    assert repr(RigidTransform.identity()) == repr(theirs.RigidTransform.identity())
    with pytest.raises(TypeError, match="not subscriptable"):
        r[0][0]
    with pytest.raises(TypeError, match="no len"):
        len(r[0])


def transforms(n=6):
    t = RNG.normal(size=(n, 3))
    q = RNG.normal(size=(n, 4))
    return (RigidTransform.from_components(t, Rotation.from_quat(q)),
            theirs.RigidTransform.from_components(t, theirs.Rotation.from_quat(q)))


def test_rigid_transforms():
    a, b = transforms()
    c, d = transforms()
    v = VECTORS[:6]
    same(a.as_matrix(), b.as_matrix())
    same(a.translation, b.translation)
    same(a.rotation.as_matrix(), b.rotation.as_matrix())
    same(a.as_exp_coords(), b.as_exp_coords())
    same(a.as_dual_quat(), b.as_dual_quat())
    same(a.as_dual_quat(scalar_first=True), b.as_dual_quat(scalar_first=True))
    same((a * c).as_matrix(), (b * d).as_matrix())
    same(a.inv().as_matrix(), b.inv().as_matrix())
    for n in (0, 1, -1, 3, 0.5):
        same((a ** n).as_matrix(), (b ** n).as_matrix())
    for inverse in (False, True):
        same(a.apply(v, inverse), b.apply(v, inverse))
        same(a[0].apply(v[0], inverse), b[0].apply(v[0], inverse))
    same(a.mean().as_matrix(), b.mean().as_matrix())
    same(a.mean(np.arange(6.0)).as_matrix(), b.mean(np.arange(6.0)).as_matrix())
    same(RigidTransform.from_exp_coords(a.as_exp_coords()).as_matrix(), a.as_matrix())
    dual = RNG.normal(size=(4, 8))
    same(RigidTransform.from_dual_quat(dual).as_matrix(), theirs.RigidTransform.from_dual_quat(dual).as_matrix())
    r, s = pair(QUATS[:6])
    same((r * a).as_matrix(), (s * b).as_matrix())
    same((a * r).as_matrix(), (b * s).as_matrix())
    same(RigidTransform.concatenate([a[0], a[1:]]).as_matrix(), a.as_matrix())
    same(pickle.loads(pickle.dumps(a)).as_matrix(), a.as_matrix())
    same(RigidTransform.identity(shape=(2, 3)).as_matrix(), theirs.RigidTransform.identity(shape=(2, 3)).as_matrix())
    assert RigidTransform.identity().single and RigidTransform.identity(2).shape == (2,)
    with pytest.raises(ValueError, match="last row"):
        RigidTransform.from_matrix(np.ones((4, 4)))


TIMES = np.array([0.0, 1.0, 1.5, 4.0, 5.0, 7.0])


def test_slerp():
    r, s = pair(QUATS[:6])
    ours, expected = Slerp(TIMES, r), theirs.Slerp(TIMES, s)
    at = np.linspace(0, 7, 23)
    same(ours(at).as_quat(), expected(at).as_quat())
    same(ours(1.25).as_quat(), expected(1.25).as_quat())
    same(pickle.loads(pickle.dumps(ours))(at).as_quat(), expected(at).as_quat())
    with pytest.raises(ValueError, match="within the range"):
        ours(7.5)
    with pytest.raises(ValueError, match="strictly increasing"):
        Slerp(TIMES[::-1], r)


@pytest.mark.parametrize("n", [2, 3, 6])
def test_rotation_spline(n):
    r, s = pair(QUATS[:n])
    ours, expected = RotationSpline(TIMES[:n], r), theirs.RotationSpline(TIMES[:n], s)
    at = np.linspace(-1, 8, 31)
    same(ours(at).as_matrix(), expected(at).as_matrix(), 1e-10)
    for order in (1, 2):
        same(ours(at, order), expected(at, order), 1e-9)
        same(ours(0.5, order), expected(0.5, order), 1e-9)
    assert ours(0.5).single
    same(pickle.loads(pickle.dumps(ours))(at).as_quat(), ours(at).as_quat())
