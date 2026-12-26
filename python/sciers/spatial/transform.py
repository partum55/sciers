"""``scipy.spatial.transform`` on the Rust core: ``Rotation``, ``RigidTransform``, ``Slerp`` and ``RotationSpline``.

A ``Rotation`` holds quaternions of shape ``(..., 4)`` and a ``RigidTransform`` matrices of shape ``(..., 4, 4)``, both
in ``float64``. Operations between several of them broadcast the leading shapes.
"""

import functools as _functools
import math as _math
import numbers as _numbers
import warnings as _warnings
from types import GenericAlias as _GenericAlias

import numers as _nm

from .._rng import default_rng
from .._sciers import _transform

__all__ = ["RigidTransform", "Rotation", "RotationSpline", "Slerp"]

_GIMBAL = ("Gimbal lock detected. Setting third angle to zero since it is not possible to uniquely determine all "
           "angles.")
_UNIQUE = "Optimal rotation is not uniquely or poorly defined for the given sets of vectors."


def _float(x):
    x = _nm.asarray(x)
    if x.dtype.kind == "c":
        raise ValueError("Complex values are not supported")
    return x if x.dtype == _nm.float64 else x.astype(_nm.float64)


def _item(x):
    """A scalar for an array without dimensions."""
    return x[()] if x.ndim == 0 else x


def _index(indexer):
    """An indexer with arrays of other libraries as those of numers."""
    if type(indexer) is tuple:
        return tuple(map(_index, indexer))
    if hasattr(indexer, "__array__") and getattr(indexer, "ndim", 0) and not isinstance(indexer, _nm.Array):
        return _nm.asarray(indexer)
    return indexer


def _shape(num, shape, both):
    if num is not None and shape is not None:
        raise ValueError(f"Only one of `num` {both} `shape` can be specified.")
    if num is not None:
        return (num,)
    if shape is None:
        return ()
    if isinstance(shape, _numbers.Integral):
        return (shape,)
    if not isinstance(shape, tuple):
        raise ValueError("`shape` must be an int or a tuple of ints or None.")  # noqa: TRY004 (SciPy's)
    return shape


def _axis(axis):
    if axis is None or isinstance(axis, tuple):
        return None if axis is None else list(axis)
    if not isinstance(axis, _numbers.Integral):
        raise ValueError("`axis` must be None, int, or tuple of ints.")  # noqa: TRY004 (SciPy's)
    return [axis]


def _weights(weights, shape, noun):
    """The checks of the weights of a mean of a row of elements; those of more dimensions are broadcast."""
    if weights is None:
        return None
    weights = _float(weights)
    if len(shape) <= 1:
        if (weights < 0).any():
            raise ValueError("`weights` must be non-negative.")
        if weights.ndim != 1:
            raise ValueError(f"Expected `weights` to be 1 dimensional, got {weights.shape}.")
        n = shape[0] if shape else 1
        if weights.shape[0] != n:
            raise ValueError(f"Expected `weights` to have number of values equal to number of {noun}, got "
                             f"{weights.shape[0]} values and {n} {noun}.")
        if not shape:
            return weights.reshape(())
    return weights


def _exponent(n):
    if getattr(n, "shape", ()) not in ((), (1,)):
        raise ValueError("Array exponent must be a scalar")
    return float(n[0] if getattr(n, "shape", ()) else n)


def _seeded(f):
    """SciPy's handling of its argument ``rng``, formerly ``random_state``: by the new name a seed goes to
    ``default_rng``, by position or by the old name to ``RandomState``.
    """
    @_functools.wraps(f)
    def g(*args, **kwargs):
        if "rng" in kwargs and "random_state" in kwargs:
            raise TypeError("random() got multiple values for argument now known as `rng`. Specify one of `rng` or "
                            "`random_state`.")
        if "rng" in kwargs and not hasattr(kwargs["rng"], "normal"):
            kwargs["rng"] = default_rng(kwargs["rng"])
        if "random_state" in kwargs:
            kwargs["rng"] = kwargs.pop("random_state")
        return f(*args, **kwargs)

    return g


class Rotation:
    """Rotations in three dimensions: one, or an array of them of any shape.

    Make them with the ``from_...`` methods. ``r.apply(v)`` rotates vectors, ``p * q`` is the rotation ``q`` followed by
    ``p``, ``r ** n`` turns ``n`` times as far and ``r[i]`` selects.
    """

    __class_getitem__ = classmethod(_GenericAlias)

    def __init__(self, quat, normalize=True, copy=True, scalar_first=False):
        quat = _float(quat)
        if quat.ndim == 0 or quat.shape[-1] != 4:
            raise ValueError(f"Expected `quat` to have shape (..., 4), got {quat.shape}.")
        if normalize or copy or scalar_first:
            quat = _transform.from_quat(quat, bool(normalize), bool(scalar_first))
        self._quat = quat

    @staticmethod
    def _from_raw_quat(quat):
        """A rotation that takes a new array of unit quaternions as it is."""
        r = object.__new__(Rotation)
        r._quat = quat
        return r

    @staticmethod
    def from_quat(quat, *, scalar_first=False):
        """From quaternions ``(x, y, z, w)``, or ``(w, x, y, z)`` with ``scalar_first``, which are normalized."""
        return Rotation(quat, scalar_first=scalar_first)

    @staticmethod
    def from_matrix(matrix, *, assume_valid=False):
        """From rotation matrices. Ones that are not orthogonal are replaced by the nearest that are, unless
        ``assume_valid``.
        """
        return Rotation._from_raw_quat(_transform.from_matrix(_float(matrix), bool(assume_valid)))

    @staticmethod
    def from_rotvec(rotvec, degrees=False):
        """From rotation vectors: the axis times the angle."""
        return Rotation._from_raw_quat(_transform.from_rotvec(_float(rotvec), bool(degrees)))

    @staticmethod
    def from_euler(seq, angles, degrees=False):
        """From turns about the coordinate axes, such as ``"xyz"`` (about the fixed axes) or ``"ZXZ"`` (about the
        turned ones).
        """
        return Rotation._from_raw_quat(_transform.from_euler(seq, _float(angles), bool(degrees)))

    @staticmethod
    def from_davenport(axes, order, angles, degrees=False):
        """From turns about up to three axes of any direction, each orthogonal to the next. ``order`` is ``"e"``
        (``"extrinsic"``) or ``"i"`` (``"intrinsic"``).
        """
        axes, angles = _float(axes), _float(angles)
        return Rotation._from_raw_quat(_transform.from_davenport(axes, order, angles, bool(degrees)))

    @staticmethod
    def from_mrp(mrp):
        """From modified Rodrigues parameters: the axis times ``tan(angle / 4)``."""
        return Rotation._from_raw_quat(_transform.from_mrp(_float(mrp)))

    @classmethod
    def create_group(cls, group, axis="Z"):
        """The rotation group ``"I"``, ``"O"``, ``"T"``, ``"Cn"`` or ``"Dn"``."""
        if not isinstance(group, str):
            raise ValueError("`group` argument must be a string")  # noqa: TRY004 (SciPy's)
        if not isinstance(axis, str):
            raise ValueError("`axis` must be one of x, y, z, X, Y, Z")  # noqa: TRY004 (SciPy's)
        return cls(_transform.create_group(group, axis), normalize=False)

    def as_quat(self, canonical=False, *, scalar_first=False):
        """Quaternions ``(x, y, z, w)``; with ``canonical`` those with a positive ``w``."""
        return _transform.as_quat(self._quat, bool(canonical), bool(scalar_first))

    def as_matrix(self):
        return _transform.as_matrix(self._quat)

    def as_rotvec(self, degrees=False):
        return _transform.as_rotvec(self._quat, bool(degrees))

    def as_mrp(self):
        return _transform.as_mrp(self._quat)

    def as_euler(self, seq, degrees=False, *, suppress_warnings=False):
        """The three Euler angles about the axes of ``seq``. In gimbal lock the third one is 0, with a warning."""
        angles, locked = _transform.as_euler(self._quat, seq, bool(degrees))
        if locked and not suppress_warnings:
            _warnings.warn(_GIMBAL, stacklevel=2)
        return angles

    def as_davenport(self, axes, order, degrees=False, *, suppress_warnings=False):
        """The angles about three axes, the generalization of ``as_euler``."""
        angles, locked = _transform.as_davenport(self._quat, _float(axes), order, bool(degrees))
        if locked and not suppress_warnings:
            _warnings.warn(_GIMBAL, stacklevel=2)
        return angles

    @staticmethod
    def concatenate(rotations):
        """The rotations of several objects, one after another."""
        if isinstance(rotations, Rotation):
            return Rotation(rotations.as_quat(), normalize=False)
        if not all(isinstance(x, Rotation) for x in rotations):
            raise TypeError("input must contain Rotation objects only")
        return Rotation._from_raw_quat(_nm.concatenate([_nm.atleast_2d(x._quat) for x in rotations]))

    def apply(self, vectors, inverse=False):
        """The vectors rotated, or rotated back with ``inverse``."""
        vectors = _float(vectors)
        if vectors.ndim == 0 or vectors.shape[-1] != 3:
            raise ValueError(f"Expected input of shape (..., 3), got {vectors.shape}.")
        return _transform.apply(self._quat, vectors, bool(inverse))

    def __mul__(self, other):
        if not isinstance(other, Rotation):
            return NotImplemented
        return Rotation._from_raw_quat(_transform.compose(self._quat, other._quat))

    def __pow__(self, n, modulus=None):
        if modulus is not None:
            raise NotImplementedError("modulus not supported")
        return Rotation._from_raw_quat(_transform.pow(self._quat, _exponent(n)))

    def inv(self):
        return Rotation._from_raw_quat(_transform.inv(self._quat))

    def magnitude(self):
        """The angles in radians."""
        return _item(_transform.magnitude(self._quat))

    def approx_equal(self, other, atol=None, degrees=False):
        """Whether the angle to ``other`` is less than ``atol``."""
        if atol is None:
            if degrees:
                _warnings.warn("atol must be set to use the degrees flag, defaulting to 1e-8 radians.", stacklevel=2)
            atol = 1e-8
        elif degrees:
            atol = atol * _math.pi / 180
        return _item(_transform.approx_equal(self._quat, other._quat, float(atol)))

    def mean(self, weights=None, axis=None):
        """The rotation with the least sum of squared chordal distances to these."""
        weights = _weights(weights, self.shape, "rotations")
        return Rotation._from_raw_quat(_transform.mean(self._quat, weights, _axis(axis)))

    def reduce(self, left=None, right=None, return_indices=False):
        """Each rotation ``p`` as the ``l * p * r`` with the smallest angle, over ``l`` in ``left`` and ``r`` in
        ``right``.
        """
        left = None if left is None else left.as_quat()
        right = None if right is None else right.as_quat()
        quat, li, ri = _transform.reduce(self._quat, left, right)
        rotation = Rotation._from_raw_quat(quat)
        if not return_indices:
            return rotation
        shape = self.shape or (1,)
        li, ri = (None if i is None else _nm.asarray(i, dtype=_nm.int64).reshape(shape) for i in (li, ri))
        return rotation, li, ri

    def __getitem__(self, indexer):
        if self.single:
            raise TypeError("Single rotation is not subscriptable.")
        return Rotation(self._quat[_index(indexer), ...], normalize=False)

    def __setitem__(self, indexer, value):
        if self.single:
            raise TypeError("Single rotation is not subscriptable.")
        if not isinstance(value, Rotation):
            raise TypeError("value must be a Rotation object")
        quat = self._quat.copy()
        quat[_index(indexer)] = value.as_quat()
        self._quat = quat

    @staticmethod
    def identity(num=None, *, shape=None):
        """Rotations that do nothing."""
        quat = _nm.zeros((*_shape(num, shape, "or"), 4))
        quat[..., 3] = 1
        return Rotation._from_raw_quat(quat)

    @staticmethod
    @_seeded
    def random(num=None, rng=None, *, shape=None):
        """Uniformly distributed rotations. ``rng`` takes a generator of ``numers.random`` or of NumPy, or a seed."""
        shape = _shape(num, shape, "or")
        if rng is None:
            rng = _nm.random
        elif isinstance(rng, _numbers.Integral):
            rng = _nm.random.RandomState(rng)
        elif not hasattr(rng, "normal"):
            raise ValueError(f"'{rng}' cannot be used to seed a numpy.random.RandomState instance")
        return Rotation(rng.normal(size=(*shape, 4)))

    @staticmethod
    def align_vectors(a, b, weights=None, return_sensitivity=False):
        """The rotation that takes the vectors ``b`` closest to ``a``, and the root of the weighted sum of squared
        distances that are left. One weight may be infinite: its pair is aligned exactly.
        """
        weights = None if weights is None else _float(weights)
        quat, rssd, sensitivity, poor = _transform.align_vectors(_float(a), _float(b), weights,
                                                                 bool(return_sensitivity))
        if poor:
            _warnings.warn(_UNIQUE, stacklevel=2)
        found = Rotation._from_raw_quat(quat), _nm.float64(rssd)
        return (*found, sensitivity) if return_sensitivity else found

    @property
    def single(self):
        return self._quat.ndim == 1

    @property
    def shape(self):
        return self._quat.shape[:-1]

    def __bool__(self):
        return True

    def __len__(self):
        if self.single:
            raise TypeError("Single rotation has no len().")
        return self._quat.shape[0]

    def __iter__(self):
        if self.single:
            raise TypeError("Single rotation is not iterable.")
        for i in range(self._quat.shape[0]):
            yield Rotation(self._quat[i, ...], normalize=False)

    def __repr__(self):
        lines = f"{self.as_matrix()!r}".splitlines()
        lines[1:] = [" " * 21 + line for line in lines[1:]]
        return "Rotation.from_matrix(" + "\n".join(lines) + ")"


class RigidTransform:
    """Rigid transforms ``x -> R x + t`` in three dimensions: one, or an array of them of any shape.

    ``t1 * t2`` is ``t2`` followed by ``t1``, ``t ** n`` goes ``n`` times as far and ``t[i]`` selects.
    """

    __class_getitem__ = classmethod(_GenericAlias)

    def __init__(self, matrix, normalize=True, copy=True):
        matrix = _float(matrix)
        if matrix.shape[-2:] != (4, 4):
            raise ValueError(f"Expected `matrix` to have shape (..., 4, 4), got {matrix.shape}.")
        if normalize or copy:
            matrix = _transform.tf_from_matrix(matrix, bool(normalize))
        self._matrix = matrix

    @staticmethod
    def _from_raw_matrix(matrix):
        t = object.__new__(RigidTransform)
        t._matrix = matrix
        return t

    @staticmethod
    def from_matrix(matrix):
        """From homogeneous matrices, whose rotation parts are made orthogonal."""
        return RigidTransform(matrix)

    @staticmethod
    def from_rotation(rotation):
        if not isinstance(rotation, Rotation):
            raise TypeError(f"Expected `rotation` to be a `Rotation` instance, got {type(rotation)}.")
        return RigidTransform._from_raw_matrix(_transform.tf_from_rotation(rotation._quat))

    @staticmethod
    def from_translation(translation):
        return RigidTransform._from_raw_matrix(_transform.tf_from_translation(_float(translation)))

    @staticmethod
    def from_components(translation, rotation):
        """The rotation followed by the translation."""
        turn = RigidTransform.from_rotation(rotation)
        return RigidTransform.from_translation(translation) * turn

    @staticmethod
    def from_exp_coords(exp_coords):
        """From exponential coordinates: a rotation vector and the translation part of the logarithm."""
        return RigidTransform._from_raw_matrix(_transform.tf_from_exp_coords(_float(exp_coords)))

    @staticmethod
    def from_dual_quat(dual_quat, *, scalar_first=False):
        """From dual quaternions, the real part first, which are normalized."""
        matrix = _transform.tf_from_dual_quat(_float(dual_quat), bool(scalar_first))
        return RigidTransform._from_raw_matrix(matrix)

    @staticmethod
    def identity(num=None, *, shape=None):
        shape = _shape(num, shape, "and")
        return RigidTransform._from_raw_matrix(_nm.tile(_nm.eye(4), (*shape, 1, 1)))

    @staticmethod
    def concatenate(transforms):
        """The transforms of several objects, one after another."""
        if isinstance(transforms, RigidTransform):
            return RigidTransform._from_raw_matrix(transforms.as_matrix())
        if not all(isinstance(x, RigidTransform) for x in transforms):
            raise TypeError("input must contain RigidTransform objects only")
        matrices = [x._matrix.reshape((1, 4, 4)) if x.single else x._matrix for x in transforms]
        return RigidTransform._from_raw_matrix(_nm.concatenate(matrices))

    def mean(self, weights=None, axis=None):
        """The mean rotation and the mean translation."""
        if weights is not None and len(self.shape) > 1:
            weights = _float(weights)
            if (weights < 0).any():
                raise ValueError("`weights` must be non-negative.")
            if weights.shape != self.shape:
                raise ValueError(f"Expected `weights` to match transform shape, got shape {weights.shape} for "
                                 f"{self.shape} transformations.")
        weights = _weights(weights, self.shape, "transforms")
        return RigidTransform._from_raw_matrix(_transform.tf_mean(self._matrix, weights, _axis(axis)))

    def as_matrix(self):
        return self._matrix.copy()

    def as_components(self):
        """``(translation, rotation)``."""
        return self.translation, self.rotation

    def as_exp_coords(self):
        return _transform.tf_as_exp_coords(self._matrix)

    def as_dual_quat(self, *, scalar_first=False):
        return _transform.tf_as_dual_quat(self._matrix, bool(scalar_first))

    def __len__(self):
        if self.single:
            raise TypeError("Single transform has no len")
        return self._matrix.shape[0]

    def __getitem__(self, indexer):
        if self.single:
            raise TypeError("Single transform is not subscriptable.")
        return RigidTransform(self._matrix[_index(indexer), ...], normalize=False)

    def __setitem__(self, indexer, value):
        if self.single:
            raise TypeError("Single transform is not subscriptable.")
        if not isinstance(value, RigidTransform):
            raise TypeError("value must be a RigidTransform object")
        matrix = self._matrix.copy()
        matrix[_index(indexer)] = value.as_matrix()
        self._matrix = matrix

    def __iter__(self):
        if self.single:
            raise TypeError("Single transform is not iterable.")
        for i in range(self._matrix.shape[0]):
            yield RigidTransform(self._matrix[i, ...], normalize=False)

    def __mul__(self, other):
        if isinstance(other, Rotation):
            other = RigidTransform.from_rotation(other)
        elif not isinstance(other, RigidTransform):
            return NotImplemented
        return RigidTransform._from_raw_matrix(_transform.tf_compose(self._matrix, other._matrix))

    def __rmul__(self, other):
        if isinstance(other, Rotation):
            return RigidTransform.from_rotation(other) * self
        return NotImplemented

    def __pow__(self, n):
        return RigidTransform._from_raw_matrix(_transform.tf_pow(self._matrix, _exponent(n)))

    def inv(self):
        return RigidTransform._from_raw_matrix(_transform.tf_inv(self._matrix))

    def apply(self, vector, inverse=False):
        """The points transformed, or transformed back with ``inverse``."""
        return _transform.tf_apply(self._matrix, _float(vector), bool(inverse))

    @property
    def rotation(self):
        return Rotation.from_matrix(self._matrix[..., :3, :3])

    @property
    def translation(self):
        return self._matrix[..., :3, 3].copy()

    @property
    def single(self):
        return self._matrix.ndim == 2

    @property
    def shape(self):
        return self._matrix.shape[:-2]

    def __repr__(self):
        lines = f"{self.as_matrix()!r}".splitlines()
        lines[1:] = [" " * 27 + line for line in lines[1:]]
        return "RigidTransform.from_matrix(" + "\n".join(lines) + ")"


def _check_rank(rotations):
    if len(rotations.shape) > 1:
        raise ValueError("Rotations with more than 1 leading dimension are not supported.")


class Slerp:
    """Spherical linear interpolation between rotations: constant angular velocity from each to the next."""

    def __init__(self, times, rotations):
        if not isinstance(rotations, Rotation):
            raise TypeError("`rotations` must be a `Rotation` instance.")
        if rotations.single or len(rotations) <= 1:
            raise ValueError("`rotations` must be a sequence of at least 2 rotations.")
        _check_rank(rotations)
        times = _float(times)
        if times.ndim != 1:
            raise ValueError(f"Expected times to be specified in a 1 dimensional array, got {times.ndim} dimensions.")
        self._knots = rotations[:]
        self._slerp = _transform.Slerp(times.tolist(), self._knots.as_quat())
        self.times = times
        self.timedelta = _nm.diff(times)
        self.rotations = rotations[:-1]
        self.rotvecs = self._slerp.rotvecs()

    def __call__(self, times):
        """The rotations at ``times``, within those of the key rotations."""
        return Rotation._from_raw_quat(self._slerp.evaluate(_float(times)))

    def __reduce__(self):
        return Slerp, (self.times, self._knots)


class RotationSpline:
    """A curve through rotations with continuous angular velocity and acceleration."""

    def __init__(self, times, rotations):
        from ..interpolate import PPoly

        if rotations.single:
            raise ValueError("`rotations` must be a sequence of rotations.")
        _check_rank(rotations)
        times = _float(times)
        if len(rotations) == 1:
            raise ValueError("`rotations` must contain at least 2 rotations.")
        if times.ndim != 1:
            raise ValueError("`times` must be 1-dimensional.")
        if len(times) == len(rotations) and (_nm.diff(times) <= 0).any():
            raise ValueError("Values in `times` must be in a strictly increasing order.")
        coefficients = _transform.spline_coefficients(times.tolist(), rotations.as_quat())
        self.times = times
        self.rotations = rotations
        self.interpolator = PPoly(coefficients, times)

    def __call__(self, times, order=0):
        """The rotations at ``times``, or their angular rates (``order=1``) or accelerations (``order=2``)."""
        if order not in [0, 1, 2]:
            raise ValueError("`order` must be 0, 1 or 2.")
        times = _float(times)
        if times.ndim > 1:
            raise ValueError("`times` must be at most 1-dimensional.")
        single = times.ndim == 0
        times = _nm.atleast_1d(times)
        rotvecs = self.interpolator(times)
        if order == 0:
            index = _nm.clip(_nm.searchsorted(self.times, times, side="right") - 1, 0, len(self.times) - 2)
            result = self.rotations[index] * Rotation.from_rotvec(rotvecs)
        else:
            second = None if order == 1 else self.interpolator(times, 2)
            result = _transform.angular_rates(rotvecs, self.interpolator(times, 1), second)
        return result[0] if single else result
