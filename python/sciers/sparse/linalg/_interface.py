"""Abstract linear algebra library."""

import types
import warnings

import numers as np

from .._base import issparse
from .._construct import swapaxes
from .._sputils import isintlike, isshape

__all__ = ["LinearOperator", "aslinearoperator"]


def _conj(x):
    """The complex conjugate of an array or a sparse array, which ``numers.conj`` does not take."""
    return x.conj() if issparse(x) else np.conj(x)


class LinearOperator:
    """Common interface for performing matrix vector products."""

    # Necessary for right matmul with numpy arrays.
    __array_ufunc__ = None

    # generic type compatibility with scipy-stubs
    __class_getitem__: classmethod = classmethod(types.GenericAlias)

    ndim: int

    def __new__(cls, *args, **kwargs):
        if cls is LinearOperator:
            # Operate as _CustomLinearOperator factory.
            return super().__new__(_CustomLinearOperator)
        else:
            obj = super().__new__(cls)

            if (
                type(obj)._matvec == LinearOperator._matvec
                and type(obj)._matmat == LinearOperator._matmat
            ):
                warnings.warn(
                    "LinearOperator subclass should implement"
                    " at least one of _matvec and _matmat.",
                    category=RuntimeWarning,
                    stacklevel=2,
                )

            return obj

    def __init__(self, dtype, shape):
        """Initialize this LinearOperator."""
        if dtype is not None:
            dtype = np.dtype(dtype)

        shape = tuple(shape)
        if len(shape) < 2:
            raise ValueError(f"invalid shape {shape!r} (must be at least 2-d)")
        if not isshape(shape, check_nd=False):
            raise ValueError(f"invalid shape {shape!r}")

        self.dtype = dtype
        self.shape = shape
        self.ndim = len(shape)

    def _init_dtype(self):
        """Determine the dtype by executing `matvec` on an `int8` test vector."""
        if self.dtype is None:
            v = np.zeros(self.shape[-1], dtype=np.int8)
            try:
                matvec_v = np.asarray(self.matvec(v))
            except (OverflowError, TypeError, RuntimeError):
                self.dtype = np.dtype(np.int64)
            else:
                self.dtype = matvec_v.dtype

    def _matmat(self, X, /):
        """Default matrix-matrix multiplication handler."""
        # NOTE: we can't use `_matvec` directly (for the unbatched case)
        # as we can't assume that user-defined `matvec` functions support batching.
        # TODO: determine whether user-defined `_matvec` supports batching,
        # and use it directly.
        return np.stack(
            [self._matvec(X[..., :, i]) for i in range(X.shape[-1])], axis=-1
        )

    def _matvec(self, x):
        """Default matrix-vector multiplication handler."""
        return self._matmat(x[..., np.newaxis])[..., 0]

    def _shared_matvec(self, x, adjoint: bool = False):
        x = np.asarray(x)

        *self_broadcast_dims, M, N = self.shape
        inner_dim, outer_dim = (M, N) if adjoint else (N, M)

        x_broadcast_dims: tuple[int, ...] = ()
        row_vector: bool = False
        if column_vector := x.shape == (inner_dim, 1):
            func_name = "`rmatvec`" if adjoint else "`matvec`"
            matmat_func_name = "`rmatmat`" if adjoint else "`matmat`"
            msg = (
                f"Calling {func_name} on 'column vectors' of shape "
                f"`({inner_dim}, 1)` was deprecated in SciPy 1.18.0 and will no "
                f"longer be possible in SciPy 1.20.0. "
                f"Please call {matmat_func_name} instead for identical behaviour."
            )
            warnings.warn(msg, FutureWarning, stacklevel=3)
            x = np.reshape(x, (inner_dim,))
        elif x.ndim >= 1 and (row_vector := x.shape[-1] == inner_dim):
            x_broadcast_dims = x.shape[:-1]

        if not (row_vector or column_vector):
            msg = (
                f"Dimension mismatch: `x` must have a shape ending in "
                f"`({inner_dim},)`, or shape `({inner_dim}, 1)`. "
                f"Given shape: {x.shape}"
            )
            raise ValueError(msg)

        y = self._rmatvec(x) if adjoint else self._matvec(x)

        broadcasted_dims = np.broadcast_shapes(self_broadcast_dims, x_broadcast_dims)
        if row_vector:
            y = np.reshape(y, (*broadcasted_dims, outer_dim))
        elif column_vector:
            y = np.reshape(y, (*broadcasted_dims, outer_dim, 1))

        return y

    def matvec(self, x):
        """Matrix-vector multiplication."""
        return self._shared_matvec(x)

    def rmatvec(self, x):
        """Adjoint matrix-vector multiplication."""
        return self._shared_matvec(x, adjoint=True)

    def _rmatvec(self, x):
        """Default implementation of `_rmatvec`. Defers to `_rmatmat` or `adjoint`."""
        if type(self)._adjoint == LinearOperator._adjoint:
            # _adjoint not overridden, prevent infinite recursion
            if (
                hasattr(self, "_rmatmat")
                and type(self)._rmatmat != LinearOperator._rmatmat
            ):
                # Try to use _rmatmat as a fallback
                return self._rmatmat(x[..., np.newaxis])[..., 0]
            raise NotImplementedError
        else:
            return self.H._matvec(x)

    def _shared_matmat(self, X, adjoint: bool = False):
        if not issparse(X):
            X = np.asarray(X)

        if X.ndim < 2:
            raise ValueError(f"Expected at least 2-d ndarray or matrix, not {X.ndim}-d")

        if X.shape[-2] != (self.shape[-2] if adjoint else self.shape[-1]):
            raise ValueError(f"Dimension mismatch: {self.shape}, {X.shape}")

        try:
            Y = self._rmatmat(X) if adjoint else self._matmat(X)
        except Exception as e:
            if issparse(X):
                raise TypeError(
                    "Multipliying LinearOperator with a sparse matrix failed."
                    " Try wrapping the matrix with `aslinearoperator` first,"
                    " or ensuring the operator's `matmat` function"
                    " supports sparse input."
                ) from e
            raise

        return Y

    def matmat(self, X):
        """Matrix-matrix multiplication."""
        return self._shared_matmat(X)

    def rmatmat(self, X):
        """Adjoint matrix-matrix multiplication."""
        return self._shared_matmat(X, adjoint=True)

    def _rmatmat(self, X, /):
        """Default implementation of `_rmatmat`; defers to `rmatvec` or `adjoint`."""
        if type(self)._adjoint == LinearOperator._adjoint:
            # NOTE: we can't use `_rmatvec` directly as we can't assume that
            # user-defined `rmatvec` functions support batching.
            return np.stack(
                [self._rmatvec(X[..., :, i]) for i in range(X.shape[-1])], axis=-1
            )
        else:
            return self.H._matmat(X)

    def __call__(self, x):
        """Apply this linear operator."""
        return self @ x

    def __mul__(self, x):
        """Multiplication."""
        return self.dot(x)

    def __truediv__(self, other):
        """Scalar Division."""
        if not np.isscalar(other):
            raise ValueError("Can only divide a linear operator by a scalar.")

        return _ScaledLinearOperator(self, 1.0 / other)

    def dot(self, x):
        """Multi-purpose multiplication method."""
        if isinstance(x, LinearOperator):
            return _ProductLinearOperator(self, x)
        elif np.isscalar(x):
            return _ScaledLinearOperator(self, x)
        else:
            if not issparse(x):
                # scipy.sparse arrays shouldn't be converted to numpy arrays
                x = np.asarray(x)

            N = self.shape[-1]

            # treat 1-D input as a vector and >1-D input as a matrix, if the shape fits
            vector = x.shape == (N,)
            matrix = x.ndim >= 2 and x.shape[-2] == N

            if not (vector or matrix):
                msg = (
                    f"Dimension mismatch: array input `x` must have shape `({N},)` "
                    f"or a shape ending in `({N}, K)` for some integer `K`. "
                    f"Given shape: {x.shape}"
                )
                raise ValueError(msg)

            if vector:
                return self.matvec(x)
            elif matrix:
                return self.matmat(x)

    def __matmul__(self, other):
        """Matrix Multiplication."""
        if np.isscalar(other):
            raise ValueError("Scalar operands are not allowed, use '*' instead")
        return self.__mul__(other)

    def __rmatmul__(self, other):
        """Matrix Multiplication from the right."""
        if np.isscalar(other):
            raise ValueError("Scalar operands are not allowed, use '*' instead")
        return self.__rmul__(other)

    def __rmul__(self, x):
        """Multiplication from the right."""
        return self.rdot(x)

    def rdot(self, x):
        """Multi-purpose multiplication method from the right."""
        if isinstance(x, LinearOperator):
            return _ProductLinearOperator(x, self)
        elif np.isscalar(x):
            return _ScaledLinearOperator(self, x)
        else:
            if not issparse(x):
                # scipy.sparse arrays shouldn't be converted to numpy arrays
                x = np.asarray(x)

            M = self.shape[-2]

            # treat 1-D input as a vector and >1-D input as a matrix, if the shape fits
            vector = x.shape == (M,)
            matrix = x.ndim >= 2 and x.shape[-1] == M

            if not (vector or matrix):
                msg = (
                    f"Dimension mismatch: `x` must have shape `({M},)` "
                    f"or a shape ending in `(K, {M})` for some integer `K`. "
                    f"Given shape: {x.shape}."
                )
                raise ValueError(msg)

            # We use transpose instead of rmatvec/rmatmat to avoid
            # unnecessary complex conjugation if possible.
            # scipy/scipy#24157
            def mT(x):
                match x.ndim:
                    case 0 | 1:
                        return x
                    case 2:
                        return x.T
                    case _:
                        return np.moveaxis(x, -2, -1)
            if vector:
                return self.T.matvec(mT(x))
            elif matrix:
                return mT(self.T.matmat(mT(x)))

    def __pow__(self, p):
        if np.isscalar(p):
            return _PowerLinearOperator(self, p)
        else:
            return NotImplemented

    def __add__(self, x):
        """Linear operator addition."""
        if isinstance(x, LinearOperator):
            return _SumLinearOperator(self, x)
        else:
            return NotImplemented

    def __neg__(self):
        return _ScaledLinearOperator(self, -1)

    def __sub__(self, x):
        return self.__add__(-x)

    def __repr__(self):
        if self.dtype is None:
            dt = "unspecified dtype"
        else:
            dt = "dtype=" + str(self.dtype)

        shape = "x".join(str(dim) for dim in self.shape)
        return f"<{shape} {self.__class__.__name__} with {dt}>"

    def adjoint(self):
        """Hermitian adjoint."""
        return self._adjoint()

    @property
    def H(self):
        """Hermitian adjoint."""
        return self.adjoint()

    def transpose(self):
        """Transpose."""
        return self._transpose()

    @property
    def T(self):
        """Transpose."""
        return self.transpose()

    def _adjoint(self):
        """Default implementation of `_adjoint`. Defers to adjoint functions, e.g. `_rmatvec` for `_matvec`."""
        return _AdjointLinearOperator(self)

    def _transpose(self):
        """Default implementation of `_transpose`. For `_matvec`, defers to `_rmatvec` + `np.conj`."""
        return _TransposedLinearOperator(self)


class _CustomLinearOperator(LinearOperator):
    """Linear operator defined in terms of user-specified operations."""

    def __init__(
        self,
        shape,
        matvec,
        rmatvec=None,
        matmat=None,
        dtype=None,
        rmatmat=None,
    ):
        super().__init__(dtype, shape)

        self.args = ()

        self.__matvec_impl = matvec
        self.__rmatvec_impl = rmatvec
        self.__rmatmat_impl = rmatmat
        self.__matmat_impl = matmat

        self._init_dtype()

    def _matmat(self, X):
        if self.__matmat_impl is not None:
            return self.__matmat_impl(X)
        else:
            return super()._matmat(X)

    def _matvec(self, x):
        return self.__matvec_impl(x)

    def _rmatvec(self, x):
        func = self.__rmatvec_impl
        if func is None:
            raise NotImplementedError("rmatvec is not defined")
        return self.__rmatvec_impl(x)

    def _rmatmat(self, X):
        if self.__rmatmat_impl is not None:
            return self.__rmatmat_impl(X)
        else:
            return super()._rmatmat(X)

    def _adjoint(self):
        return _CustomLinearOperator(
            shape=(*self.shape[:-2], self.shape[-1], self.shape[-2]),
            matvec=self.__rmatvec_impl,
            rmatvec=self.__matvec_impl,
            matmat=self.__rmatmat_impl,
            rmatmat=self.__matmat_impl,
            dtype=self.dtype,
        )


class _AdjointLinearOperator(LinearOperator):
    """Adjoint of arbitrary Linear Operator"""

    def __init__(self, A):
        shape = (*A.shape[:-2], A.shape[-1], A.shape[-2])
        super().__init__(A.dtype, shape)
        self.A = A
        self.args = (A,)

    def _matvec(self, x):
        return self.A._rmatvec(x)

    def _rmatvec(self, x):
        return self.A._matvec(x)

    def _matmat(self, x):
        return self.A._rmatmat(x)

    def _rmatmat(self, x):
        return self.A._matmat(x)


class _TransposedLinearOperator(LinearOperator):
    """Transposition of arbitrary Linear Operator"""

    def __init__(self, A):
        shape = (*A.shape[:-2], A.shape[-1], A.shape[-2])
        super().__init__(A.dtype, shape)
        self.A = A
        self.args = (A,)

    def _matvec(self, x):
        return _conj(self.A._rmatvec(_conj(x)))

    def _rmatvec(self, x):
        return _conj(self.A._matvec(_conj(x)))

    def _matmat(self, x):
        return _conj(self.A._rmatmat(_conj(x)))

    def _rmatmat(self, x):
        return _conj(self.A._matmat(_conj(x)))


def _get_dtype(operators, dtypes=()):
    """Returns the promoted dtype from input dtypes and operators."""
    dtypes = [*dtypes, *(obj.dtype for obj in operators if obj is not None and hasattr(obj, "dtype"))]
    return np.result_type(*dtypes)


class _SumLinearOperator(LinearOperator):
    """Representing ``A + B``"""

    def __init__(self, A, B):
        if not isinstance(A, LinearOperator) or not isinstance(B, LinearOperator):
            raise ValueError("both operands have to be a LinearOperator")  # noqa: TRY004 - as SciPy
        *A_broadcast_dims, A_M, A_N = A.shape
        *B_broadcast_dims, B_M, B_N = B.shape
        if (A_M, A_N) != (B_M, B_N):
            raise ValueError(f"cannot add {A} and {B}: shape mismatch")
        broadcasted_dims = np.broadcast_shapes(A_broadcast_dims, B_broadcast_dims)
        self.args = (A, B)
        super().__init__(_get_dtype([A, B]), (*broadcasted_dims, A_M, A_N))

    def _matvec(self, x):
        return self.args[0].matvec(x) + self.args[1].matvec(x)

    def _rmatvec(self, x):
        return self.args[0].rmatvec(x) + self.args[1].rmatvec(x)

    def _rmatmat(self, x):
        return self.args[0].rmatmat(x) + self.args[1].rmatmat(x)

    def _matmat(self, x):
        return self.args[0].matmat(x) + self.args[1].matmat(x)

    def _adjoint(self):
        A, B = self.args
        return A.H + B.H


class _ProductLinearOperator(LinearOperator):
    """Representing ``A @ B``"""

    def __init__(self, A, B):
        if not isinstance(A, LinearOperator) or not isinstance(B, LinearOperator):
            raise ValueError("both operands have to be a LinearOperator")  # noqa: TRY004 - as SciPy
        *A_broadcast_dims, A_M, A_N = A.shape
        *B_broadcast_dims, B_M, B_N = B.shape
        if A_N != B_M:
            raise ValueError(f"cannot multiply {A} and {B}: shape mismatch")
        broadcasted_dims = np.broadcast_shapes(A_broadcast_dims, B_broadcast_dims)
        super().__init__(_get_dtype([A, B]), (*broadcasted_dims, A_M, B_N))
        self.args = (A, B)

    def _matvec(self, x):
        return self.args[0].matvec(self.args[1].matvec(x))

    def _rmatvec(self, x):
        return self.args[1].rmatvec(self.args[0].rmatvec(x))

    def _rmatmat(self, x):
        return self.args[1].rmatmat(self.args[0].rmatmat(x))

    def _matmat(self, x):
        return self.args[0].matmat(self.args[1].matmat(x))

    def _adjoint(self):
        A, B = self.args
        return B.H @ A.H


class _ScaledLinearOperator(LinearOperator):
    """Representing ``alpha * A``"""

    def __init__(self, A, alpha):
        if not isinstance(A, LinearOperator):
            raise ValueError("LinearOperator expected as A")  # noqa: TRY004 - as SciPy
        if not np.isscalar(alpha):
            raise ValueError("scalar expected as alpha")
        if isinstance(A, _ScaledLinearOperator):
            A, alpha_original = A.args
            # Avoid in-place multiplication so that we don't accidentally mutate
            # the original prefactor.
            alpha = alpha * alpha_original

        dtype = _get_dtype([A], [alpha])
        super().__init__(dtype, A.shape)
        self.args = (A, alpha)
        # Note: args[1] is alpha (a scalar), so use `*` below, not `@`

    def _matvec(self, x):
        return self.args[1] * self.args[0].matvec(x)

    def _rmatvec(self, x):
        return self.args[1].conjugate() * self.args[0].rmatvec(x)

    def _rmatmat(self, x):
        return self.args[1].conjugate() * self.args[0].rmatmat(x)

    def _matmat(self, x):
        return self.args[1] * self.args[0].matmat(x)

    def _adjoint(self):
        A, alpha = self.args
        return A.H * alpha.conjugate()


class _PowerLinearOperator(LinearOperator):
    """Representing ``A ** p``"""

    def __init__(self, A, p):
        if not isinstance(A, LinearOperator):
            raise ValueError("LinearOperator expected as A")  # noqa: TRY004 - as SciPy
        if A.shape[-2] != A.shape[-1]:
            msg = f"square core-dimensions of LinearOperator expected, got {A!r}"
            raise ValueError(msg)
        if not isintlike(p) or p < 0:
            raise ValueError("non-negative integer expected as p")

        super().__init__(_get_dtype([A]), A.shape)
        self.args = (A, p)

    def _power(self, fun, x):
        res = x.copy()
        for i in range(self.args[1]):
            res = fun(res)
        return res

    def _matvec(self, x):
        return self._power(self.args[0].matvec, x)

    def _rmatvec(self, x):
        return self._power(self.args[0].rmatvec, x)

    def _rmatmat(self, x):
        return self._power(self.args[0].rmatmat, x)

    def _matmat(self, x):
        return self._power(self.args[0].matmat, x)

    def _adjoint(self):
        A, p = self.args
        return A.H**p


class MatrixLinearOperator(LinearOperator):
    """Operator defined by a matrix `A` which implements ``@``."""

    def __init__(self, A):
        super().__init__(A.dtype, A.shape)
        self.A = A
        self.__adj = None
        self.args = (A,)

    def _matmat(self, X):
        return self.A @ X

    def _adjoint(self):
        if self.__adj is None:
            self.__adj = _AdjointMatrixOperator(self.A)
        return self.__adj


class _AdjointMatrixOperator(MatrixLinearOperator):
    """Representing ``A.H``, for `MatrixLinearOperator` `A`."""

    def __init__(self, A):
        if A.ndim > 2:
            if issparse(A):
                A_T = swapaxes(A, -1, -2)
            else:
                A_T = A.mT
        else:
            A_T = A.T
        super().__init__(A_T.conj())
        self.args = (A,)  # override to ensure `self.args[0]` is accurate

    def _adjoint(self):
        return MatrixLinearOperator(self.args[0])


class IdentityOperator(LinearOperator):
    def __init__(self, shape, dtype=None):
        super().__init__(dtype, shape)

    def _matvec(self, x):
        return x

    def _rmatvec(self, x):
        return x

    def _rmatmat(self, x):
        return x

    def _matmat(self, x):
        return x

    def _adjoint(self):
        return self


def _native(op):
    """What the core takes for ``op``: the arrays of a sparse matrix, a dense matrix, ``None`` for the identity of a
    preconditioner, or the operator itself.
    """
    if type(op) is MatrixLinearOperator:
        A = op.A
        if A.ndim == 2 and issparse(A):
            if A.format not in ("csr", "csc"):
                A = A.tocsr()
            csc = A.format == "csc"
            shape = (A.shape[1], A.shape[0]) if csc else A.shape
            return (shape, (1, 1), A.indptr, A.indices, A.data), csc
        if type(A) is np.ndarray and A.ndim == 2:
            return A
    return op


def aslinearoperator(A):
    """Return `A` as a `LinearOperator`."""
    if isinstance(A, LinearOperator):
        return A

    if issparse(A):
        return MatrixLinearOperator(A)

    # A NumPy array counts as one of numers.
    if isinstance(A, np.ndarray) or (hasattr(A, "__array__") and not hasattr(A, "matvec")):
        return MatrixLinearOperator(np.atleast_2d(np.asarray(A)))

    if hasattr(A, "shape") and hasattr(A, "matvec"):
        rmatvec = None
        rmatmat = None
        dtype = None

        if hasattr(A, "rmatvec"):
            rmatvec = A.rmatvec
        if hasattr(A, "rmatmat"):
            rmatmat = A.rmatmat
        if hasattr(A, "dtype"):
            dtype = A.dtype
        return LinearOperator(
            A.shape, A.matvec, rmatvec=rmatvec, rmatmat=rmatmat, dtype=dtype
        )

    raise TypeError("type not understood")

