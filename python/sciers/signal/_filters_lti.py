"""Linear systems: transfer functions, zeros-poles-gain and state space, their conversions and responses.

The classes and the functions on them follow ``scipy/signal/_ltisys.py`` and ``_lti_conversion.py``; the computations are
in the core.
"""

import copy as _copy
import warnings as _warnings
from types import GenericAlias as _GenericAlias

import numers as _nm

from .._sciers import _signal
from ..interpolate import make_interp_spline as _make_interp_spline
from ._filters_common import atleast_1d as _atleast_1d
from ._filters_design import _real, freqs, freqs_zpk, freqz, freqz_zpk, normalize, tf2zpk, zpk2tf

__all__ = ["StateSpace", "TransferFunction", "ZerosPolesGain", "abcd_normalize", "bode", "cont2discrete", "dbode",
           "dfreqresp", "dimpulse", "dlsim", "dlti", "dstep", "freqresp", "impulse", "lsim", "lti", "place_poles",
           "ss2tf", "ss2zpk", "step", "tf2ss", "zpk2ss"]


def _matrix(m):
    return None if m is None else _nm.asarray(m)


# Conversions.


def abcd_normalize(A=None, B=None, C=None, D=None):
    """The four matrices of a system with shapes that fit, zeros standing in for those left out."""
    return _signal.abcd_normalize(*map(_matrix, (A, B, C, D)))


def tf2ss(num, den):
    """The state space form of a transfer function."""
    num, den = normalize(num, den)
    return _signal.tf2ss(num, den)


def ss2tf(A, B, C, D, input=0):
    """The transfer function from one input of a system in state space."""
    return _signal.ss2tf(*abcd_normalize(A, B, C, D), int(input))


def zpk2ss(z, p, k):
    """The state space form of zeros, poles and gain."""
    return tf2ss(*zpk2tf(z, p, k))


def ss2zpk(A, B, C, D, input=0):
    """Zeros, poles and gain from one input of a system in state space."""
    return tf2zpk(*ss2tf(A, B, C, D, input=input))


_GBT = {"bilinear": 0.5, "tustin": 0.5, "euler": 0.0, "forward_diff": 0.0, "backward_diff": 1.0}


def cont2discrete(system, dt, method="zoh", alpha=None):
    """A continuous system sampled every ``dt``, in the form it was given in, and ``dt``."""
    if hasattr(system, "to_discrete") and callable(system.to_discrete):
        return system.to_discrete(dt=dt, method=method, alpha=alpha)
    if len(system) in (2, 3):
        back = ss2tf if len(system) == 2 else ss2zpk
        forth = tf2ss if len(system) == 2 else zpk2ss
        return back(*cont2discrete(forth(*system), dt, method=method, alpha=alpha)[:-1]) + (dt,)
    if len(system) != 4:
        raise ValueError("First argument must either be a tuple of 2 (tf), 3 (zpk), or 4 (ss) arrays.")
    if method == "gbt":
        if alpha is None:
            raise ValueError("Alpha parameter must be specified for the generalized bilinear transform (gbt) method")
    elif method in _GBT:
        method, alpha = "gbt", _GBT[method]
    elif method in ("zoh", "foh", "impulse"):
        alpha = 0.0
    else:
        raise ValueError(f"Unknown transformation method '{method}'")
    return (*_signal.cont2discrete(*map(_nm.asarray, system), float(dt), method, float(alpha)), dt)


# Systems.


class LinearTimeInvariant:
    """What the representations of a system have in common."""

    __class_getitem__ = classmethod(_GenericAlias)

    def __new__(cls, *system, **kwargs):
        if cls is LinearTimeInvariant:
            raise NotImplementedError("The LinearTimeInvariant class is not meant to be used directly, use `lti` or "
                                      "`dlti` instead.")
        return super().__new__(cls)

    def __init__(self):
        super().__init__()
        self.inputs = None
        self.outputs = None
        self._dt = None

    @property
    def dt(self):
        """The sampling time, ``None`` of a continuous system."""
        return self._dt

    @property
    def _dt_dict(self):
        return {} if self.dt is None else {"dt": self.dt}

    @property
    def zeros(self):
        """The zeros of the system."""
        return self.to_zpk().zeros

    @property
    def poles(self):
        """The poles of the system."""
        return self.to_zpk().poles

    def _as_ss(self):
        return self if isinstance(self, StateSpace) else self.to_ss()

    def _as_zpk(self):
        return self if isinstance(self, ZerosPolesGain) else self.to_zpk()

    def _as_tf(self):
        return self if isinstance(self, TransferFunction) else self.to_tf()


class lti(LinearTimeInvariant):
    """A continuous system from a transfer function (2 arguments), zeros, poles and gain (3) or state space (4)."""

    def __new__(cls, *system):
        if cls is lti:
            forms = {2: TransferFunctionContinuous, 3: ZerosPolesGainContinuous, 4: StateSpaceContinuous}
            if len(system) not in forms:
                raise ValueError("`system` needs to be an instance of `lti` or have 2, 3 or 4 arguments.")
            form = forms[len(system)]
            return form.__new__(form, *system)
        return super().__new__(cls)

    def __init__(self, *system):
        super().__init__(*system)

    def impulse(self, X0=None, T=None, N=None):
        """See :func:`impulse`."""
        return impulse(self, X0=X0, T=T, N=N)

    def step(self, X0=None, T=None, N=None):
        """See :func:`step`."""
        return step(self, X0=X0, T=T, N=N)

    def output(self, U, T, X0=None):
        """See :func:`lsim`."""
        return lsim(self, U, T, X0=X0)

    def bode(self, w=None, n=100):
        """See :func:`bode`."""
        return bode(self, w=w, n=n)

    def freqresp(self, w=None, n=10000):
        """See :func:`freqresp`."""
        return freqresp(self, w=w, n=n)

    def to_discrete(self, dt, method="zoh", alpha=None):
        """The system sampled every ``dt``."""
        raise NotImplementedError("to_discrete is not implemented for this system class.")


class dlti(LinearTimeInvariant):
    """A discrete system, with the sampling time ``dt``, ``True`` if unspecified."""

    def __new__(cls, *system, dt=None):
        if cls is dlti:
            forms = {2: TransferFunctionDiscrete, 3: ZerosPolesGainDiscrete, 4: StateSpaceDiscrete}
            if len(system) not in forms:
                raise ValueError("`system` needs to be an instance of `dlti` or have 2, 3 or 4 arguments.")
            form = forms[len(system)]
            return form.__new__(form, *system, dt=dt)
        return super().__new__(cls)

    def __init__(self, *system, **kwargs):
        dt = kwargs.pop("dt", True)
        super().__init__(*system, **kwargs)
        self.dt = dt

    @property
    def dt(self):
        """The sampling time."""
        return self._dt

    @dt.setter
    def dt(self, dt):
        self._dt = dt

    def impulse(self, x0=None, t=None, n=None):
        """See :func:`dimpulse`."""
        return dimpulse(self, x0=x0, t=t, n=n)

    def step(self, x0=None, t=None, n=None):
        """See :func:`dstep`."""
        return dstep(self, x0=x0, t=t, n=n)

    def output(self, u, t, x0=None):
        """See :func:`dlsim`."""
        return dlsim(self, u, t, x0=x0)

    def bode(self, w=None, n=100):
        """See :func:`dbode`."""
        return dbode(self, w=w, n=n)

    def freqresp(self, w=None, n=10000, whole=False):
        """See :func:`dfreqresp`."""
        return dfreqresp(self, w=w, n=n, whole=whole)


class TransferFunction(LinearTimeInvariant):
    """A system as the numerator and denominator of its transfer function."""

    def __new__(cls, *system, dt=None):
        if len(system) == 1 and isinstance(system[0], LinearTimeInvariant):
            return system[0].to_tf()
        if cls is TransferFunction:
            if dt is None:
                return TransferFunctionContinuous.__new__(TransferFunctionContinuous, *system)
            return TransferFunctionDiscrete.__new__(TransferFunctionDiscrete, *system, dt=dt)
        return super().__new__(cls)

    def __init__(self, *system, **kwargs):
        if isinstance(system[0], LinearTimeInvariant):
            return
        super().__init__(**kwargs)
        self.num, self.den = normalize(*system)

    def __repr__(self):
        return f"{type(self).__name__}(\n{self.num!r},\n{self.den!r},\ndt: {self.dt!r}\n)"

    @property
    def num(self):
        """The numerator."""
        return self._num

    @num.setter
    def num(self, num):
        self._num = _atleast_1d(num)
        self.outputs, self.inputs = self._num.shape if self._num.ndim > 1 else (1, 1)

    @property
    def den(self):
        """The denominator."""
        return self._den

    @den.setter
    def den(self, den):
        self._den = _atleast_1d(den)

    def to_tf(self):
        """A copy."""
        return _copy.deepcopy(self)

    def to_zpk(self):
        """The system as zeros, poles and gain."""
        return ZerosPolesGain(*tf2zpk(self.num, self.den), **self._dt_dict)

    def to_ss(self):
        """The system in state space."""
        return StateSpace(*tf2ss(self.num, self.den), **self._dt_dict)

    @staticmethod
    def _z_to_zinv(num, den):
        diff = len(num) - len(den)
        if diff > 0:
            den = _nm.hstack((_nm.zeros(diff), den))
        elif diff < 0:
            num = _nm.hstack((_nm.zeros(-diff), num))
        return num, den

    @staticmethod
    def _zinv_to_z(num, den):
        diff = len(num) - len(den)
        if diff > 0:
            den = _nm.hstack((den, _nm.zeros(diff)))
        elif diff < 0:
            num = _nm.hstack((num, _nm.zeros(-diff)))
        return num, den


class TransferFunctionContinuous(TransferFunction, lti):
    """A continuous transfer function."""

    def to_discrete(self, dt, method="zoh", alpha=None):
        """The system sampled every ``dt``."""
        sampled = cont2discrete((self.num, self.den), dt, method=method, alpha=alpha)
        return TransferFunction(*sampled[:-1], dt=dt)


class TransferFunctionDiscrete(TransferFunction, dlti):
    """A discrete transfer function."""


class ZerosPolesGain(LinearTimeInvariant):
    """A system as its zeros, poles and gain."""

    def __new__(cls, *system, dt=None):
        if len(system) == 1 and isinstance(system[0], LinearTimeInvariant):
            return system[0].to_zpk()
        if cls is ZerosPolesGain:
            if dt is None:
                return ZerosPolesGainContinuous.__new__(ZerosPolesGainContinuous, *system)
            return ZerosPolesGainDiscrete.__new__(ZerosPolesGainDiscrete, *system, dt=dt)
        return super().__new__(cls)

    def __init__(self, *system, **kwargs):
        if isinstance(system[0], LinearTimeInvariant):
            return
        super().__init__(**kwargs)
        self.zeros, self.poles, self.gain = system

    def __repr__(self):
        return f"{type(self).__name__}(\n{self.zeros!r},\n{self.poles!r},\n{self.gain!r},\ndt: {self.dt!r}\n)"

    @property
    def zeros(self):
        """The zeros."""
        return self._zeros

    @zeros.setter
    def zeros(self, zeros):
        self._zeros = _atleast_1d(zeros)
        self.outputs, self.inputs = self._zeros.shape if self._zeros.ndim > 1 else (1, 1)

    @property
    def poles(self):
        """The poles."""
        return self._poles

    @poles.setter
    def poles(self, poles):
        self._poles = _atleast_1d(poles)

    @property
    def gain(self):
        """The gain."""
        return self._gain

    @gain.setter
    def gain(self, gain):
        self._gain = gain

    def to_tf(self):
        """The system as a transfer function."""
        return TransferFunction(*zpk2tf(self.zeros, self.poles, self.gain), **self._dt_dict)

    def to_zpk(self):
        """A copy."""
        return _copy.deepcopy(self)

    def to_ss(self):
        """The system in state space."""
        return StateSpace(*zpk2ss(self.zeros, self.poles, self.gain), **self._dt_dict)


class ZerosPolesGainContinuous(ZerosPolesGain, lti):
    """Continuous zeros, poles and gain."""

    def to_discrete(self, dt, method="zoh", alpha=None):
        """The system sampled every ``dt``."""
        sampled = cont2discrete((self.zeros, self.poles, self.gain), dt, method=method, alpha=alpha)
        return ZerosPolesGain(*sampled[:-1], dt=dt)


class ZerosPolesGainDiscrete(ZerosPolesGain, dlti):
    """Discrete zeros, poles and gain."""


def _operand(other):
    """Whether ``other`` may be combined with a system in state space."""
    return isinstance(other, (StateSpace, float, complex, int)) or hasattr(other, "__array__")


class StateSpace(LinearTimeInvariant):
    """A system as ``x' = A x + B u``, ``y = C x + D u``, with ``x[k + 1]`` on the left if discrete."""

    __array_priority__ = 100.0
    __array_ufunc__ = None

    def __new__(cls, *system, dt=None):
        if len(system) == 1 and isinstance(system[0], LinearTimeInvariant):
            return system[0].to_ss()
        if cls is StateSpace:
            if dt is None:
                return StateSpaceContinuous.__new__(StateSpaceContinuous, *system)
            return StateSpaceDiscrete.__new__(StateSpaceDiscrete, *system, dt=dt)
        return super().__new__(cls)

    def __init__(self, *system, **kwargs):
        if isinstance(system[0], LinearTimeInvariant):
            return
        super().__init__(**kwargs)
        self.A, self.B, self.C, self.D = abcd_normalize(*system)

    def __repr__(self):
        return f"{type(self).__name__}(\n{self.A!r},\n{self.B!r},\n{self.C!r},\n{self.D!r},\ndt: {self.dt!r}\n)"

    def _combined(self, a, b, c, d):
        dtype = _nm.result_type(a.dtype, b.dtype, c.dtype, d.dtype)
        return StateSpace(*(_nm.asarray(m, dtype=dtype) for m in (a, b, c, d)), **self._dt_dict)

    def __mul__(self, other):
        if not _operand(other):
            return NotImplemented
        if not isinstance(other, StateSpace):
            return self._combined(self.A, _nm.dot(self.B, other), self.C, _nm.dot(self.D, other))
        if type(other) is not type(self):
            return NotImplemented
        if self.dt != other.dt:
            raise TypeError("Cannot multiply systems with different `dt`.")
        n1, n2 = self.A.shape[0], other.A.shape[0]
        a = _nm.vstack((_nm.hstack((self.A, _nm.dot(self.B, other.C))), _nm.hstack((_nm.zeros((n2, n1)), other.A))))
        b = _nm.vstack((_nm.dot(self.B, other.D), other.B))
        c = _nm.hstack((self.C, _nm.dot(self.D, other.C)))
        return self._combined(a, b, c, _nm.dot(self.D, other.D))

    def __rmul__(self, other):
        if not _operand(other) or isinstance(other, StateSpace):
            return NotImplemented
        return self._combined(self.A, self.B, _nm.dot(other, self.C), _nm.dot(other, self.D))

    def __neg__(self):
        return StateSpace(self.A, self.B, -self.C, -self.D, **self._dt_dict)

    def __add__(self, other):
        if not _operand(other):
            return NotImplemented
        if not isinstance(other, StateSpace):
            other = _nm.atleast_2d(other)
            if self.D.shape != other.shape:
                raise ValueError(f"Cannot add systems with incompatible dimensions ({self.D.shape} and {other.shape})")
            return self._combined(self.A, self.B, self.C, self.D + other)
        if type(other) is not type(self):
            raise TypeError(f"Cannot add {type(self)} and {type(other)}")
        if self.dt != other.dt:
            raise TypeError("Cannot add systems with different `dt`.")
        n1, n2 = self.A.shape[0], other.A.shape[0]
        a = _nm.vstack((_nm.hstack((self.A, _nm.zeros((n1, n2)))), _nm.hstack((_nm.zeros((n2, n1)), other.A))))
        return self._combined(a, _nm.vstack((self.B, other.B)), _nm.hstack((self.C, other.C)), self.D + other.D)

    def __sub__(self, other):
        return self.__add__(-other) if _operand(other) else NotImplemented

    def __radd__(self, other):
        return self.__add__(other) if _operand(other) else NotImplemented

    def __rsub__(self, other):
        return (-self).__add__(other) if _operand(other) else NotImplemented

    def __truediv__(self, other):
        if not _operand(other) or isinstance(other, StateSpace):
            return NotImplemented
        if getattr(other, "ndim", 0) > 0:
            raise ValueError("Cannot divide StateSpace by non-scalar numpy arrays")
        return self.__mul__(1 / other)

    @property
    def A(self):
        """The state matrix."""
        return self._A

    @A.setter
    def A(self, A):
        self._A = _nm.atleast_2d(A) if A is not None else None

    @property
    def B(self):
        """The input matrix."""
        return self._B

    @B.setter
    def B(self, B):
        self._B = _nm.atleast_2d(B) if B is not None else None
        self.inputs = self.B.shape[-1]

    @property
    def C(self):
        """The output matrix."""
        return self._C

    @C.setter
    def C(self, C):
        self._C = _nm.atleast_2d(C) if C is not None else None
        self.outputs = self.C.shape[0]

    @property
    def D(self):
        """The feedthrough matrix."""
        return self._D

    @D.setter
    def D(self, D):
        self._D = _nm.atleast_2d(D) if D is not None else None

    def to_tf(self, **kwargs):
        """The system as a transfer function."""
        return TransferFunction(*ss2tf(self.A, self.B, self.C, self.D, **kwargs), **self._dt_dict)

    def to_zpk(self, **kwargs):
        """The system as zeros, poles and gain."""
        return ZerosPolesGain(*ss2zpk(self.A, self.B, self.C, self.D, **kwargs), **self._dt_dict)

    def to_ss(self):
        """A copy."""
        return _copy.deepcopy(self)


class StateSpaceContinuous(StateSpace, lti):
    """A continuous system in state space."""

    def to_discrete(self, dt, method="zoh", alpha=None):
        """The system sampled every ``dt``."""
        sampled = cont2discrete((self.A, self.B, self.C, self.D), dt, method=method, alpha=alpha)
        return StateSpace(*sampled[:-1], dt=dt)


class StateSpaceDiscrete(StateSpace, dlti):
    """A discrete system in state space."""


# Responses of continuous systems.


def _continuous(system, name):
    if isinstance(system, lti):
        return system
    if isinstance(system, dlti):
        raise AttributeError(f"{name} can only be used with continuous-time systems.")  # noqa: TRY004, as SciPy
    return lti(*system)


def lsim(system, U, T, X0=None, interp=True):
    """The times, the output and the state of a continuous system with the input ``U`` at the times ``T``."""
    sys = _continuous(system, "lsim")._as_ss()
    T = _atleast_1d(T)
    no_input = U is None or (isinstance(U, (int, float)) and U == 0.0) or not _nm.any(U)
    u = None if no_input else _atleast_1d(U)
    X0 = None if X0 is None else _nm.asarray(X0)
    y, x = _signal.lsim(sys.A, sys.B, sys.C, sys.D, u, T, X0, bool(interp))
    return T, _nm.squeeze(y), _nm.squeeze(x)


def _response_times(A, n):
    r = _nm.min(_nm.abs(_nm.linalg.eigvals(A).real))
    return _nm.linspace(0.0, 7 / (1.0 if r == 0.0 else float(r)), n)


def impulse(system, X0=None, T=None, N=None):
    """The times and the impulse response of a continuous system."""
    sys = _continuous(system, "impulse")._as_ss()
    X = _nm.squeeze(sys.B) if X0 is None else _nm.squeeze(sys.B + _nm.asarray(X0))
    T = _response_times(sys.A, 100 if N is None else N) if T is None else _nm.asarray(T)
    _, h, _ = lsim(sys, 0.0, T, X, interp=False)
    return T, h


def step(system, X0=None, T=None, N=None):
    """The times and the step response of a continuous system."""
    sys = _continuous(system, "step")._as_ss()
    T = _response_times(sys.A, 100 if N is None else N) if T is None else _nm.asarray(T)
    T, y, _ = lsim(sys, _nm.ones(T.shape, sys.A.dtype), T, X0=X0, interp=False)
    return T, y


def bode(system, w=None, n=100):
    """The frequencies, the magnitude in dB and the phase in degrees of a continuous system."""
    w, y = freqresp(system, w=w, n=n)
    mag = 20.0 * _nm.log10(_nm.abs(y))
    phase = _nm.unwrap(_nm.arctan2(y.imag, y.real)) * 180.0 / _nm.pi
    return w, mag, phase


def freqresp(system, w=None, n=10000):
    """The frequencies and the frequency response of a continuous system."""
    if isinstance(system, lti) and isinstance(system, (TransferFunction, ZerosPolesGain)):
        sys = system
    else:
        sys = _continuous(system, "freqresp")._as_zpk()
    if sys.inputs != 1 or sys.outputs != 1:
        raise ValueError("freqresp() requires a SISO (single input, single output) system.")
    worN = n if w is None else w
    if isinstance(sys, TransferFunction):
        return freqs(sys.num.ravel(), sys.den, worN=worN)
    return freqs_zpk(sys.zeros, sys.poles, sys.gain, worN=worN)


# Responses of discrete systems.


def _discrete(system, name):
    if isinstance(system, dlti):
        return system
    if isinstance(system, lti):
        raise AttributeError(f"{name} can only be used with discrete-time dlti systems.")  # noqa: TRY004, as SciPy
    return dlti(*system[:-1], dt=system[-1])


def dlsim(system, u, t=None, x0=None):
    """The times, the output and, of a system in state space, the state of a discrete system with the input ``u``."""
    system = _discrete(system, "dlsim")
    is_ss_input = isinstance(system, StateSpace)
    system = system._as_ss()
    u = _atleast_1d(u)
    if u.ndim == 1:
        u = u.reshape(-1, 1)
    if t is None:
        samples = len(u)
        stoptime = (samples - 1) * system.dt
    else:
        stoptime = t[-1]
        samples = int(_nm.floor(stoptime / system.dt)) + 1
    tout = _nm.linspace(0.0, stoptime, num=samples)
    if t is not None:
        u = _make_interp_spline(t, u, k=1)(tout)
    y, x = _signal.dlsim(system.A, system.B, system.C, system.D, u, None if x0 is None else _nm.asarray(x0), samples)
    y, x = (v.astype(_nm.result_type(v.dtype, _nm.float64)) for v in (y, x))
    return (tout, y, x) if is_ss_input else (tout, y)


def _each_input(system, x0, t, n, name, held):
    system = _discrete(system, name)._as_ss()
    n = 100 if n is None else n
    t = _nm.linspace(0, n * system.dt, n, endpoint=False) if t is None else _nm.asarray(t)
    outputs, tout = [], None
    for i in range(system.inputs):
        u = _nm.zeros((t.shape[0], system.inputs))
        u[slice(None) if held else 0, i] = 1.0
        tout, y = dlsim(system, u, t=t, x0=x0)[:2]
        outputs.append(y)
    return tout, tuple(outputs)


def dimpulse(system, x0=None, t=None, n=None):
    """The times and the impulse responses, one for each input, of a discrete system."""
    return _each_input(system, x0, t, n, "dimpulse", held=False)


def dstep(system, x0=None, t=None, n=None):
    """The times and the step responses, one for each input, of a discrete system."""
    return _each_input(system, x0, t, n, "dstep", held=True)


def dfreqresp(system, w=None, n=10000, whole=False):
    """The frequencies and the frequency response of a discrete system."""
    if not isinstance(system, dlti):
        if isinstance(system, lti):
            raise AttributeError("dfreqresp can only be used with discrete-time systems.")  # noqa: TRY004, as SciPy
        system = dlti(*system[:-1], dt=system[-1])
    if isinstance(system, StateSpace):
        system = system._as_tf()
    if system.inputs != 1 or system.outputs != 1:
        raise ValueError("dfreqresp requires a SISO (single input, single output) system.")
    worN = n if w is None else w
    if isinstance(system, TransferFunction):
        num, den = TransferFunction._z_to_zinv(system.num.ravel(), system.den)
        return freqz(num, den, worN=worN, whole=whole)
    return freqz_zpk(system.zeros, system.poles, system.gain, worN=worN, whole=whole)


def dbode(system, w=None, n=100):
    """The frequencies, the magnitude in dB and the phase in degrees of a discrete system."""
    w, y = dfreqresp(system, w=w, n=n)
    dt = system.dt if isinstance(system, dlti) else system[-1]
    mag = 20.0 * _nm.log10(_nm.abs(y))
    phase = _nm.rad2deg(_nm.unwrap(_nm.angle(y)))
    return w / dt, mag, phase


# Pole placement.


class _Placement:
    """The result of :func:`place_poles`."""

    def __init__(self, **values):
        self.__dict__.update(values)


def place_poles(A, B, poles, method="YT", rtol=1e-3, maxiter=30):
    """The gain ``K`` for which ``A - B K`` has the poles ``poles``."""
    if method not in ("KNV0", "YT"):
        raise ValueError("The method keyword must be one of 'YT' or 'KNV0'")
    if maxiter < 1:
        raise ValueError("maxiter must be at least equal to 1")
    if rtol > 1:
        raise ValueError("rtol can not be greater than 1")
    gain, computed, requested, x, change, iterations, converged = _signal.place_poles(
        _nm.asarray(A), _nm.asarray(B), _nm.asarray(poles), method == "KNV0", float(rtol), int(maxiter))
    if not converged and rtol > 0:
        _warnings.warn(f"Convergence was not reached after maxiter iterations.\nYou asked for a tolerance of {rtol}, "
                       f"we got {change}.", stacklevel=2)
    return _Placement(gain_matrix=gain, computed_poles=_real(computed), requested_poles=_real(requested),
                      X=x if iterations is None else x.astype(_nm.complex128), rtol=change,
                      nb_iter=_nm.nan if iterations is None else iterations)
