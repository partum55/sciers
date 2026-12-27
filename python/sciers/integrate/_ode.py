"""``odeint``, ``ode`` and ``complex_ode`` of ``scipy.integrate`` on the Rust core."""

import re as _re
import types as _types
import warnings as _warnings

import numers as _nm

from .._sciers import _integrate_ode

__all__ = ["ODEintWarning", "complex_ode", "ode", "odeint"]


class ODEintWarning(Warning):
    """An integration by :func:`odeint` that failed."""


def _tolerance(tol, n):
    tol = _nm.asarray(1.49012e-8 if tol is None else tol, dtype=float)
    if tol.ndim > 1 or (tol.ndim == 1 and tol.size != n):
        raise ValueError("Tolerances must be an array of the same length as the number of equations or a scalar.")
    return tol.ravel().tolist()


def _limits(rtol, atol, first_step, max_step, min_step, max_steps, *orders):
    """The limits for the Rust core, and the highest orders. 0 stands for the default."""
    if max_steps < 0 or any(order < 0 for order in orders):
        max_step = -1  # which the core finds illegal
    return (rtol, atol, first_step, max_step or _nm.inf, min_step, max(max_steps, 0) or 500), [max(o, 0) for o in orders]


def _band(ml, mu):
    return None if ml is None and mu is None else (ml or 0, mu or 0)


_LSODA = {
    2: "Integration successful.",
    1: "Nothing was done; the integration time was 0.",
    -1: "Excess work done on this call (perhaps wrong Dfun type).",
    -2: "Excess accuracy requested (tolerances too small).",
    -3: "Illegal input detected (internal error).",
    -4: "Repeated error test failures (internal error).",
    -5: "Repeated convergence failures (perhaps bad Jacobian or tolerances).",
    -6: "Error weight became zero during problem.",
}
_VODE = {
    -1: "Excess work done on this call. (Perhaps wrong MF.)",
    -2: "Excess accuracy requested. (Tolerances too small.)",
    -3: "Illegal input detected. (See printed message.)",
    -4: "Repeated error test failures. (Check all input.)",
    -5: "Repeated convergence failures. (Perhaps bad Jacobian supplied or wrong choice of MF or "
    "tolerances.)",
    -6: "Error weight became zero during problem. (Solution component i vanished, and ATOL or "
    "ATOL(i) = 0.)",
}
_DOPRI = {
    1: "computation successful",
    2: "computation successful (interrupted by solout)",
    -1: "input is not consistent",
    -2: "larger nsteps is needed",
    -3: "step size becomes too small",
    -4: "problem is probably stiff (interrupted)",
}


def odeint(func, y0, t, args=(), Dfun=None, col_deriv=0, full_output=0, ml=None, mu=None, rtol=None, atol=None,
           tcrit=None, h0=0.0, hmax=0.0, hmin=0.0, ixpr=0, mxstep=0, mxhnil=0, mxordn=12, mxords=5, printmessg=0,
           tfirst=False):
    """The solution of ``dy/dt = func(y, t, *args)`` with ``y = y0`` at ``t[0]``, by LSODA, at each time in ``t``.

    The times grow or fall, and the solution at each is a row of the result. ``tfirst`` is for functions of ``t`` and
    ``y`` in this order. ``Dfun`` gives the Jacobian: ``d func[i] / d y[j]`` at ``[i, j]``, or at ``[j, i]`` with
    ``col_deriv``. With ``ml`` and ``mu``, the numbers of diagonals below and above the main one, it gives the
    diagonals only, with the element at ``[i - j + mu, j]``.

    The error of ``y`` in a step is to be at most ``rtol * abs(y) + atol``. ``h0``, ``hmax`` and ``hmin`` are the first,
    the longest and the shortest step, ``mxstep`` the most steps between two times, ``mxordn`` and ``mxords`` the
    highest orders for equations that are not stiff and for stiff ones; 0 means the default. No step goes past the
    times ``tcrit``. ``ixpr`` and ``mxhnil`` have no effect.

    ``full_output`` adds a dict of what the solver did up to each time. If the solver fails, there is a warning, and
    the rows after that are NaN.
    """
    if not isinstance(args, tuple):
        raise TypeError("Extra arguments must be in a tuple.")
    if mxordn < 0 or mxords < 0:
        raise ValueError(f"Incorrect value for {'mxordn' if mxordn < 0 else 'mxords'}.")
    y0, t = _nm.asarray(y0), _nm.asarray(t, dtype=float)
    if t.ndim > 1:
        raise ValueError("Output times t must be one-dimensional.")
    if y0.ndim > 1:
        raise ValueError("Initial condition y0 must be one-dimensional.")
    ml, mu = (None if b is None or b < 0 else b for b in (ml, mu))
    limits, orders = _limits(_tolerance(rtol, y0.size), _tolerance(atol, y0.size), h0, hmax, hmin, mxstep,
                             mxordn or 12, mxords or 5)
    critical = [] if tcrit is None else _nm.atleast_1d(_nm.asarray(tcrit, dtype=float)).tolist()
    y, info, code = _integrate_ode.odeint(func, y0, t.ravel().tolist(), args, Dfun if callable(Dfun) else None,
                                          _band(ml, mu), bool(col_deriv), bool(tfirst), critical, limits, *orders)
    if code < 0:
        _warnings.warn(f"{_LSODA[code]} Run with full_output = 1 to get quantitative information.", ODEintWarning,
                       stacklevel=2)
    elif printmessg:
        _warnings.warn(_LSODA[code], ODEintWarning, stacklevel=2)
    if not full_output:
        return y
    n, (lower, upper) = y0.size, _band(ml, mu) or (0, 0)
    # The sizes of ODEPACK's arrays, which this solver does not have.
    matrix = n * n if ml is None and mu is None else (2 * lower + upper + 1) * n
    info |= {"lenrw": max(20 + (orders[0] + 4) * n, 22 + (orders[1] + 4) * n + matrix), "leniw": 20 + n,
             "message": _LSODA[code]}
    return y, info


class _Integrator:
    """The base of the integrators of :class:`ode`."""

    success = 1
    istate = None
    supports_run_relax = supports_step = True
    supports_solout = False
    scalar = float

    def reset(self, n, has_jac):
        self.success = 1

    def ended(self, istate, bad):
        self.istate, self.success = istate, int(istate > 0)
        if bad:
            _warnings.warn(f"{type(self).__name__}: {self.messages[istate]}", stacklevel=4)


class _Multistep(_Integrator):
    """An integrator that goes on where it ended."""

    def reset(self, n, has_jac):
        super().reset(n, has_jac)
        self.solver = None

    @property
    def iwork(self):
        """The counts, where ODEPACK has them."""
        steps, calls, jacobians, order = self.solver.info
        return _nm.array([0] * 10 + [steps, calls, jacobians, order])

    def run(self, f, jac, y0, t0, t1, f_params, jac_params, stop="at"):
        if self.solver is None:
            self.solver = self.start(_nm.asarray(y0, dtype=self.scalar), float(t0), jac is not None)
        code = self.solver.integrate(f, tuple(f_params), None if jac is None else (jac, tuple(jac_params)),
                                     _band(self.ml, self.mu), float(t1), stop)
        self.ended(code, code < 0)
        return self.solver.y, self.solver.t

    def step(self, *args):
        return self.run(*args, stop="step")

    def run_relax(self, *args):
        return self.run(*args, stop="past")


class vode(_Multistep):
    messages = _VODE

    def __init__(self, method="adams", with_jacobian=False, rtol=1e-6, atol=1e-12, lband=None, uband=None, order=12,
                 nsteps=500, max_step=0.0, min_step=0.0, first_step=0.0):
        if _re.match(method, "adams", _re.IGNORECASE):
            self.bdf = False
        elif _re.match(method, "bdf", _re.IGNORECASE):
            self.bdf = True
        else:
            raise ValueError(f"Unknown integration method {method}")
        self.with_jacobian, self.rtol, self.atol, self.ml, self.mu = with_jacobian, rtol, atol, lband, uband
        self.order, self.nsteps = order, nsteps
        self.max_step, self.min_step, self.first_step = max_step, min_step, first_step

    def start(self, y, t, has_jac):
        band = _band(self.ml, self.mu)
        if has_jac or band not in (None, (0, 0)) or (band is None and self.with_jacobian):
            corrector = "newton"
        else:
            corrector = "functional" if band is None else "diagonal"
        if y.size == 0:
            raise ValueError("y0 must have positive length")
        limits, (order,) = _limits(_tolerance(self.rtol, y.size), _tolerance(self.atol, y.size), self.first_step,
                                   self.max_step, self.min_step, self.nsteps, self.order or -1)
        return _integrate_ode.Multistep.vode(y, t, limits, self.bdf, corrector, order)


class zvode(vode):
    scalar = complex


class dopri5(_Integrator):
    supports_run_relax = supports_step = False
    supports_solout = True
    messages = _DOPRI
    # The beta that 0 stands for.
    smooth = 0.04

    def __init__(self, rtol=1e-6, atol=1e-12, nsteps=500, max_step=0.0, first_step=0.0, safety=0.9, ifactor=10.0,
                 dfactor=0.2, beta=0.0, method=None, verbosity=-1):
        self.rtol, self.atol, self.nsteps, self.max_step, self.first_step = rtol, atol, nsteps, max_step, first_step
        self.safety, self.ifactor, self.dfactor, self.beta = safety, ifactor, dfactor, beta
        self.set_solout(None)

    def set_solout(self, solout, complex=False):
        self.solout = solout
        if complex and solout is not None:
            self.solout = lambda t, y: solout(t, y[::2] + 1j * y[1::2])

    def run(self, f, jac, y0, t0, t1, f_params, jac_params):
        y0 = _nm.asarray(y0, dtype=float)
        limits = (_tolerance(self.rtol, y0.size), _tolerance(self.atol, y0.size), self.first_step,
                  self.max_step or _nm.inf, 0.0, max(self.nsteps, 0) or 100_000)
        beta = max(self.beta, 0.0) if self.beta else self.smooth
        if self.nsteps < 0:
            beta = _nm.inf  # which the core finds illegal
        control = self.safety or 0.9, self.ifactor or 10.0, self.dfactor or 0.2, beta
        t, y, code = _integrate_ode.dopri(type(self) is dop853, f, tuple(f_params), y0, (float(t0), float(t1)), limits,
                                          control, self.solout)
        self.ended(code, code < 0)
        return y, t


class dop853(dopri5):
    smooth = 0.0

    def __init__(self, rtol=1e-6, atol=1e-12, nsteps=500, max_step=0.0, first_step=0.0, safety=0.9, ifactor=6.0,
                 dfactor=0.3, beta=0.0, method=None, verbosity=-1):
        super().__init__(rtol, atol, nsteps, max_step, first_step, safety, ifactor, dfactor, beta, method, verbosity)


class lsoda(_Multistep):
    messages = _LSODA

    def __init__(self, with_jacobian=False, rtol=1e-6, atol=1e-12, lband=None, uband=None, nsteps=500, max_step=0.0,
                 min_step=0.0, first_step=0.0, ixpr=0, max_hnil=0, max_order_ns=12, max_order_s=5, method=None):
        self.with_jacobian, self.rtol, self.atol, self.ml, self.mu = with_jacobian, rtol, atol, lband, uband
        self.nsteps, self.max_step, self.min_step, self.first_step = nsteps, max_step, min_step, first_step
        self.max_order_ns, self.max_order_s = max_order_ns, max_order_s

    def start(self, y, t, has_jac):
        limits, orders = _limits(_tolerance(self.rtol, y.size), _tolerance(self.atol, y.size), self.first_step,
                                 self.max_step, self.min_step, self.nsteps, self.max_order_ns or 12,
                                 self.max_order_s or 5)
        return _integrate_ode.Multistep.lsoda(y, t, limits, *orders)


class ode:
    """The equations ``y' = f(t, y, *f_args)`` with the Jacobian ``jac(t, y, *jac_args)``, solved step by step.

    :meth:`set_integrator` chooses how: ``"vode"`` (Adams' method or, with ``method="bdf"``, backward differentiation),
    ``"zvode"`` for complex ``y``, ``"lsoda"``, which changes between the two methods itself, or the Runge-Kutta methods
    ``"dopri5"`` and ``"dop853"``. :meth:`set_initial_value` says where to start, and :meth:`integrate` goes on to a
    time. ``t`` and ``y`` are where the solver is.

    With ``lband`` and ``uband``, the numbers of diagonals below and above the main one, ``jac`` gives only these, with
    the element ``d f[i] / d y[j]`` at ``[i - j + uband, j]``.
    """

    __class_getitem__ = classmethod(_types.GenericAlias)

    def __init__(self, f, jac=None):
        self.f, self.jac = f, jac
        self.f_params = self.jac_params = ()
        self._y = _nm.zeros(0)

    @property
    def y(self):
        return self._y

    def _has_integrator(self):
        if not hasattr(self, "_integrator"):
            self.set_integrator("")
        return self._integrator

    def set_initial_value(self, y, t=0.0):
        """Starts at ``y`` and ``t``."""
        integrator = self._has_integrator()
        self._y = _nm.atleast_1d(_nm.array(y, dtype=integrator.scalar))
        self.t = t
        integrator.reset(len(self._y), self.jac is not None)
        return self

    def set_integrator(self, name, **integrator_params):
        """Chooses the integrator, by the start of its name, and its options."""
        found = [c for c in (vode, zvode, dopri5, dop853, lsoda) if _re.match(name, c.__name__, _re.IGNORECASE)]
        if not found:
            _warnings.warn(f"No integrator name match with {name!r} or is not available.", stacklevel=2)
            return self
        self._integrator = found[0](**integrator_params)
        if not len(self._y):
            self.t = 0.0
            self._y = _nm.zeros(1, dtype=self._integrator.scalar)
        self._integrator.reset(len(self._y), self.jac is not None)
        return self

    def integrate(self, t, step=False, relax=False):
        """Goes on to ``t``, and gives ``y`` there.

        With ``step`` it only makes one step, and with ``relax`` it ends with the step that gets to ``t`` or past it, if
        the integrator can.
        """
        integrator = self._integrator
        if step and integrator.supports_step:
            run = integrator.step
        elif relax and integrator.supports_run_relax:
            run = integrator.run_relax
        else:
            run = integrator.run
        self._y, self.t = run(self.f, self.jac, self._y, self.t, t, self.f_params, self.jac_params)
        return self._y

    def successful(self):
        """Whether the last integration succeeded."""
        return self._has_integrator().success == 1

    def get_return_code(self):
        """How the last integration ended: positive if it succeeded, and negative if not.

        ``vode``, ``zvode`` and ``lsoda`` give 2, or -1: ``nsteps`` steps were not enough, -2: the tolerances are too
        small, -3: an argument is illegal, -4: the error stays too large, -5: the corrector does not converge, -6: an
        element of ``y`` with no absolute tolerance became 0. ``dopri5`` and ``dop853`` give 1, 2: stopped by ``solout``,
        or -1: an argument is illegal, -2: ``nsteps`` steps were not enough, -3: the steps get too small, -4: the
        equations seem to be stiff.
        """
        return self._has_integrator().istate

    def set_f_params(self, *args):
        """Sets the further arguments of ``f``."""
        self.f_params = args
        return self

    def set_jac_params(self, *args):
        """Sets the further arguments of ``jac``."""
        self.jac_params = args
        return self

    def set_solout(self, solout):
        """Has ``solout(t, y)`` called at the start and after each step; it returns -1 to stop there."""
        if not self._integrator.supports_solout:
            raise ValueError("selected integrator does not support solout, choose another one")
        self._integrator.set_solout(solout)
        self._integrator.reset(len(self._y), self.jac is not None)


def _split(z):
    """The real and imaginary parts, one after the other."""
    z = _nm.asarray(z)
    return _nm.stack((z.real, z.imag), axis=-1).ravel()


class complex_ode(ode):
    """:class:`ode` for complex ``y``, by its real and imaginary parts, which any integrator but ``zvode`` can solve."""

    def __init__(self, f, jac=None):
        self.cf, self.cjac = f, jac
        super().__init__(self._wrap, None if jac is None else self._wrap_jac)

    def _wrap(self, t, y, *f_args):
        f = _nm.asarray(self.cf(t, y[::2] + 1j * y[1::2], *f_args))
        return _split(_nm.broadcast_to(f, y.size // 2) if f.ndim == 0 else f)

    def _wrap_jac(self, t, y, *jac_args):
        jac = _nm.atleast_2d(_nm.asarray(self.cjac(t, y[::2] + 1j * y[1::2], *jac_args)))
        m, n = jac.shape
        real, imag = jac.real, jac.imag
        if getattr(self._integrator, "ml", None) is None and getattr(self._integrator, "mu", None) is None:
            return _nm.stack((_nm.stack((real, -imag), axis=-1), _nm.stack((imag, real), axis=-1)),
                             axis=1).reshape(2 * m, 2 * n)
        # Of the diagonals: each second column is one row higher.
        r = _nm.zeros((2 * m + 1, 2 * n))
        r[1::2, ::2] = real
        r[2::2, ::2] = imag
        r[:-1:2, 1::2] = -imag
        r[1::2, 1::2] = real
        return r

    @property
    def y(self):
        return self._y[::2] + 1j * self._y[1::2]

    def set_integrator(self, name, **integrator_params):
        """As :meth:`ode.set_integrator`."""
        if name == "zvode":
            raise ValueError("zvode must be used with ode, not complex_ode")
        lband, uband = (integrator_params.get(k) for k in ("lband", "uband"))
        if lband is not None or uband is not None:
            integrator_params |= {"lband": 2 * (lband or 0) + 1, "uband": 2 * (uband or 0) + 1}
        return super().set_integrator(name, **integrator_params)

    def set_initial_value(self, y, t=0.0):
        """As :meth:`ode.set_initial_value`."""
        return super().set_initial_value(_split(_nm.atleast_1d(_nm.asarray(y))), t)

    def integrate(self, t, step=False, relax=False):
        """As :meth:`ode.integrate`."""
        super().integrate(t, step, relax)
        return self.y

    def set_solout(self, solout):
        """As :meth:`ode.set_solout`."""
        if not self._integrator.supports_solout:
            raise TypeError("selected integrator does not support solout, choose another one")
        self._integrator.set_solout(solout, complex=True)
