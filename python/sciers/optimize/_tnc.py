"""``minimize(method='tnc')`` and ``fmin_tnc``."""

import numers as _nm

from sciers._sciers import _optimize

from ._base import OptimizeResult, _limits, _Memo, _steps, _tuple, _unknown, _with

__all__ = ["fmin_tnc"]

# What to print, for each value of `mesg_num`.
_LEVELS = {0: 0, 1: 1, 2: 2, 3: 4, 4: 8, 5: 15}
_MESSAGES = {
    0: "Local minimum reached (|pg| ~= 0)",
    1: "Converged (|f_n-f_(n-1)| ~= 0)",
    2: "Converged (|x_n-x_(n-1)| ~= 0)",
    3: "Max. number of function evaluations reached",
    4: "Linear search failed",
    5: "All lower bounds are equal to the upper bounds",
    6: "Unable to progress",
}


def tnc(fun, x0, args, jac, bounds, callback, options):
    """``minimize(method='tnc')``, where ``jac`` is a function, a finite difference scheme or nothing."""
    options = dict(options)
    x0 = _nm.atleast_1d(_nm.asarray(x0, dtype=float)).ravel()
    eps, rel_step = options.pop("eps", 1e-8), options.pop("finite_diff_rel_step", None)
    options.pop("workers", None)
    steps = _steps(jac, rel_step=rel_step) if isinstance(jac, str) else _steps("2-point", eps, rel_step)
    exact = _with(jac, args) if callable(jac) else None
    mesg_num, disp = options.pop("mesg_num", None), options.pop("disp", False)
    messages = _LEVELS.get(mesg_num, 15) if mesg_num is not None else 15 if disp else 0

    def vector(name):
        v = options.pop(name, None)
        v = None if v is None else _nm.asarray(v, dtype=float).ravel().tolist()
        return v or None

    scale, offset = vector("scale"), vector("offset")
    max_cg = int(options.pop("maxCGit", -1))
    max_fun = options.pop("maxfun", None)
    arguments = [None if max_cg < 0 else max_cg, None if max_fun is None else max(int(max_fun), 0)]
    arguments += [float(options.pop(name, default)) for name, default in (
        ("eta", -1), ("stepmx", 0), ("accuracy", 0), ("minfev", 0), ("ftol", -1), ("xtol", -1), ("gtol", -1),
        ("rescale", -1))]
    _unknown(options)
    if callback is not None and not callable(callback):
        raise TypeError("tnc: callback must be callable or None.")
    d = _optimize.tnc(_with(fun, args), x0, exact, steps, _limits(bounds, x0.size), callback, scale, offset,
                      *arguments, messages)
    status = d["status"]
    return OptimizeResult(x=d["x"], fun=d["fun"], jac=d["jac"], nfev=d["nfev"], nit=d["nit"], status=status,
                          message=_MESSAGES[status], success=0 <= status < 3)


def fmin_tnc(func, x0, fprime=None, args=(), approx_grad=0, bounds=None, epsilon=1e-8, scale=None, offset=None,
             messages=15, maxCGit=-1, maxfun=None, eta=-1, stepmx=0, accuracy=0, fmin=0, ftol=-1, xtol=-1, pgtol=-1,
             rescale=-1, disp=None, callback=None):
    """``(x, nfeval, rc)`` of a minimum inside bounds, by a truncated Newton method.

    ``func`` gives ``(value, gradient)``, or the value alone with ``fprime`` or with ``approx_grad``.
    """
    jac = None
    if not approx_grad:
        jac = fprime
        if fprime is None:
            memo = _Memo(func)
            func, jac = memo.value, memo.derivative
    options = {"eps": epsilon, "scale": scale, "offset": offset,
               "mesg_num": disp if disp is not None else _LEVELS.get(messages, 15), "maxCGit": maxCGit,
               "maxfun": maxfun, "eta": eta, "stepmx": stepmx, "accuracy": accuracy, "minfev": fmin, "ftol": ftol,
               "xtol": xtol, "gtol": pgtol, "rescale": rescale}
    result = tnc(func, x0, _tuple(args), jac, bounds, callback, options)
    return result.x, result.nfev, result.status
