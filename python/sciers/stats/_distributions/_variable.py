"""Random variables: the classes of distributions of one variable and their transforms."""

# ruff: noqa: RUF012
import functools
import inspect
import math
from abc import ABC, abstractmethod
from functools import cached_property
from types import GenericAlias

import numers as _nm
from numers import inf

from ... import special
from ..._elementwise import float_dtype
from ..._rng import default_rng
from ..._signature import signature as _signature
from ...integrate import nsum
from ...integrate import tanhsinh as _tanhsinh
from ...optimize import elementwise
from .. import qmc


def _log1mexp(x):
    """``log(1 - exp(x))`` for ``x <= 0``, by whichever of two forms keeps the digits."""
    with _nm.errstate(divide="ignore", invalid="ignore"):
        return _nm.where(x > -math.log(2), _nm.log(-_nm.expm1(x)), _nm.log1p(-_nm.exp(x)))[()]


def _apply_where(cond, args, f1, f2=None, fill_value=_nm.nan):
    """``f1`` of the elements of ``args`` where ``cond`` holds, and ``f2`` of the others or else ``fill_value``."""
    if f2 is None:
        cond, fill_value, *args = _nm.broadcast_arrays(cond, fill_value, *args)
        false = fill_value[~cond]
    else:
        cond, *args = _nm.broadcast_arrays(cond, *args)
        false = f2(*(a[~cond] for a in args))
    true = f1(*(a[cond] for a in args))
    out = _nm.empty(cond.shape, dtype=_nm.result_type(true, false))
    out[cond] = true
    out[~cond] = false
    return out


_null = object()


def _isnull(x):
    return type(x) is object or x is None


__all__ = ["Mixture", "abs", "exp", "log", "make_distribution", "order_statistic", "truncate"]
_SKIP_ALL = "skip_all"
_NO_CACHE = "no_cache"


def _endpoint(x):
    """An end of a domain: a number, or the name of a parameter or a function of the parameters as given."""
    if callable(x) or isinstance(x, str):
        return x
    try:
        return _nm.asarray(x)[()]
    except TypeError:  # such as a Decimal, which numers has no arrays of
        return x


class _Domain(ABC):
    symbols = {_nm.inf: r"\infty", -_nm.inf: r"-\infty", _nm.pi: r"\pi", -_nm.pi: r"-\pi"}
    __class_getitem__: classmethod = classmethod(GenericAlias)

    @abstractmethod
    def contains(self, x):
        raise NotImplementedError()

    @abstractmethod
    def draw(self, n):
        raise NotImplementedError()

    @abstractmethod
    def get_numerical_endpoints(self, x):
        raise NotImplementedError()

    @abstractmethod
    def __str__(self):
        raise NotImplementedError()


class _Interval(_Domain):
    def __init__(self, endpoints=(-inf, inf), inclusive=(False, False)):
        self.symbols = super().symbols.copy()
        a, b = endpoints
        self.endpoints = _endpoint(a), _endpoint(b)
        self.inclusive = inclusive

    def define_parameters(self, *parameters):
        new_symbols = {param.name: param.symbol for param in parameters}
        self.symbols.update(new_symbols)

    def get_numerical_endpoints(self, parameter_values):
        a, b = self.endpoints
        try:
            if callable(a):
                a = a(**parameter_values)
            else:
                a = _nm.asarray(parameter_values.get(a, a))
            if callable(b):
                b = b(**parameter_values)
            else:
                b = _nm.asarray(parameter_values.get(b, b))
        except TypeError as e:
            message = (
                "The endpoints of the distribution are defined by "
                "parameters, but their values were not provided. When "
                f"using a private method of {self.__class__}, pass "
                "all required distribution parameters as keyword "
                "arguments."
            )
            raise TypeError(message) from e
        dtype = float_dtype(a, b)
        a, b = _nm.asarray(a, dtype), _nm.asarray(b, dtype)
        return a, b

    def contains(self, item, parameter_values=None):
        parameter_values = parameter_values or {}
        a, b = self.get_numerical_endpoints(parameter_values)
        left_inclusive, right_inclusive = self.inclusive
        in_left = item >= a if left_inclusive else item > a
        in_right = item <= b if right_inclusive else item < b
        return in_left & in_right

    def draw(self, n, type_, min, max, squeezed_base_shape, rng=None):
        rng = default_rng(rng)

        def ints(*args, **kwargs):
            return rng.integers(*args, **kwargs, endpoint=True)

        uniform = rng.uniform if isinstance(self, _RealInterval) else ints
        min_nn, max_nn = min.copy(), max.copy()
        i = _nm.isnan(min_nn) | _nm.isnan(max_nn)
        min_nn[i] = 0
        max_nn[i] = 1
        shape = (n,) + squeezed_base_shape
        if type_ == "in":
            z = uniform(min_nn, max_nn, size=shape)
        elif type_ == "on":
            z_on_shape = shape
            z = _nm.ones(z_on_shape)
            i = rng.random(size=n) < 0.5
            z[i] = min
            z[~i] = max
        elif type_ == "out":
            z = min_nn - uniform(1, 5, size=shape)  # 1, 5 is arbitary; we just want
            zr = max_nn + uniform(1, 5, size=shape)  # some numbers outside domain
            i = rng.random(size=n) < 0.5
            z[i] = zr[i]
        elif type_ == "nan":
            z = _nm.full(shape, _nm.nan)
        return z


class _RealInterval(_Interval):
    def __str__(self):
        a, b = self.endpoints
        a, b = self._get_endpoint_str(a, "f1"), self._get_endpoint_str(b, "f2")
        left_inclusive, right_inclusive = self.inclusive
        left = "[" if left_inclusive else "("
        right = "]" if right_inclusive else ")"
        return f"{left}{a}, {b}{right}"

    def _get_endpoint_str(self, endpoint, funcname):
        if callable(endpoint):
            if endpoint.__doc__ is not None:
                return endpoint.__doc__
            params = _signature(endpoint).parameters.values()
            params = [p.name for p in params if p.kind == inspect.Parameter.KEYWORD_ONLY]
            return f"{funcname}({','.join(params)})"
        return self.symbols.get(endpoint, f"{endpoint}")


class _IntegerInterval(_Interval):
    def contains(self, item, parameter_values=None):
        super_contains = super().contains(item, parameter_values)
        integral = item == _nm.round(item)
        return super_contains & integral

    def __str__(self):
        a, b = self.endpoints
        a = self.symbols.get(a, a)
        b = self.symbols.get(b, b)
        a_str, b_str = isinstance(a, str), isinstance(b, str)
        a_inf = a == r"-\infty" if a_str else _nm.isinf(a)
        b_inf = b == r"\infty" if b_str else _nm.isinf(b)
        ap1 = f"{a} + 1" if a_str else f"{a + 1}"
        bm1 = f"{b} - 1" if b_str else f"{b - 1}"
        if not a_str and not b_str:
            gap = b - a
            if gap == 3:
                return f"\\{{{a}, {ap1}, {bm1}, {b}\\}}"
            if gap == 2:
                return f"\\{{{a}, {ap1}, {b}\\}}"
            if gap == 1:
                return f"\\{{{a}, {b}\\}}"
            if gap == 0:
                return f"\\{{{a}\\}}"
        if not a_inf and b_inf:
            ap2 = f"{a} + 2" if a_str else f"{a + 2}"
            return f"\\{{{a}, {ap1}, {ap2}, ...\\}}"
        if a_inf and not b_inf:
            bm2 = f"{b} - 2" if b_str else f"{b - 2}"
            return f"\\{{{b}, {bm1}, {bm2}, ...\\}}"
        if a_inf and b_inf:
            return "\\{..., -2, -1, 0, 1, 2, ...\\}"
        return f"\\{{{a}, {ap1}, ..., {bm1}, {b}\\}}"


class _Parameter(ABC):
    __class_getitem__: classmethod = classmethod(GenericAlias)

    def __init__(self, name, *, domain, symbol=None, typical=None):
        self.name = name
        self.symbol = symbol or name
        self.domain = domain
        if typical is not None and not isinstance(typical, _Domain):
            typical = domain.__class__(typical)
        self.typical = typical or domain

    def __str__(self):
        return f"`{self.name}` for :math:`{self.symbol} \\in {self.domain!s}`"

    def draw(self, size=None, *, rng=None, region="domain", proportions=None, parameter_values=None):
        parameter_values = parameter_values or {}
        domain = self.domain
        proportions = (1, 0, 0, 0) if proportions is None else proportions
        pvals = proportions / _nm.sum(proportions)
        a, b = domain.get_numerical_endpoints(parameter_values)
        a, b = _nm.broadcast_arrays(a, b)
        base_shape = a.shape
        extended_shape = _nm.broadcast_shapes(size, base_shape)
        n_extended = _nm.prod(extended_shape)
        n_base = _nm.prod(base_shape)
        n = int(n_extended / n_base) if n_extended else 0
        rng = default_rng(rng)
        n_in, n_on, n_out, n_nan = rng.multinomial(n, pvals)
        base_shape_padded = (1,) * (len(extended_shape) - len(base_shape)) + base_shape
        base_singletons = _nm.where(_nm.asarray(base_shape_padded) == 1)[0]
        new_base_singletons = tuple(range(len(base_singletons)))
        shape_expansion = _nm.asarray(extended_shape)[base_singletons]
        min = _nm.asarray(a.squeeze())
        max = _nm.asarray(b.squeeze())
        squeezed_base_shape = max.shape
        if region == "typical":
            typical = self.typical
            a, b = typical.get_numerical_endpoints(parameter_values)
            a, b = _nm.broadcast_arrays(a, b)
            min_here = _nm.asarray(a.squeeze())
            max_here = _nm.asarray(b.squeeze())
            z_in = typical.draw(n_in, "in", min_here, max_here, squeezed_base_shape, rng=rng)
        else:
            z_in = domain.draw(n_in, "in", min, max, squeezed_base_shape, rng=rng)
        z_on = domain.draw(n_on, "on", min, max, squeezed_base_shape, rng=rng)
        z_out = domain.draw(n_out, "out", min, max, squeezed_base_shape, rng=rng)
        z_nan = domain.draw(n_nan, "nan", min, max, squeezed_base_shape, rng=rng)
        z = _nm.concatenate((z_in, z_on, z_out, z_nan), axis=0)
        z = rng.permuted(z, axis=0)
        z = _nm.reshape(z, tuple(shape_expansion) + squeezed_base_shape)
        z = _nm.moveaxis(z, new_base_singletons, base_singletons)
        return z

    @abstractmethod
    def validate(self, arr):
        raise NotImplementedError()


class _RealParameter(_Parameter):
    def validate(self, arr, parameter_values):
        arr = _nm.asarray(arr)
        valid_dtype = None
        if arr.dtype == _nm.float64 or arr.dtype == _nm.float32:
            pass
        elif arr.dtype == _nm.int32 or arr.dtype == _nm.int64:
            arr = _nm.asarray(arr, dtype=_nm.float64)
        elif _nm.issubdtype(arr.dtype, _nm.floating):
            pass
        elif _nm.issubdtype(arr.dtype, _nm.integer):
            arr = _nm.asarray(arr, dtype=_nm.float64)
        else:
            message = f"Parameter `{self.name}` must be of real dtype."
            raise TypeError(message)
        valid = self.domain.contains(arr, parameter_values)
        valid = valid & valid_dtype if valid_dtype is not None else valid
        return arr[()], arr.dtype, valid


class _Parameterization:
    def __init__(self, *parameters):
        self.parameters = {param.name: param for param in parameters}

    def __len__(self):
        return len(self.parameters)

    def copy(self):
        return _Parameterization(*self.parameters.values())

    def matches(self, parameters):
        return parameters == set(self.parameters.keys())

    def validation(self, parameter_values):
        all_valid = True
        dtypes = set()  # avoid _nm.result_type if there's only one type
        for name, arr in parameter_values.items():
            parameter = self.parameters[name]
            arr, dtype, valid = parameter.validate(arr, parameter_values)
            dtypes.add(dtype)
            all_valid = all_valid & valid
            parameter_values[name] = arr
        dtype = arr.dtype if len(dtypes) == 1 else _nm.result_type(*list(dtypes))
        return all_valid, dtype

    def __str__(self):
        messages = [str(param) for name, param in self.parameters.items()]
        return ", ".join(messages)

    def draw(self, sizes=None, rng=None, proportions=None, region="domain"):
        parameter_values = {}
        if sizes is None or not len(sizes) or not _nm.iterable(sizes[0]):
            sizes = [sizes] * len(self.parameters)
        for size, param in zip(sizes, self.parameters.values()):
            parameter_values[param.name] = param.draw(
                size, rng=rng, proportions=proportions, parameter_values=parameter_values, region=region
            )
        return parameter_values


def _set_invalid_nan(f):
    endpoints = {"icdf": (0, 1), "iccdf": (0, 1), "ilogcdf": (-_nm.inf, 0), "ilogccdf": (-_nm.inf, 0)}
    replacements = {
        "logpdf": (-inf, -inf),
        "pdf": (0, 0),
        "logpmf": (-inf, -inf),
        "pmf": (0, 0),
        "_logcdf1": (-inf, 0),
        "_logccdf1": (0, -inf),
        "_cdf1": (0, 1),
        "_ccdf1": (1, 0),
    }
    replace_strict = {"pdf", "logpdf", "pmf", "logpmf"}
    replace_exact = {"icdf", "iccdf", "ilogcdf", "ilogccdf"}
    clip = {"_cdf1", "_ccdf1"}
    clip_log = {"_logcdf1", "_logccdf1"}
    replace_non_integral = {"pmf", "logpmf", "pdf", "logpdf"}

    @functools.wraps(f)
    def filtered(self, x, *args, **kwargs):
        if self.validation_policy == _SKIP_ALL:
            return f(self, x, *args, **kwargs)
        method_name = f.__name__
        x = _nm.asarray(x)
        dtype = self._dtype
        shape = self._shape
        discrete = isinstance(self, DiscreteDistribution)
        keep_low_endpoint = discrete and method_name in {"_cdf1", "_logcdf1", "_ccdf1", "_logccdf1"}
        if x.dtype != dtype:
            dtype = _nm.result_type(x.dtype, dtype)
            x = _nm.asarray(x, dtype=dtype)
        if x.shape != shape:
            try:
                shape = _nm.broadcast_shapes(x.shape, shape)
                x = _nm.broadcast_to(x, shape)
            except ValueError as e:
                message = (
                    f"The argument provided to `{self.__class__.__name__}"
                    f".{method_name}` cannot be be broadcast to the same "
                    "shape as the distribution parameters."
                )
                raise ValueError(message) from e
        low, high = endpoints.get(method_name, self.support())
        left_inc, right_inc = self._variable.domain.inclusive
        mask_low = x < low if (method_name in replace_strict and left_inc) or keep_low_endpoint else x <= low
        mask_high = x > high if (method_name in replace_strict and right_inc) else x >= high
        mask_invalid = mask_low | mask_high
        any_invalid = mask_invalid if mask_invalid.shape == () else _nm.any(mask_invalid)
        any_endpoint = False
        if method_name in replace_exact:
            mask_low_endpoint = x == low
            mask_high_endpoint = x == high
            mask_endpoint = mask_low_endpoint | mask_high_endpoint
            any_endpoint = mask_endpoint if mask_endpoint.shape == () else _nm.any(mask_endpoint)
        any_non_integral = False
        if discrete and method_name in replace_non_integral:
            mask_non_integral = x != _nm.floor(x)
            any_non_integral = mask_non_integral if mask_non_integral.shape == () else _nm.any(mask_non_integral)
        if any_invalid:
            x = _nm.array(x, dtype=dtype, copy=True)
            x[mask_invalid] = _nm.nan
        res = _nm.asarray(f(self, x, *args, **kwargs))
        res_needs_copy = False
        if res.dtype != dtype:
            dtype = _nm.result_type(dtype, self._dtype)
            res_needs_copy = True
        if res.shape != shape:  # faster to check first
            res = _nm.broadcast_to(res, self._shape)
            res_needs_copy = res_needs_copy or any_invalid or any_endpoint or any_non_integral
        if res_needs_copy:
            res = _nm.array(res, dtype=dtype, copy=True)
        if any_non_integral:
            zero = -_nm.inf if method_name in {"logpmf", "logpdf"} else 0
            res[mask_non_integral & ~_nm.isnan(res)] = zero
        if any_invalid:
            replace_low, replace_high = replacements.get(method_name, (_nm.nan, _nm.nan))
            res[mask_low] = replace_low
            res[mask_high] = replace_high
        if any_endpoint:
            a, b = self.support()
            if a.shape != shape:
                a = _nm.array(_nm.broadcast_to(a, shape), copy=True)
                b = _nm.array(_nm.broadcast_to(b, shape), copy=True)
            replace_low_endpoint = b[mask_low_endpoint] if method_name.endswith("ccdf") else a[mask_low_endpoint]
            replace_high_endpoint = a[mask_high_endpoint] if method_name.endswith("ccdf") else b[mask_high_endpoint]
            if not keep_low_endpoint:
                res[mask_low_endpoint] = replace_low_endpoint
            res[mask_high_endpoint] = replace_high_endpoint
        if method_name in clip:
            res = _nm.clip(res, 0.0, 1.0)
        elif method_name in clip_log:
            res = res.real  # exp(res) > 0
            res = _nm.clip(res, None, 0.0)  # exp(res) < 1
        return res[()]

    return filtered


def _set_invalid_nan_property(f):
    @functools.wraps(f)
    def filtered(self, *args, **kwargs):
        if self.validation_policy == _SKIP_ALL:
            return f(self, *args, **kwargs)
        res = f(self, *args, **kwargs)
        if res is None:
            raise NotImplementedError(self._not_implemented)
        res = _nm.asarray(res)
        needs_copy = False
        dtype = res.dtype
        if dtype != self._dtype:  # this won't work for logmoments (complex)
            dtype = _nm.result_type(dtype, self._dtype)
            needs_copy = True
        if res.shape != self._shape:  # faster to check first
            res = _nm.broadcast_to(res, self._shape)
            needs_copy = needs_copy or self._any_invalid
        if needs_copy:
            res = res.astype(dtype=dtype, copy=True)
        if self._any_invalid:
            res[self._invalid] = _nm.nan
        return res[()]

    return filtered


def _dispatch(f):
    @functools.wraps(f)
    def wrapped(self, *args, method=None, **kwargs):
        func_name = f.__name__
        method = method or self._method_cache.get(func_name, None)
        if callable(method):
            pass
        elif method is not None:
            method = "logexp" if method == "log/exp" else method
            method_name = func_name.replace("dispatch", method)
            method = getattr(self, method_name)
        else:
            method = f(self, *args, method=method, **kwargs)
            if func_name != "_sample_dispatch" and self.cache_policy != _NO_CACHE:
                self._method_cache[func_name] = method
        try:
            return method(*args, **kwargs)
        except KeyError as e:
            raise NotImplementedError(self._not_implemented) from e

    return wrapped


def _cdf2_input_validation(f):
    @functools.wraps(f)
    def wrapped(self, x, y, *args, **kwargs):
        func_name = f.__name__
        low, high = self.support()
        x, y, low, high = _nm.broadcast_arrays(x, y, low, high)
        dtype = _nm.result_type(x.dtype, y.dtype, self._dtype)
        x, y = x.astype(dtype, copy=True), y.astype(dtype, copy=True)
        i_swap = y < x
        x[i_swap], y[i_swap] = y[i_swap], x[i_swap]
        i = x < low
        x[i] = low[i]
        i = y < low
        y[i] = low[i]
        i = x > high
        x[i] = high[i]
        i = y > high
        y[i] = high[i]
        res = f(self, x, y, *args, **kwargs)
        if func_name in {"_cdf2", "_ccdf2"}:
            res = _nm.clip(res, 0.0, 1.0)
        else:
            res = _nm.clip(res, None, 0.0)  # exp(res) < 1
        res = _nm.asarray(res)
        if func_name == "_cdf2":
            res[i_swap] *= -1.0
        elif func_name == "_ccdf2":
            res[i_swap] *= -1
            res[i_swap] += 2.0
        elif func_name == "_logcdf2":
            res = _nm.asarray(res + 0j) if _nm.any(i_swap) else res
            res[i_swap] = res[i_swap] + _nm.pi * 1j
        else:
            res[i_swap] = _logexpxmexpy(_nm.log(2), res[i_swap]).real
        return res[()]

    return wrapped


def _fiinfo(x):
    if _nm.issubdtype(x.dtype, _nm.inexact):
        return _nm.finfo(x.dtype)
    else:
        return _nm.iinfo(x.dtype)


def _logexpxmexpy(x, y):
    return _apply_where(
        x != y, (x, y), lambda x, y: special.logsumexp([x, y + _nm.pi * 1j], axis=0), fill_value=-_nm.inf
    )


def _guess_bracket(xmin, xmax):
    a = _nm.full_like(xmin, -1.0)
    b = _nm.ones_like(xmax)
    i = _nm.isfinite(xmin) & _nm.isfinite(xmax)
    a[i] = xmin[i]
    b[i] = xmax[i]
    i = _nm.isfinite(xmin) & ~_nm.isfinite(xmax)
    a[i] = xmin[i]
    b[i] = xmin[i] + 1
    i = _nm.isfinite(xmax) & ~_nm.isfinite(xmin)
    a[i] = xmax[i] - 1
    b[i] = xmax[i]
    return a, b


def _log_real_standardize(x):
    shape = x.shape
    x = _nm.atleast_1d(x)
    real = _nm.real(x).astype(x.dtype)
    complex = _nm.imag(x)
    y = real
    negative = _nm.exp(complex * 1j) < 0.5
    y[negative] = y[negative] + _nm.pi * 1j
    return y.reshape(shape)[()]


def _generate_domain_support(dist_family):
    n_parameterizations = len(dist_family._parameterizations)
    domain = f"\nfor :math:`x \\in {dist_family._variable.domain}`.\n"
    if n_parameterizations == 0:
        support = """
        This class accepts no distribution parameters.
        """
    elif n_parameterizations == 1:
        support = f"""
        This class accepts one parameterization:
        {dist_family._parameterizations[0]!s}.
        """
    else:
        number = {2: "two", 3: "three", 4: "four", 5: "five"}[n_parameterizations]
        parameterizations = [f"- {p!s}" for p in dist_family._parameterizations]
        parameterizations = "\n".join(parameterizations)
        support = f"""
        This class accepts {number} parameterizations:
        {parameterizations}
        """
    support = "\n".join([line.lstrip() for line in support.split("\n")][1:])
    return domain + support


class UnivariateDistribution(ABC):
    """A random variable, or an array of them of different parameters. Its methods compute
    what no formula gives by quadrature, sums, root finding and optimization."""

    __array_priority__ = 1
    _parameterizations = []  # type: ignore[var-annotated]

    def __init__(self, *, tol=_null, validation_policy=None, cache_policy=None, **parameters):
        self.tol = tol
        self.validation_policy = validation_policy
        self.cache_policy = cache_policy
        self._not_implemented = (
            f"`{self.__class__.__name__}` does not provide an accurate "
            "implementation of the required method. Consider leaving "
            "`method` and `tol` unspecified to use another implementation."
        )
        self._original_parameters = {}
        parameters = {key: val for key, val in sorted(parameters.items()) if val is not None}
        self._update_parameters(**parameters)

    def _update_parameters(self, *, validation_policy=None, **params):
        parameters = original_parameters = self._original_parameters.copy()
        parameters.update(**params)
        parameterization = None
        self._invalid = _nm.asarray(False)
        self._any_invalid = False
        self._shape = ()
        self._ndim = 0
        self._size = 1
        self._dtype = _nm.float64
        if (validation_policy or self.validation_policy) == _SKIP_ALL:
            parameters = self._process_parameters(**parameters)
        elif not len(self._parameterizations):
            if parameters:
                message = (
                    f"The `{self.__class__.__name__}` distribution "
                    "family does not accept parameters, but parameters "
                    f"`{set(parameters)}` were provided."
                )
                raise ValueError(message)
        else:
            parameterization = self._identify_parameterization(parameters)
            parameters, shape, size, ndim = self._broadcast(parameters)
            parameters, invalid, any_invalid, dtype = self._validate(parameterization, parameters)
            parameters = self._process_parameters(**parameters)
            self._invalid = invalid
            self._any_invalid = any_invalid
            self._shape = shape
            self._size = size
            self._ndim = ndim
            self._dtype = dtype
        self.reset_cache()
        self._parameters = parameters
        self._parameterization = parameterization
        self._original_parameters = original_parameters
        for name in self._parameters:
            if hasattr(self.__class__, name):
                continue
            setattr(self.__class__, name, property(lambda self_, name_=name: self_._parameters[name_].copy()[()]))

    def reset_cache(self):
        self._moment_raw_cache = {}
        self._moment_central_cache = {}
        self._moment_standardized_cache = {}
        self._lmoment_cache = {}
        self._support_cache = None
        self._method_cache = {}
        self._constant_cache = None

    def _identify_parameterization(self, parameters):
        parameter_names_set = set(parameters)
        for parameterization in self._parameterizations:
            if parameterization.matches(parameter_names_set):
                break
        else:
            if not parameter_names_set:
                message = (
                    f"The `{self.__class__.__name__}` distribution family requires parameters, but none were provided."
                )
            else:
                parameter_names = self._get_parameter_str(parameters)
                message = (
                    f"The provided parameters `{parameter_names}` "
                    "do not match a supported parameterization of the "
                    f"`{self.__class__.__name__}` distribution family."
                )
            raise ValueError(message)
        return parameterization

    def _broadcast(self, parameters):
        parameter_vals = []
        for name, parameter in parameters.items():
            try:
                parameter_vals.append(_nm.asarray(parameter))
            except TypeError as e:  # numers has no arrays of objects, and says so before the validation
                raise TypeError(f"Parameter `{name}` must be of real dtype.") from e
        parameter_shapes = {parameter.shape for parameter in parameter_vals}
        if len(parameter_shapes) == 1:
            return (parameters, parameter_vals[0].shape, parameter_vals[0].size, parameter_vals[0].ndim)
        try:
            parameter_vals = _nm.broadcast_arrays(*parameter_vals)
        except ValueError as e:
            parameter_names = self._get_parameter_str(parameters)
            message = (
                f"The parameters `{parameter_names}` provided to the "
                f"`{self.__class__.__name__}` distribution family "
                "cannot be broadcast to the same shape."
            )
            raise ValueError(message) from e
        return (
            dict(zip(parameters.keys(), parameter_vals)),
            parameter_vals[0].shape,
            parameter_vals[0].size,
            parameter_vals[0].ndim,
        )

    def _validate(self, parameterization, parameters):
        valid, dtype = parameterization.validation(parameters)
        invalid = ~valid
        any_invalid = invalid if invalid.shape == () else _nm.any(invalid)
        if any_invalid:
            for parameter_name in parameters:
                parameters[parameter_name] = _nm.copy(parameters[parameter_name])
                parameters[parameter_name][invalid] = _nm.nan
        return parameters, invalid, any_invalid, dtype

    def _process_parameters(self, **params):
        return params

    def _get_parameter_str(self, parameters):
        return f"{{{', '.join(parameters.keys())}}}"

    def _copy_parameterization(self):
        self._parameterizations = self._parameterizations.copy()
        for i in range(len(self._parameterizations)):
            self._parameterizations[i] = self._parameterizations[i].copy()

    @property
    def tol(self):
        return self._tol

    @tol.setter
    def tol(self, tol):
        if _isnull(tol):
            self._tol = tol
            return
        tol = _nm.asarray(tol)
        if (
            tol.shape != ()
            or not tol > 0  # catches NaNs
            or not _nm.issubdtype(tol.dtype, _nm.floating)
        ):
            message = f"Attribute `tol` of `{self.__class__.__name__}` must be a positive float, if specified."
            raise ValueError(message)
        self._tol = tol[()]

    @property
    def cache_policy(self):
        return self._cache_policy

    @cache_policy.setter
    def cache_policy(self, cache_policy):
        cache_policy = str(cache_policy).lower() if cache_policy is not None else None
        cache_policies = {None, "no_cache"}
        if cache_policy not in cache_policies:
            message = (
                f"Attribute `cache_policy` of `{self.__class__.__name__}` "
                f"must be one of {cache_policies}, if specified."
            )
            raise ValueError(message)
        self._cache_policy = cache_policy

    @property
    def validation_policy(self):
        return self._validation_policy

    @validation_policy.setter
    def validation_policy(self, validation_policy):
        validation_policy = str(validation_policy).lower() if validation_policy is not None else None
        iv_policies = {None, "skip_all"}
        if validation_policy not in iv_policies:
            message = (
                f"Attribute `validation_policy` of `{self.__class__.__name__}` "
                f"must be one of {iv_policies}, if specified."
            )
            raise ValueError(message)
        self._validation_policy = validation_policy

    def __repr__(self):
        class_name = self.__class__.__name__
        # Arrays of another library too, which would not be shortened by the print options.
        parameters = [(k, _nm.asarray(v) if _nm.ndim(v) else v) for k, v in self._original_parameters.items()]
        info = []
        with _nm.printoptions(threshold=10):
            str_parameters = [f"{symbol}={value!r}" for symbol, value in parameters]
        str_parameters = f"{', '.join(str_parameters)}"
        info.append(str_parameters)
        return f"{class_name}({', '.join(info)})"

    def __str__(self):
        class_name = self.__class__.__name__
        # Arrays of another library too, which would not be shortened by the print options.
        parameters = [(k, _nm.asarray(v) if _nm.ndim(v) else v) for k, v in self._original_parameters.items()]
        info = []
        with _nm.printoptions(threshold=10):
            str_parameters = [f"{symbol}={value!s}" for symbol, value in parameters]
        str_parameters = f"{', '.join(str_parameters)}"
        info.append(str_parameters)
        return f"{class_name}({', '.join(info)})"

    def __add__(self, loc):
        return ShiftedScaledDistribution(self, loc=loc)

    def __sub__(self, loc):
        return ShiftedScaledDistribution(self, loc=-loc)

    def __mul__(self, scale):
        return ShiftedScaledDistribution(self, scale=scale)

    def __truediv__(self, scale):
        return ShiftedScaledDistribution(self, scale=1 / scale)

    def __pow__(self, other):
        if not _nm.isscalar(other) or other <= 0 or other != int(other):
            message = (
                "Raising a random variable to the power of an argument is only "
                "implemented when the argument is a positive integer."
            )
            raise NotImplementedError(message)
        with _nm.printoptions(threshold=10):
            repr_pattern = f"({self!r})**{other!r}"
            str_pattern = f"({self!s})**{other!s}"
        X = abs(self) if other % 2 == 0 else self
        funcs = {
            "g": lambda u: u**other,
            "repr_pattern": repr_pattern,
            "str_pattern": str_pattern,
            "h": lambda u: _nm.sign(u) * _nm.abs(u) ** (1 / other),
            "dh": lambda u: 1 / other * _nm.abs(u) ** (1 / other - 1),
        }
        return MonotonicTransformedDistribution(X, **funcs, increasing=True)

    def __radd__(self, other):
        return self.__add__(other)

    def __rsub__(self, other):
        return self.__neg__().__add__(other)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __rtruediv__(self, other):
        a, b = self.support()
        with _nm.printoptions(threshold=10):
            funcs = {
                "g": lambda u: 1 / u,
                "repr_pattern": f"{other!r}/({self!r})",
                "str_pattern": f"{other!s}/({self!s})",
                "h": lambda u: 1 / u,
                "dh": lambda u: 1 / u**2,
            }
        if _nm.all(a >= 0) or _nm.all(b <= 0):
            out = MonotonicTransformedDistribution(self, **funcs, increasing=False)
        else:
            message = (
                "Division by a random variable is only implemented "
                "when the support is either non-negative or non-positive."
            )
            raise NotImplementedError(message)
        if _nm.all(other == 1):
            return out
        else:
            return out * other

    def __rpow__(self, other):
        with _nm.printoptions(threshold=10):
            funcs = {
                "g": lambda u: other**u,
                "h": lambda u: _nm.log(u) / _nm.log(other),
                "dh": lambda u: 1 / _nm.abs(u * _nm.log(other)),
                "repr_pattern": f"{other!r}**({self!r})",
                "str_pattern": f"{other!s}**({self!s})",
            }
        if not _nm.isscalar(other) or other <= 0 or other == 1:
            message = (
                "Raising an argument to the power of a random variable is only "
                "implemented when the argument is a positive scalar other than "
                "1."
            )
            raise NotImplementedError(message)
        if other > 1:
            return MonotonicTransformedDistribution(self, **funcs, increasing=True)
        else:
            return MonotonicTransformedDistribution(self, **funcs, increasing=False)

    def __neg__(self):
        return self * -1

    def __abs__(self):
        return FoldedDistribution(self)

    def _validate_order(self, order, fname="moment", min_order=0):
        if self.validation_policy == _SKIP_ALL:
            return order
        order = _nm.asarray(order, dtype=self._dtype)[()]
        message = (
            f"Argument `order` of `{self.__class__.__name__}.{fname}` "
            f"must be a finite integer greater than or equal to {min_order}."
        )
        try:
            order_int = round(order.item())
        except Exception as e:
            raise ValueError(message) from e
        if order_int < min_order or order_int != order:
            raise ValueError(message)
        return order

    def _validate_kind(self, kind, kinds):
        message = f"Argument `kind` of `{self.__class__.__name__}.moment` must be one of {set(kinds)}."
        kind = kind.lower()
        if kind not in kinds:
            raise ValueError(message)
        return kind

    def _preserve_type(self, x):
        x = _nm.asarray(x)
        if x.dtype != self._dtype:
            x = x.astype(self._dtype)
        return x[()]

    @classmethod
    def _draw(cls, sizes=None, rng=None, i_parameterization=None, proportions=None):
        rng = default_rng(rng)
        if len(cls._parameterizations) == 0:
            return cls()
        if i_parameterization is None:
            n = cls._num_parameterizations()
            i_parameterization = rng.integers(0, max(0, n - 1), endpoint=True)
        parameterization = cls._parameterizations[i_parameterization]
        parameters = parameterization.draw(sizes, rng, proportions=proportions, region="typical")
        return cls(**parameters)

    @classmethod
    def _num_parameterizations(cls):
        return len(cls._parameterizations)

    @classmethod
    def _num_parameters(cls, i_parameterization=0):
        return 0 if not cls._num_parameterizations() else len(cls._parameterizations[i_parameterization])

    def _quadrature(self, integrand, limits=None, args=(), params=None, log=False):
        a, b = self._support(**params) if limits is None else limits
        rtol = None if _isnull(self.tol) else self.tol
        if isinstance(self, ContinuousDistribution):
            return _tanhsinh(integrand, a, b, args=args, kwargs=params, log=log, rtol=rtol).integral
        else:
            res = nsum(integrand, a, b, args=args, kwargs=params, log=log, tolerances={"rtol": rtol}).sum
            cond = _nm.isnan(params.popitem()[1]) if params else _nm.True_
            return _nm.where(cond, _nm.nan, res)[()]

    def _solve_bounded(self, f, p, *, bounds=None, params=None, xatol=None):
        xmin, xmax = self._support(**params) if bounds is None else bounds

        def f2(x, _p, **kwargs):  # named `_p` to avoid conflict with shape `p`
            return f(x, **kwargs) - _p

        xl0, xr0 = _guess_bracket(xmin, xmax)
        res = elementwise.bracket_root(f2, xl0=xl0, xr0=xr0, xmin=xmin, xmax=xmax, args=(p,), kwargs=params)
        xrtol = None if _isnull(self.tol) else self.tol
        xatol = None if xatol is None else xatol
        tolerances = {"xrtol": xrtol, "xatol": xatol, "fatol": 0, "frtol": 0}
        return elementwise.find_root(f2, res.bracket, args=(p,), kwargs=params, tolerances=tolerances)

    def _overrides(self, method_name):
        method = getattr(self.__class__, method_name, None)
        super_method = getattr(UnivariateDistribution, method_name, None)
        return method is not super_method

    def support(self):
        """The ends of the support."""

        if self._support_cache is not None:
            return self._support_cache
        a, b = self._support(**self._parameters)
        if a.shape != self._shape:
            a = _nm.broadcast_to(a, self._shape)
        if b.shape != self._shape:
            b = _nm.broadcast_to(b, self._shape)
        if self._any_invalid:
            a, b = _nm.asarray(a).copy(), _nm.asarray(b).copy()
            a[self._invalid], b[self._invalid] = _nm.nan, _nm.nan
            a, b = a[()], b[()]
        support = (a, b)
        if self.cache_policy != _NO_CACHE:
            self._support_cache = support
        return support

    def _support(self, **params):
        a, b = self._variable.domain.get_numerical_endpoints(params)
        if len(params):
            vals = list(params.values())
            shape = vals[0].shape
            a = _nm.broadcast_to(a, shape) if a.shape != shape else a
            b = _nm.broadcast_to(b, shape) if b.shape != shape else b
        return self._preserve_type(a), self._preserve_type(b)

    @_set_invalid_nan_property
    def logentropy(self, *, method=None):
        """The logarithm of the differential entropy, a complex number where the entropy is negative."""

        return self._logentropy_dispatch(method=method, **self._parameters) + 0j

    @_dispatch
    def _logentropy_dispatch(self, method=None, **params):
        if self._overrides("_logentropy_formula"):
            method = self._logentropy_formula
        elif self._overrides("_entropy_formula"):
            method = self._logentropy_logexp_safe
        else:
            method = self._logentropy_quadrature
        return method

    def _logentropy_formula(self, **params):
        raise NotImplementedError(self._not_implemented)

    def _logentropy_logexp(self, **params):
        res = _nm.log(self._entropy_dispatch(**params) + 0j)
        return _log_real_standardize(res)

    def _logentropy_logexp_safe(self, **params):
        out = self._logentropy_logexp(**params)
        mask = _nm.isinf(out.real)
        if _nm.any(mask):
            params_mask = {key: val[mask] for key, val in params.items()}
            out = _nm.asarray(out)
            out[mask] = self._logentropy_quadrature(**params_mask)
        return out[()]

    def _logentropy_quadrature(self, **params):
        def logintegrand(x, **params):
            logpxf = self._logpxf_dispatch(x, **params)
            return logpxf + _nm.log(0j + logpxf)

        res = self._quadrature(logintegrand, params=params, log=True)
        return _log_real_standardize(res + _nm.pi * 1j)

    @_set_invalid_nan_property
    def entropy(self, *, method=None):
        """The entropy: the mean of ``-log(pdf(X))``, or of ``-log(pmf(X))``."""

        return self._entropy_dispatch(method=method, **self._parameters)

    @_dispatch
    def _entropy_dispatch(self, method=None, **params):
        if self._overrides("_entropy_formula"):
            method = self._entropy_formula
        elif self._overrides("_logentropy_formula"):
            method = self._entropy_logexp
        else:
            method = self._entropy_quadrature
        return method

    def _entropy_formula(self, **params):
        raise NotImplementedError(self._not_implemented)

    def _entropy_logexp(self, **params):
        return _nm.real(_nm.exp(self._logentropy_dispatch(**params)))

    def _entropy_quadrature(self, **params):
        def integrand(x, **params):
            pxf = self._pxf_dispatch(x, **params)
            logpxf = self._logpxf_dispatch(x, **params)
            temp = _nm.asarray(pxf)
            i = pxf != 0  # 0 * inf -> nan; should be 0
            temp[i] = -pxf[i] * logpxf[i]
            return temp

        return self._quadrature(integrand, params=params)

    @_set_invalid_nan_property
    def median(self, *, method=None):
        """The median."""

        return self._median_dispatch(method=method, **self._parameters)

    @_dispatch
    def _median_dispatch(self, method=None, **params):
        if self._overrides("_median_formula"):
            method = self._median_formula
        else:
            method = self._median_icdf
        return method

    def _median_formula(self, **params):
        raise NotImplementedError(self._not_implemented)

    def _median_icdf(self, **params):
        return self._icdf_dispatch(_nm.asarray(0.5, dtype=self._dtype), **params)

    @_set_invalid_nan_property
    def mode(self, *, method=None):
        """The point where the density or the probability is greatest."""

        return self._mode_dispatch(method=method, **self._parameters)

    @_dispatch
    def _mode_dispatch(self, method=None, **params):
        if self._overrides("_mode_formula"):
            method = self._mode_formula
        else:
            method = self._mode_optimization
        return method

    def _mode_formula(self, **params):
        raise NotImplementedError(self._not_implemented)

    def _mode_optimization(self, xatol=None, **params):
        a, b = self._support(**params)
        m = self._median_dispatch(**params)

        def f(x, **params):
            return -self._pxf_dispatch(x, **params)

        res_b = elementwise.bracket_minimum(f, m, xmin=a, xmax=b, kwargs=params)
        res = elementwise.find_minimum(f, res_b.bracket, kwargs=params, tolerances={"xatol": xatol})
        mode = _nm.asarray(res.x)
        mode_at_boundary = res.status == -1
        fl, fm, fr = res_b.f_bracket
        mode_at_left = mode_at_boundary & (fl <= fm)
        mode_at_right = mode_at_boundary & (fr < fm)
        mode[mode_at_left] = a[mode_at_left]
        mode[mode_at_right] = b[mode_at_right]
        return mode[()]

    def mean(self, *, method=None):
        """The mean."""

        return self.moment(1, kind="raw", method=method)

    def variance(self, *, method=None):
        """The variance."""

        return self.moment(2, kind="central", method=method)

    def standard_deviation(self, *, method=None):
        """The square root of the variance."""

        return _nm.sqrt(self.variance(method=method))

    def skewness(self, *, method=None):
        """The standardized third central moment."""

        return self.moment(3, kind="standardized", method=method)

    def kurtosis(self, *, method=None, convention="non-excess"):
        """The standardized fourth central moment; with ``convention='excess'``, less 3."""

        conventions = {"non-excess", "excess"}
        message = f"Parameter `convention` of `{self.__class__.__name__}.kurtosis` must be one of {conventions}."
        convention = convention.lower()
        if convention not in conventions:
            raise ValueError(message)
        k = self.moment(4, kind="standardized", method=method)
        return k - 3 if convention == "excess" else k

    @_set_invalid_nan
    def logpdf(self, x, /, *, method=None):
        """The logarithm of the density at ``x``."""

        return self._logpdf_dispatch(x, method=method, **self._parameters)

    @_dispatch
    def _logpdf_dispatch(self, x, *, method=None, **params):
        if self._overrides("_logpdf_formula"):
            method = self._logpdf_formula
        elif _isnull(self.tol):  # ensure that developers override _logpdf
            method = self._logpdf_logexp
        return method

    def _logpdf_formula(self, x, **params):
        raise NotImplementedError(self._not_implemented)

    def _logpdf_logexp(self, x, **params):
        return _nm.log(self._pdf_dispatch(x, **params))

    @_set_invalid_nan
    def pdf(self, x, /, *, method=None):
        """The density at ``x``."""

        return self._pdf_dispatch(x, method=method, **self._parameters)

    @_dispatch
    def _pdf_dispatch(self, x, *, method=None, **params):
        if self._overrides("_pdf_formula"):
            method = self._pdf_formula
        else:
            method = self._pdf_logexp
        return method

    def _pdf_formula(self, x, **params):
        raise NotImplementedError(self._not_implemented)

    def _pdf_logexp(self, x, **params):
        return _nm.exp(self._logpdf_dispatch(x, **params))

    @_set_invalid_nan
    def logpmf(self, x, /, *, method=None):
        """The logarithm of the probability of ``x``."""

        return self._logpmf_dispatch(x, method=method, **self._parameters)

    @_dispatch
    def _logpmf_dispatch(self, x, *, method=None, **params):
        # SciPy's transformations of a continuous variable recurse here without end.
        if self._overrides("_logpmf_formula") or isinstance(self, ContinuousDistribution):
            method = self._logpmf_formula
        elif _isnull(self.tol):  # ensure that developers override _logpmf
            method = self._logpmf_logexp
        return method

    def _logpmf_formula(self, x, **params):
        raise NotImplementedError(self._not_implemented)

    def _logpmf_logexp(self, x, **params):
        with _nm.errstate(divide="ignore"):
            return _nm.log(self._pmf_dispatch(x, **params))

    @_set_invalid_nan
    def pmf(self, x, /, *, method=None):
        """The probability of ``x``."""

        return self._pmf_dispatch(x, method=method, **self._parameters)

    @_dispatch
    def _pmf_dispatch(self, x, *, method=None, **params):
        if self._overrides("_pmf_formula") or isinstance(self, ContinuousDistribution):
            method = self._pmf_formula
        else:
            method = self._pmf_logexp
        return method

    def _pmf_formula(self, x, **params):
        raise NotImplementedError(self._not_implemented)

    def _pmf_logexp(self, x, **params):
        return _nm.exp(self._logpmf_dispatch(x, **params))

    def logcdf(self, x, y=None, /, *, method=None):
        """The logarithm of the probability of a value at most ``x``, or between ``x`` and ``y``."""

        if y is None:
            return self._logcdf1(x, method=method)
        else:
            return self._logcdf2(x, y, method=method)

    @_cdf2_input_validation
    def _logcdf2(self, x, y, *, method):
        out = self._logcdf2_dispatch(x, y, method=method, **self._parameters)
        return (out + 0j) if not _nm.issubdtype(out.dtype, _nm.complexfloating) else out

    @_dispatch
    def _logcdf2_dispatch(self, x, y, *, method=None, **params):
        if self._overrides("_logcdf2_formula"):
            method = self._logcdf2_formula
        elif self._overrides("_logcdf_formula") or self._overrides("_logccdf_formula"):
            method = self._logcdf2_subtraction
        elif self._overrides("_cdf_formula") or self._overrides("_ccdf_formula"):
            method = self._logcdf2_logexp_safe
        else:
            method = self._logcdf2_quadrature
        return method

    def _logcdf2_formula(self, x, y, **params):
        raise NotImplementedError(self._not_implemented)

    def _logcdf2_subtraction(self, x, y, **params):
        flip_sign = x > y  # some results will be negative
        x, y = _nm.minimum(x, y), _nm.maximum(x, y)
        logcdf_x = self._logcdf_dispatch(x, **params)
        logcdf_y = self._logcdf_dispatch(y, **params)
        logccdf_x = self._logccdf_dispatch(x, **params)
        logccdf_y = self._logccdf_dispatch(y, **params)
        case_left = (logcdf_x < -1) & (logcdf_y < -1)
        case_right = (logccdf_x < -1) & (logccdf_y < -1)
        case_central = ~(case_left | case_right)
        log_mass = _logexpxmexpy(logcdf_y, logcdf_x)
        log_mass[case_right] = _logexpxmexpy(logccdf_x, logccdf_y)[case_right]
        log_tail = _nm.logaddexp(logcdf_x, logccdf_y)[case_central]
        log_mass[case_central] = _log1mexp(log_tail)
        log_mass[flip_sign] += _nm.pi * 1j
        return log_mass[()] if _nm.any(flip_sign) else log_mass.real[()]

    def _logcdf2_logexp(self, x, y, **params):
        expres = self._cdf2_dispatch(x, y, **params)
        expres = expres + 0j if _nm.any(x > y) else expres
        return _nm.log(expres)

    def _logcdf2_logexp_safe(self, x, y, **params):
        out = self._logcdf2_logexp(x, y, **params)
        mask = _nm.isinf(out.real)
        if _nm.any(mask):
            params_mask = {key: _nm.broadcast_to(val, mask.shape)[mask] for key, val in params.items()}
            out = _nm.asarray(out)
            out[mask] = self._logcdf2_quadrature(x[mask], y[mask], **params_mask)
        return out[()]

    def _logcdf2_quadrature(self, x, y, **params):
        logres = self._quadrature(self._logpxf_dispatch, limits=(x, y), log=True, params=params)
        return logres

    @_set_invalid_nan
    def _logcdf1(self, x, *, method=None):
        return self._logcdf_dispatch(x, method=method, **self._parameters)

    @_dispatch
    def _logcdf_dispatch(self, x, *, method=None, **params):
        if self._overrides("_logcdf_formula"):
            method = self._logcdf_formula
        elif self._overrides("_logccdf_formula"):
            method = self._logcdf_complement
        elif self._overrides("_cdf_formula"):
            method = self._logcdf_logexp_safe
        else:
            method = self._logcdf_quadrature
        return method

    def _logcdf_formula(self, x, **params):
        raise NotImplementedError(self._not_implemented)

    def _logcdf_complement(self, x, **params):
        return _log1mexp(self._logccdf_dispatch(x, **params))

    def _logcdf_logexp(self, x, **params):
        return _nm.log(self._cdf_dispatch(x, **params))

    def _logcdf_logexp_safe(self, x, **params):
        out = self._logcdf_logexp(x, **params)
        mask = _nm.isinf(out)
        if _nm.any(mask):
            params_mask = {key: _nm.broadcast_to(val, mask.shape)[mask] for key, val in params.items()}
            out = _nm.asarray(out)
            out[mask] = self._logcdf_quadrature(x[mask], **params_mask)
        return out[()]

    def _logcdf_quadrature(self, x, **params):
        a, _ = self._support(**params)
        return self._quadrature(self._logpxf_dispatch, limits=(a, x), params=params, log=True)

    def cdf(self, x, y=None, /, *, method=None):
        """The probability of a value at most ``x``, or between ``x`` and ``y``."""

        if y is None:
            return self._cdf1(x, method=method)
        else:
            return self._cdf2(x, y, method=method)

    @_cdf2_input_validation
    def _cdf2(self, x, y, *, method):
        return self._cdf2_dispatch(x, y, method=method, **self._parameters)

    @_dispatch
    def _cdf2_dispatch(self, x, y, *, method=None, **params):
        if self._overrides("_cdf2_formula"):
            method = self._cdf2_formula
        elif self._overrides("_logcdf_formula") or self._overrides("_logccdf_formula"):
            method = self._cdf2_logexp
        elif self._overrides("_cdf_formula") or self._overrides("_ccdf_formula"):
            method = self._cdf2_subtraction_safe
        else:
            method = self._cdf2_quadrature
        return method

    def _cdf2_formula(self, x, y, **params):
        raise NotImplementedError(self._not_implemented)

    def _cdf2_logexp(self, x, y, **params):
        return _nm.real(_nm.exp(self._logcdf2_dispatch(x, y, **params)))

    def _cdf2_subtraction(self, x, y, **params):
        cdf_x = self._cdf_dispatch(x, **params)
        cdf_y = self._cdf_dispatch(y, **params)
        ccdf_x = self._ccdf_dispatch(x, **params)
        ccdf_y = self._ccdf_dispatch(y, **params)
        i = (ccdf_x < 0.5) & (ccdf_y < 0.5)
        return _nm.where(i, ccdf_x - ccdf_y, cdf_y - cdf_x)

    def _cdf2_subtraction_safe(self, x, y, **params):
        cdf_x = self._cdf_dispatch(x, **params)
        cdf_y = self._cdf_dispatch(y, **params)
        ccdf_x = self._ccdf_dispatch(x, **params)
        ccdf_y = self._ccdf_dispatch(y, **params)
        i = (ccdf_x < 0.5) & (ccdf_y < 0.5)
        out = _nm.where(i, ccdf_x - ccdf_y, cdf_y - cdf_x)
        eps = _nm.finfo(self._dtype).eps
        tol = self.tol if not _isnull(self.tol) else _nm.sqrt(eps)
        cdf_max = _nm.maximum(cdf_x, cdf_y)
        ccdf_max = _nm.maximum(ccdf_x, ccdf_y)
        spacing = _nm.spacing(_nm.where(i, ccdf_max, cdf_max))
        mask = _nm.abs(tol * out) < spacing
        if _nm.any(mask):
            params_mask = {key: _nm.broadcast_to(val, mask.shape)[mask] for key, val in params.items()}
            out = _nm.asarray(out)
            out[mask] = self._cdf2_quadrature(x[mask], y[mask], **params_mask)
        return out[()]

    def _cdf2_quadrature(self, x, y, **params):
        return self._quadrature(self._pxf_dispatch, limits=(x, y), params=params)

    @_set_invalid_nan
    def _cdf1(self, x, *, method):
        return self._cdf_dispatch(x, method=method, **self._parameters)

    @_dispatch
    def _cdf_dispatch(self, x, *, method=None, **params):
        if self._overrides("_cdf_formula"):
            method = self._cdf_formula
        elif self._overrides("_logcdf_formula"):
            method = self._cdf_logexp
        elif self._overrides("_ccdf_formula"):
            method = self._cdf_complement_safe
        else:
            method = self._cdf_quadrature
        return method

    def _cdf_formula(self, x, **params):
        raise NotImplementedError(self._not_implemented)

    def _cdf_logexp(self, x, **params):
        return _nm.exp(self._logcdf_dispatch(x, **params))

    def _cdf_complement(self, x, **params):
        return 1 - self._ccdf_dispatch(x, **params)

    def _cdf_complement_safe(self, x, **params):
        ccdf = self._ccdf_dispatch(x, **params)
        out = 1 - ccdf
        eps = _nm.finfo(self._dtype).eps
        tol = self.tol if not _isnull(self.tol) else _nm.sqrt(eps)
        mask = tol * out < _nm.spacing(ccdf)
        if _nm.any(mask):
            params_mask = {key: _nm.broadcast_to(val, mask.shape)[mask] for key, val in params.items()}
            out = _nm.asarray(out)
            out[mask] = self._cdf_quadrature(x[mask], **params_mask)
        return out[()]

    def _cdf_quadrature(self, x, **params):
        a, _ = self._support(**params)
        return self._quadrature(self._pxf_dispatch, limits=(a, x), params=params)

    def logccdf(self, x, y=None, /, *, method=None):
        """The logarithm of ``ccdf``."""

        if y is None:
            return self._logccdf1(x, method=method)
        else:
            return self._logccdf2(x, y, method=method)

    @_cdf2_input_validation
    def _logccdf2(self, x, y, *, method):
        return self._logccdf2_dispatch(x, y, method=method, **self._parameters)

    @_dispatch
    def _logccdf2_dispatch(self, x, y, *, method=None, **params):
        if self._overrides("_logccdf2_formula"):
            method = self._logccdf2_formula
        else:
            method = self._logccdf2_addition
        return method

    def _logccdf2_formula(self, x, y, **params):
        raise NotImplementedError(self._not_implemented)

    def _logccdf2_addition(self, x, y, **params):
        logcdf_x = self._logcdf_dispatch(x, **params)
        logccdf_y = self._logccdf_dispatch(y, **params)
        return special.logsumexp([logcdf_x, logccdf_y], axis=0)

    @_set_invalid_nan
    def _logccdf1(self, x, *, method=None):
        return self._logccdf_dispatch(x, method=method, **self._parameters)

    @_dispatch
    def _logccdf_dispatch(self, x, method=None, **params):
        if self._overrides("_logccdf_formula"):
            method = self._logccdf_formula
        elif self._overrides("_logcdf_formula"):
            method = self._logccdf_complement
        elif self._overrides("_ccdf_formula"):
            method = self._logccdf_logexp_safe
        else:
            method = self._logccdf_quadrature
        return method

    def _logccdf_formula(self, x, **params):
        raise NotImplementedError(self._not_implemented)

    def _logccdf_complement(self, x, **params):
        return _log1mexp(self._logcdf_dispatch(x, **params))

    def _logccdf_logexp(self, x, **params):
        return _nm.log(self._ccdf_dispatch(x, **params))

    def _logccdf_logexp_safe(self, x, **params):
        out = self._logccdf_logexp(x, **params)
        mask = _nm.isinf(out)
        if _nm.any(mask):
            params_mask = {key: _nm.broadcast_to(val, mask.shape)[mask] for key, val in params.items()}
            out = _nm.asarray(out)
            out[mask] = self._logccdf_quadrature(x[mask], **params_mask)
        return out[()]

    def _logccdf_quadrature(self, x, **params):
        _, b = self._support(**params)
        return self._quadrature(self._logpxf_dispatch, limits=(x, b), params=params, log=True)

    def ccdf(self, x, y=None, /, *, method=None):
        """The probability of a value above ``x``, or outside of ``x`` to ``y``."""

        if y is None:
            return self._ccdf1(x, method=method)
        else:
            return self._ccdf2(x, y, method=method)

    @_cdf2_input_validation
    def _ccdf2(self, x, y, *, method):
        return self._ccdf2_dispatch(x, y, method=method, **self._parameters)

    @_dispatch
    def _ccdf2_dispatch(self, x, y, *, method=None, **params):
        if self._overrides("_ccdf2_formula"):
            method = self._ccdf2_formula
        else:
            method = self._ccdf2_addition
        return method

    def _ccdf2_formula(self, x, y, **params):
        raise NotImplementedError(self._not_implemented)

    def _ccdf2_addition(self, x, y, **params):
        cdf_x = self._cdf_dispatch(x, **params)
        ccdf_y = self._ccdf_dispatch(y, **params)
        return cdf_x + ccdf_y

    @_set_invalid_nan
    def _ccdf1(self, x, *, method):
        return self._ccdf_dispatch(x, method=method, **self._parameters)

    @_dispatch
    def _ccdf_dispatch(self, x, method=None, **params):
        if self._overrides("_ccdf_formula"):
            method = self._ccdf_formula
        elif self._overrides("_logccdf_formula"):
            method = self._ccdf_logexp
        elif self._overrides("_cdf_formula"):
            method = self._ccdf_complement_safe
        else:
            method = self._ccdf_quadrature
        return method

    def _ccdf_formula(self, x, **params):
        raise NotImplementedError(self._not_implemented)

    def _ccdf_logexp(self, x, **params):
        return _nm.exp(self._logccdf_dispatch(x, **params))

    def _ccdf_complement(self, x, **params):
        return 1 - self._cdf_dispatch(x, **params)

    def _ccdf_complement_safe(self, x, **params):
        cdf = self._cdf_dispatch(x, **params)
        out = 1 - cdf
        eps = _nm.finfo(self._dtype).eps
        tol = self.tol if not _isnull(self.tol) else _nm.sqrt(eps)
        mask = tol * out < _nm.spacing(cdf)
        if _nm.any(mask):
            params_mask = {key: _nm.broadcast_to(val, mask.shape)[mask] for key, val in params.items()}
            out = _nm.asarray(out)
            out[mask] = self._ccdf_quadrature(x[mask], **params_mask)
        return out[()]

    def _ccdf_quadrature(self, x, **params):
        _, b = self._support(**params)
        return self._quadrature(self._pxf_dispatch, limits=(x, b), params=params)

    @_set_invalid_nan
    def ilogcdf(self, logp, /, *, method=None):
        """The ``x`` with ``logcdf(x) == logp``."""

        return self._ilogcdf_dispatch(logp, method=method, **self._parameters)

    @_dispatch
    def _ilogcdf_dispatch(self, x, method=None, **params):
        if self._overrides("_ilogcdf_formula"):
            method = self._ilogcdf_formula
        elif self._overrides("_ilogccdf_formula"):
            method = self._ilogcdf_complement
        else:
            method = self._ilogcdf_inversion
        return method

    def _ilogcdf_formula(self, x, **params):
        raise NotImplementedError(self._not_implemented)

    def _ilogcdf_complement(self, x, **params):
        return self._ilogccdf_dispatch(_log1mexp(x), **params)

    def _ilogcdf_inversion(self, x, **params):
        return self._solve_bounded_continuous(self._logcdf_dispatch, x, params=params)

    @_set_invalid_nan
    def icdf(self, p, /, *, method=None):
        """The ``x`` with ``cdf(x) == p``."""

        return self._icdf_dispatch(p, method=method, **self._parameters)

    @_dispatch
    def _icdf_dispatch(self, x, method=None, **params):
        if self._overrides("_icdf_formula"):
            method = self._icdf_formula
        elif self._overrides("_iccdf_formula"):
            method = self._icdf_complement_safe
        else:
            method = self._icdf_inversion
        return method

    def _icdf_formula(self, x, **params):
        raise NotImplementedError(self._not_implemented)

    def _icdf_complement(self, x, **params):
        return self._iccdf_dispatch(1 - x, **params)

    def _icdf_complement_safe(self, x, **params):
        out = self._icdf_complement(x, **params)
        eps = _nm.finfo(self._dtype).eps
        tol = self.tol if not _isnull(self.tol) else _nm.sqrt(eps)
        mask = tol * x < _nm.spacing(1 - x)
        if _nm.any(mask):
            params_mask = {key: _nm.broadcast_to(val, mask.shape)[mask] for key, val in params.items()}
            out = _nm.asarray(out)
            out[mask] = self._icdf_inversion(x[mask], **params_mask)
        return out[()]

    def _icdf_inversion(self, x, **params):
        return self._solve_bounded_continuous(self._cdf_dispatch, x, params=params)

    @_set_invalid_nan
    def ilogccdf(self, logp, /, *, method=None):
        """The ``x`` with ``logccdf(x) == logp``."""

        return self._ilogccdf_dispatch(logp, method=method, **self._parameters)

    @_dispatch
    def _ilogccdf_dispatch(self, x, method=None, **params):
        if self._overrides("_ilogccdf_formula"):
            method = self._ilogccdf_formula
        elif self._overrides("_ilogcdf_formula"):
            method = self._ilogccdf_complement
        else:
            method = self._ilogccdf_inversion
        return method

    def _ilogccdf_formula(self, x, **params):
        raise NotImplementedError(self._not_implemented)

    def _ilogccdf_complement(self, x, **params):
        return self._ilogcdf_dispatch(_log1mexp(x), **params)

    def _ilogccdf_inversion(self, x, **params):
        return self._solve_bounded_continuous(self._logccdf_dispatch, x, params=params)

    @_set_invalid_nan
    def iccdf(self, p, /, *, method=None):
        """The ``x`` with ``ccdf(x) == p``."""

        return self._iccdf_dispatch(p, method=method, **self._parameters)

    @_dispatch
    def _iccdf_dispatch(self, x, method=None, **params):
        if self._overrides("_iccdf_formula"):
            method = self._iccdf_formula
        elif self._overrides("_icdf_formula"):
            method = self._iccdf_complement_safe
        else:
            method = self._iccdf_inversion
        return method

    def _iccdf_formula(self, x, **params):
        raise NotImplementedError(self._not_implemented)

    def _iccdf_complement(self, x, **params):
        return self._icdf_dispatch(1 - x, **params)

    def _iccdf_complement_safe(self, x, **params):
        out = self._iccdf_complement(x, **params)
        eps = _nm.finfo(self._dtype).eps
        tol = self.tol if not _isnull(self.tol) else _nm.sqrt(eps)
        mask = tol * x < _nm.spacing(1 - x)
        if _nm.any(mask):
            params_mask = {key: _nm.broadcast_to(val, mask.shape)[mask] for key, val in params.items()}
            out = _nm.asarray(out)
            out[mask] = self._iccdf_inversion(x[mask], **params_mask)
        return out[()]

    def _iccdf_inversion(self, x, **params):
        return self._solve_bounded_continuous(self._ccdf_dispatch, x, params=params)

    def sample(self, shape=(), *, method=None, rng=None):
        """Random values of the given shape, followed by that of the parameters. ``rng`` may be an engine of
        ``stats.qmc``."""

        sample_shape = (shape,) if not _nm.iterable(shape) else tuple(shape)
        full_shape = sample_shape + self._shape
        rng = default_rng(rng) if not isinstance(rng, qmc.QMCEngine) else rng
        res = self._sample_dispatch(full_shape, method=method, rng=rng, **self._parameters)
        return res.astype(self._dtype, copy=False)

    @_dispatch
    def _sample_dispatch(self, full_shape, *, method, rng, **params):
        if self._overrides("_sample_formula") and not isinstance(rng, qmc.QMCEngine):
            method = self._sample_formula
        else:
            method = self._sample_inverse_transform
        return method

    def _sample_formula(self, full_shape, *, rng, **params):
        raise NotImplementedError(self._not_implemented)

    def _sample_inverse_transform(self, full_shape, *, rng, **params):
        if isinstance(rng, qmc.QMCEngine):
            uniform = self._qmc_uniform(full_shape, qrng=rng, **params)
        else:
            uniform = rng.random(size=full_shape, dtype=self._dtype)
        return self._icdf_dispatch(uniform, **params)

    def _qmc_uniform(self, full_shape, *, qrng, **params):
        sample_shape = full_shape[: len(full_shape) - len(self._shape)]
        n_low_discrepancy = sample_shape[0] if sample_shape else 1
        n_independent = math.prod(full_shape[1:] if sample_shape else full_shape)
        rngs = qrng.rng.spawn(n_independent)
        qrng_class = qrng.__class__
        kwargs = {"d": 1, "scramble": qrng.scramble, "optimization": qrng._optimization}
        if isinstance(qrng, qmc.Sobol):
            kwargs["bits"] = qrng.bits
        uniforms = []
        for rng in rngs:
            qrng = qrng_class(seed=rng, **kwargs)
            uniform = qrng.random(n_low_discrepancy)
            uniform = uniform.reshape(n_low_discrepancy if sample_shape else ())[()]
            uniforms.append(uniform)
        uniform = _nm.moveaxis(_nm.stack(uniforms), -1, 0) if uniforms else _nm.asarray([])
        return uniform.reshape(full_shape)

    @cached_property
    def _moment_methods(self):
        return {"cache", "formula", "transform", "normalize", "general", "quadrature"}

    @cached_property
    def _lmoment_methods(self):
        return {"cache", "formula", "general", "order_statistics", "quadrature_icdf"}

    @property
    def _zero(self):
        return self._constants()[0]

    @property
    def _one(self):
        return self._constants()[1]

    def _constants(self):
        if self._constant_cache is not None:
            return self._constant_cache
        constants = self._preserve_type([0, 1])
        if self.cache_policy != _NO_CACHE:
            self._constant_cache = constants
        return constants

    @_set_invalid_nan_property
    def moment(self, order=1, kind="raw", *, method=None):
        """The moment of an order: ``kind`` is ``'raw'``, ``'central'`` or ``'standardized'``."""

        kinds = {"raw": self._moment_raw, "central": self._moment_central, "standardized": self._moment_standardized}
        order = self._validate_order(order)
        kind = self._validate_kind(kind, kinds)
        moment_kind = kinds[kind]
        return moment_kind(order, method=method)

    def _moment_raw(self, order=1, *, method=None):
        methods = self._moment_methods if method is None else {method}
        return self._moment_raw_dispatch(order, methods=methods, **self._parameters)

    def _moment_raw_dispatch(self, order, *, methods, **params):
        moment = None
        if "cache" in methods:
            moment = self._moment_raw_cache.get(order, None)
        if moment is None and "formula" in methods:
            moment = self._moment_raw_formula(order, **params)
        if moment is None and "transform" in methods and order > 1:
            moment = self._moment_raw_transform(order, **params)
        if moment is None and "general" in methods:
            moment = self._moment_raw_general(order, **params)
        if moment is None and "quadrature" in methods:
            moment = self._moment_from_pxf(order, center=self._zero, **params)
        if moment is None and "quadrature_icdf" in methods:
            moment = self._moment_integrate_icdf(order, center=self._zero, **params)
        if moment is not None and self.cache_policy != _NO_CACHE:
            self._moment_raw_cache[order] = moment
        return moment

    def _moment_raw_formula(self, order, **params):
        return None

    def _moment_raw_transform(self, order, **params):
        central_moments = []
        for i in range(int(order) + 1):
            methods = {"cache", "formula", "normalize", "general"}
            moment_i = self._moment_central_dispatch(order=i, methods=methods, **params)
            if moment_i is None:
                return None
            central_moments.append(moment_i)
        mean_methods = {"cache", "formula", "quadrature"}
        mean = self._moment_raw_dispatch(self._one, methods=mean_methods, **params)
        if mean is None:
            return None
        moment = self._moment_transform_center(order, central_moments, mean, self._zero)
        return moment

    def _moment_raw_general(self, order, **params):
        return self._one if order == 0 else None

    def _moment_central(self, order=1, *, method=None):
        methods = self._moment_methods if method is None else {method}
        return self._moment_central_dispatch(order, methods=methods, **self._parameters)

    def _moment_central_dispatch(self, order, *, methods, **params):
        moment = None
        if "cache" in methods:
            moment = self._moment_central_cache.get(order, None)
        if moment is None and "formula" in methods:
            moment = self._moment_central_formula(order, **params)
        if moment is None and "transform" in methods:
            moment = self._moment_central_transform(order, **params)
        if moment is None and "normalize" in methods and order > 2:
            moment = self._moment_central_normalize(order, **params)
        if moment is None and "general" in methods:
            moment = self._moment_central_general(order, **params)
        if moment is None and "quadrature" in methods:
            mean = self._moment_raw_dispatch(self._one, **params, methods=self._moment_methods)
            moment = self._moment_from_pxf(order, center=mean, **params)
        if moment is None and "quadrature_icdf" in methods:
            mean = self._moment_raw_dispatch(self._one, **params, methods=self._moment_methods)
            moment = self._moment_integrate_icdf(order, center=mean, **params)
        if moment is not None and self.cache_policy != _NO_CACHE:
            self._moment_central_cache[order] = moment
        return moment

    def _moment_central_formula(self, order, **params):
        return None

    def _moment_central_transform(self, order, **params):
        raw_moments = []
        for i in range(int(order) + 1):
            methods = {"cache", "formula", "general"}
            moment_i = self._moment_raw_dispatch(order=i, methods=methods, **params)
            if moment_i is None:
                return None
            raw_moments.append(moment_i)
        mean_methods = self._moment_methods
        mean = self._moment_raw_dispatch(self._one, methods=mean_methods, **params)
        moment = self._moment_transform_center(order, raw_moments, self._zero, mean)
        return moment

    def _moment_central_normalize(self, order, **params):
        methods = {"cache", "formula", "general"}
        standard_moment = self._moment_standardized_dispatch(order, **params, methods=methods)
        if standard_moment is None:
            return None
        var = self._moment_central_dispatch(2, methods=self._moment_methods, **params)
        return standard_moment * var ** (order / 2)

    def _moment_central_general(self, order, **params):
        general_central_moments = {0: self._one, 1: self._zero}
        return general_central_moments.get(order, None)

    def _moment_standardized(self, order=1, *, method=None):
        methods = self._moment_methods if method is None else {method}
        return self._moment_standardized_dispatch(order, methods=methods, **self._parameters)

    def _moment_standardized_dispatch(self, order, *, methods, **params):
        moment = None
        if "cache" in methods:
            moment = self._moment_standardized_cache.get(order, None)
        if moment is None and "formula" in methods:
            moment = self._moment_standardized_formula(order, **params)
        if moment is None and "normalize" in methods:
            moment = self._moment_standardized_normalize(order, False, **params)
        if moment is None and "general" in methods:
            moment = self._moment_standardized_general(order, **params)
        if moment is None and "normalize" in methods:
            moment = self._moment_standardized_normalize(order, True, **params)
        if moment is not None and self.cache_policy != _NO_CACHE:
            self._moment_standardized_cache[order] = moment
        return moment

    def _moment_standardized_formula(self, order, **params):
        return None

    def _moment_standardized_normalize(self, order, use_quadrature, **params):
        methods = {"quadrature"} if use_quadrature else {"cache", "formula", "transform"}
        central_moment = self._moment_central_dispatch(order, **params, methods=methods)
        if central_moment is None:
            return None
        var = self._moment_central_dispatch(2, methods=self._moment_methods, **params)
        return central_moment / var ** (order / 2)

    def _moment_standardized_general(self, order, **params):
        general_standard_moments = {0: self._one, 1: self._zero, 2: self._one}
        return general_standard_moments.get(order, None)

    def _moment_from_pxf(self, order, center, **params):
        def integrand(x, order, center, **params):
            pxf = self._pxf_dispatch(x, **params)
            return pxf * (x - center) ** order

        return self._quadrature(integrand, args=(order, center), params=params)

    def _moment_integrate_icdf(self, order, center, **params):
        def integrand(x, order, center, **params):
            x = self._icdf_dispatch(x, **params)
            return (x - center) ** order

        return self._quadrature(integrand, limits=(0.0, 1.0), args=(order, center), params=params)

    def _moment_transform_center(self, order, moment_as, a, b):
        a, b, *moment_as = _nm.broadcast_arrays(a, b, *moment_as)
        n = order
        i = _nm.arange(n + 1).reshape([-1] + [1] * a.ndim)  # orthogonal to other axes
        i = self._preserve_type(i)
        n_choose_i = special.binom(n, i)
        with _nm.errstate(invalid="ignore"):  # can happen with infinite moment
            moment_b = _nm.sum(n_choose_i * moment_as * (a - b) ** (n - i), axis=0)
        return moment_b

    @_set_invalid_nan_property
    def lmoment(self, order=1, *, standardize=True, method=None):
        """The L-moment of an order, or with ``standardize`` its ratio to the second one."""

        order = self._validate_order(order, fname="lmoment", min_order=1)
        return self._lmoment(order, standardize=standardize, method=method)

    def _lmoment(self, order, *, standardize, method):
        methods = self._lmoment_methods if method is None else {method}
        lmoment = self._lmoment_dispatch(order, methods=methods, **self._parameters)
        if lmoment is None:
            return None
        if standardize and order >= 3 and lmoment is not None:
            lscale = self._lmoment_dispatch(2, methods=methods, **self._parameters)
            if lscale is None:
                return None
            lmoment = lmoment / lscale
        return lmoment

    def _lmoment_dispatch(self, order, *, methods, **params):
        lmoment = None
        if "cache" in methods:
            lmoment = self._lmoment_cache.get(order, None)
        if lmoment is None and "formula" in methods:
            lmoment = self._lmoment_formula(order, **params)
        if lmoment is None and "general" in methods:
            lmoment = self._lmoment_general(order, **params)
        if (
            lmoment is None
            and "quadrature_icdf" in methods
            and (self._overrides("_icdf_formula") or self._overrides("_iccdf_formula"))
        ):
            lmoment = self._lmoment_integrate_icdf(order, **params)
        if lmoment is None and "order_statistics" in methods:
            lmoment = self._lmoment_from_order_statistics(order, **params)
        if lmoment is None and "quadrature_icdf" in methods:
            lmoment = self._lmoment_integrate_icdf(order, **params)
        if lmoment is not None and self.cache_policy != _NO_CACHE:
            self._lmoment_cache[order] = lmoment
        return lmoment

    def _lmoment_formula(self, order, **params):
        return None

    def _lmoment_general(self, order, **params):
        return self.mean() if order == 1 else None

    def _lmoment_from_order_statistics(self, order, **params):
        k = _nm.arange(order)
        k = k.reshape((1,) * (self._ndim + 1 - k.ndim) + k.shape).T
        E = order_statistic(self, r=order - k, n=order).mean()
        bc = special.binom(order - 1, k)
        return _nm.sum((-1) ** k * bc * E, axis=0) / order

    def _lmoment_integrate_icdf(self, order, **params):
        def integrand(p, **params):
            x = self._icdf_dispatch(p, **params)
            P = special.eval_sh_legendre(order - 1, p)
            return x * P

        return self._quadrature(integrand, limits=(0.0, 1.0), params=params)

    def plot(self, x="x", y=None, *, t=None, ax=None):
        """A plot of a function of the variable with Matplotlib."""

        discrete = isinstance(self, DiscreteDistribution)
        t_is_quantile = {"x", "icdf", "iccdf", "ilogcdf", "ilogccdf"}
        t_is_probability = {"cdf", "ccdf", "logcdf", "logccdf"}
        valid_t = t_is_quantile.union(t_is_probability)
        valid_xy = valid_t.union({"pdf", "logpdf", "pmf", "logpmf"})
        y_default = "pmf" if discrete else "pdf"
        y = y_default if y is None else y
        ndim = self._ndim
        x_name, y_name = x, y
        t_name = "cdf" if t is None else t[0]
        a, b = self.support()
        tliml_default = 0 if _nm.all(_nm.isfinite(a)) else 0.0005
        tliml = tliml_default if t is None else t[1]
        tlimr_default = 1 if _nm.all(_nm.isfinite(b)) else 0.9995
        tlimr = tlimr_default if t is None else t[2]
        tlim = _nm.asarray([tliml, tlimr])
        tlim = tlim[:, _nm.newaxis] if ndim else tlim
        message = f'Argument `t` of `{self.__class__.__name__}.plot` "must be one of {valid_t}'
        if t_name not in valid_t:
            raise ValueError(message)
        message = f'Argument `x` of `{self.__class__.__name__}.plot` "must be one of {valid_xy}'
        if x_name not in valid_xy:
            raise ValueError(message)
        message = f'Argument `y` of `{self.__class__.__name__}.plot` "must be one of {valid_xy}'
        if y_name not in valid_xy:
            raise ValueError(message)
        message = (
            f"`{self.__class__.__name__}.plot` was called on a random "
            "variable with at least one invalid shape parameters. When "
            "a parameter is invalid, no plot can be shown."
        )
        if self._any_invalid:
            raise ValueError(message)
        message = "To use `plot`, distribution parameters must be scalars or arrays with one or fewer dimensions."
        if ndim > 1:
            raise ValueError(message)
        try:
            import matplotlib.pyplot as plt
        except ModuleNotFoundError as exc:
            message = f"`matplotlib` must be installed to use `{self.__class__.__name__}.plot`."
            raise ModuleNotFoundError(message) from exc
        ax = plt.gca() if ax is None else ax
        qlim = tlim if t_name in t_is_quantile else getattr(self, "i" + t_name)(tlim)
        message = (
            f"`{self.__class__.__name__}.plot` received invalid input for `t`: "
            f"calling {'i' + t_name}({tlim}) produced {qlim}."
        )
        if not _nm.all(_nm.isfinite(qlim)):
            raise ValueError(message)
        if discrete and x_name in t_is_quantile:
            q = _nm.arange(_nm.min(qlim[0]), _nm.max(qlim[1]) + 1)
            q = q[:, _nm.newaxis] if ndim else q
        else:
            grid = _nm.linspace(0, 1, 300)
            grid = grid[:, _nm.newaxis] if ndim else grid
            q = qlim[0] + (qlim[1] - qlim[0]) * grid
            q = _nm.round(q) if discrete else q
        x = q if x_name in t_is_quantile else getattr(self, x_name)(q)
        y = q if y_name in t_is_quantile else getattr(self, y_name)(q)
        x, y = _nm.broadcast_arrays(x.T, _nm.atleast_2d(y.T))
        for xi, yi in zip(x, y):  # plot is vectorized, but bar/step don't seem to be
            if discrete and x_name in t_is_quantile and y_name == "pmf":
                ax.bar(xi, yi, alpha=_nm.sqrt(1 / y.shape[0]))  # alpha heuristic
            elif discrete and x_name in t_is_quantile:
                values = yi
                edges = _nm.concatenate((xi, [xi[-1] + 1]))
                ax.stairs(values, edges, baseline=None)
            else:
                ax.plot(xi, yi)
        ax.set_xlabel(f"${x_name}$")
        ax.set_ylabel(f"${y_name}$")
        ax.set_title(str(self))
        if len(self._parameters):
            label = []
            parameters = self._parameterization.parameters
            param_names = list(parameters)
            param_arrays = [_nm.atleast_1d(self._parameters[pname]) for pname in param_names]
            for param_vals in zip(*param_arrays):
                assignments = [f"${parameters[name].symbol}$ = {val:.4g}" for name, val in zip(param_names, param_vals)]
                label.append(", ".join(assignments))
            ax.legend(label)
        return ax


class ContinuousDistribution(UnivariateDistribution):
    """A random variable with a density."""

    def _overrides(self, method_name):
        if method_name in {"_logpmf_formula", "_pmf_formula"}:
            return True
        return super()._overrides(method_name)

    def _pmf_formula(self, x, **params):
        return _nm.zeros_like(x)

    def _logpmf_formula(self, x, **params):
        return _nm.full_like(x, -_nm.inf)

    def _pxf_dispatch(self, x, *, method=None, **params):
        return self._pdf_dispatch(x, method=method, **params)

    def _logpxf_dispatch(self, x, *, method=None, **params):
        return self._logpdf_dispatch(x, method=method, **params)

    def _solve_bounded_continuous(self, func, p, params, xatol=None):
        return self._solve_bounded(func, p, params=params, xatol=xatol).x


class DiscreteDistribution(UnivariateDistribution):
    """A random variable of isolated values."""

    def _overrides(self, method_name):
        if method_name in {"_logpdf_formula", "_pdf_formula"}:
            return True
        return super()._overrides(method_name)

    def _logpdf_formula(self, x, **params):
        if params:
            p = next(iter(params.values()))
            nan_result = _nm.isnan(x) | _nm.isnan(p)
        else:
            nan_result = _nm.isnan(x)
        return _nm.where(nan_result, _nm.nan, _nm.inf)

    def _pdf_formula(self, x, **params):
        if params:
            p = next(iter(params.values()))
            nan_result = _nm.isnan(x) | _nm.isnan(p)
        else:
            nan_result = _nm.isnan(x)
        return _nm.where(nan_result, _nm.nan, _nm.inf)

    def _pxf_dispatch(self, x, *, method=None, **params):
        return self._pmf_dispatch(x, method=method, **params)

    def _logpxf_dispatch(self, x, *, method=None, **params):
        return self._logpmf_dispatch(x, method=method, **params)

    def _cdf_quadrature(self, x, **params):
        return super()._cdf_quadrature(_nm.floor(x), **params)

    def _logcdf_quadrature(self, x, **params):
        return super()._logcdf_quadrature(_nm.floor(x), **params)

    def _ccdf_quadrature(self, x, **params):
        return super()._ccdf_quadrature(_nm.floor(x + 1), **params)

    def _logccdf_quadrature(self, x, **params):
        return super()._logccdf_quadrature(_nm.floor(x + 1), **params)

    def _cdf2(self, x, y, *, method):
        raise NotImplementedError(
            "Two argument cdf functions are currently only supported for continuous distributions."
        )

    def _ccdf2(self, x, y, *, method):
        raise NotImplementedError(
            "Two argument cdf functions are currently only supported for continuous distributions."
        )

    def _logcdf2(self, x, y, *, method):
        raise NotImplementedError(
            "Two argument cdf functions are currently only supported for continuous distributions."
        )

    def _logccdf2(self, x, y, *, method):
        raise NotImplementedError(
            "Two argument cdf functions are currently only supported for continuous distributions."
        )

    def _lmoment(self, order, *, standardize, method):
        raise NotImplementedError("L-moments are currently available only for continuous distributions.")

    def _solve_bounded_discrete(self, func, p, params, comp):
        res = self._solve_bounded(func, p, params=params, xatol=0.9)
        x = _nm.asarray(_nm.floor(res.bracket[-1]))
        mask = res.f_x == 0
        x[mask] = _nm.floor(res.x[mask])
        f = func(x, **params)
        x = _nm.where(comp(f, p), x, x + 1.0)
        x[_nm.isnan(f)] = _nm.nan  # needed? why would func(x) be NaN within support?
        return x

    def _base_discrete_inversion(self, p, func, comp, /, **params):
        xmin, xmax = self._support(**params)
        p, xmin, _ = _nm.broadcast_arrays(p, xmin, xmax)
        mask = comp(func(xmin, **params), p)

        def f1(p, *args):
            return self._solve_bounded_discrete(func, p, params=dict(zip(params.keys(), args)), comp=comp)

        x = _apply_where(~mask, (p, *params.values()), f1, fill_value=xmin)
        x[_nm.isnan(p)] = _nm.nan
        return x[()]

    def _icdf_inversion(self, x, **params):
        return self._base_discrete_inversion(x, self._cdf_dispatch, _nm.greater_equal, **params)

    def _ilogcdf_inversion(self, x, **params):
        return self._base_discrete_inversion(x, self._logcdf_dispatch, _nm.greater_equal, **params)

    def _iccdf_inversion(self, x, **params):
        return self._base_discrete_inversion(x, self._ccdf_dispatch, _nm.less_equal, **params)

    def _ilogccdf_inversion(self, x, **params):
        return self._base_discrete_inversion(x, self._logccdf_dispatch, _nm.less_equal, **params)

    def _mode_optimization(self, **params):
        x = super()._mode_optimization(xatol=0.5, **params)
        low, high = self.support()
        xl, xr = _nm.floor(x), _nm.ceil(x)
        nearest = _nm.round(x)
        xo = _nm.clip(nearest + _nm.copysign(1, nearest - x), low, high)
        x = _nm.stack([xl, xo, xr])
        idx = _nm.argmax(self._pmf_dispatch(x, **params), axis=0)
        return _nm.choose(idx, [xl, xo, xr])

    def _logentropy_quadrature(self, **params):
        def logintegrand(x, **params):
            logpmf = self._logpmf_dispatch(x, **params)
            return _nm.where(_nm.isfinite(logpmf), logpmf + _nm.log(-logpmf), -_nm.inf)

        return self._quadrature(logintegrand, params=params, log=True)


_distribution_names = {
    "argus": "ARGUS",
    "betaprime": "BetaPrime",
    "chi2": "ChiSquared",
    "crystalball": "CrystalBall",
    "dgamma": "DoubleGamma",
    "dweibull": "DoubleWeibull",
    "expon": "Exponential",
    "exponnorm": "ExponentiallyModifiedNormal",
    "exponweib": "ExponentialWeibull",
    "exponpow": "ExponentialPower",
    "fatiguelife": "FatigueLife",
    "foldcauchy": "FoldedCauchy",
    "foldnorm": "FoldedNormal",
    "genlogistic": "GeneralizedLogistic",
    "gennorm": "GeneralizedNormal",
    "genpareto": "GeneralizedPareto",
    "genexpon": "GeneralizedExponential",
    "genextreme": "GeneralizedExtremeValue",
    "gausshyper": "GaussHypergeometric",
    "gengamma": "GeneralizedGamma",
    "genhalflogistic": "GeneralizedHalfLogistic",
    "geninvgauss": "GeneralizedInverseGaussian",
    "gumbel_r": "Gumbel",
    "gumbel_l": "ReflectedGumbel",
    "halfcauchy": "HalfCauchy",
    "halflogistic": "HalfLogistic",
    "halfnorm": "HalfNormal",
    "halfgennorm": "HalfGeneralizedNormal",
    "hypsecant": "HyperbolicSecant",
    "invgamma": "InverseGammma",
    "invgauss": "InverseGaussian",
    "invweibull": "InverseWeibull",
    "irwinhall": "IrwinHall",
    "jf_skew_t": "JonesFaddySkewT",
    "johnsonsb": "JohnsonSB",
    "johnsonsu": "JohnsonSU",
    "ksone": "KSOneSided",
    "kstwo": "KSTwoSided",
    "kstwobign": "KSTwoSidedAsymptotic",
    "laplace_asymmetric": "LaplaceAsymmetric",
    "levy_l": "LevyLeft",
    "levy_stable": "LevyStable",
    "loggamma": "ExpGamma",  # really the Exponential Gamma Distribution
    "loglaplace": "LogLaplace",
    "lognorm": "LogNormal",
    "loguniform": "LogUniform",
    "ncx2": "NoncentralChiSquared",
    "nct": "NoncentralT",
    "norm": "Normal",
    "norminvgauss": "NormalInverseGaussian",
    "powerlaw": "PowerLaw",
    "powernorm": "PowerNormal",
    "rdist": "R",
    "rel_breitwigner": "RelativisticBreitWigner",
    "recipinvgauss": "ReciprocalInverseGaussian",
    "reciprocal": "LogUniform",
    "semicircular": "SemiCircular",
    "skewcauchy": "SkewCauchy",
    "skewnorm": "SkewNormal",
    "studentized_range": "StudentizedRange",
    "t": "StudentT",
    "trapezoid": "Trapezoidal",
    "triang": "Triangular",
    "truncexpon": "TruncatedExponential",
    "truncnorm": "TruncatedNormal",
    "truncpareto": "TruncatedPareto",
    "truncweibull_min": "TruncatedWeibull",
    "tukeylambda": "TukeyLambda",
    "vonmises_line": "VonMisesLine",
    "weibull_min": "Weibull",
    "weibull_max": "ReflectedWeibull",
    "wrapcauchy": "WrappedCauchyLine",
    "betabinom": "BetaBinomial",
    "betanbinom": "BetaNegativeBinomial",
    "dlaplace": "LaplaceDiscrete",
    "geom": "Geometric",
    "hypergeom": "Hypergeometric",
    "logser": "LogarithmicSeries",
    "nbinom": "NegativeBinomial",
    "nchypergeom_fisher": "NoncentralHypergeometricFisher",
    "nchypergeom_wallenius": "NoncentralHypergeometricWallenius",
    "nhypergeom": "NegativeHypergeometric",
    "poisson_binom": "PoissonBinomial",
    "randint": "UniformDiscrete",
    "yulesimon": "YuleSimon",
    "zipf": "Zeta",
}


def make_distribution(dist):
    """A class of random variables from a distribution of ``rv_continuous`` or ``rv_discrete``, or from an
    object that describes one (``__make_distribution_version__``).
    """
    from ... import stats

    if dist in {
        stats.levy_stable,
        stats.vonmises,
        stats.hypergeom,
        stats.nchypergeom_fisher,
        stats.nchypergeom_wallenius,
        stats.poisson_binom,
    }:
        raise NotImplementedError(f"`{dist.name}` is not supported.")
    if isinstance(dist, stats.rv_continuous | stats.rv_discrete):
        return _make_distribution_rv_generic(dist)
    elif getattr(dist, "__make_distribution_version__", "0.0.0") >= "1.16.0":
        return _make_distribution_custom(dist)
    else:
        message = (
            "The argument must be an instance of `rv_continuous`, "
            "`rv_discrete`, or an instance of a class with attribute "
            "`__make_distribution_version__ >= 1.16`."
        )
        raise ValueError(message)


def _make_distribution_rv_generic(dist):
    from ... import stats

    parameters = []
    names = []
    support = getattr(dist, "_support", (dist.a, dist.b))
    for shape_info in dist._shape_info():
        domain = _RealInterval(endpoints=shape_info.endpoints, inclusive=shape_info.inclusive)
        param = _RealParameter(shape_info.name, domain=domain)
        parameters.append(param)
        names.append(shape_info.name)
    repr_str = _distribution_names.get(dist.name, dist.name.capitalize())
    if isinstance(dist, stats.rv_continuous):
        old_class, new_class = stats.rv_continuous, ContinuousDistribution
    else:
        old_class, new_class = stats.rv_discrete, DiscreteDistribution

    def _overrides(method_name):
        return getattr(dist.__class__, method_name, None) is not getattr(old_class, method_name, None)

    if _overrides("_get_support"):

        def left(**parameter_values):
            a, _ = dist._get_support(**parameter_values)
            return _nm.asarray(a)[()]

        def right(**parameter_values):
            _, b = dist._get_support(**parameter_values)
            return _nm.asarray(b)[()]

        endpoints = (left, right)
    else:
        endpoints = support
    _x_support = _RealInterval(endpoints=endpoints, inclusive=(True, True))
    _x_param = _RealParameter("x", domain=_x_support, typical=(-1, 1))

    class CustomDistribution(new_class):
        _parameterizations = [_Parameterization(*parameters)] if parameters else []
        _variable = _x_param
        __class_getitem__ = None

        def __repr__(self):
            s = super().__repr__()
            return s.replace("CustomDistribution", repr_str)

        def __str__(self):
            s = super().__str__()
            return s.replace("CustomDistribution", repr_str)

    def _sample_formula(self, full_shape=(), *, rng=None, **kwargs):
        return dist._rvs(size=full_shape, random_state=rng, **kwargs)

    def _moment_raw_formula(self, order, **kwargs):
        return dist._munp(int(order), **kwargs)

    def _moment_raw_formula_1(self, order, **kwargs):
        if order != 1:
            return None
        return dist._stats(**kwargs)[0]

    def _moment_central_formula(self, order, **kwargs):
        if order != 2:
            return None
        return dist._stats(**kwargs)[1]

    def _moment_standard_formula(self, order, **kwargs):
        if order == 3:
            if dist._stats_has_moments:
                kwargs["moments"] = "s"
            return dist._stats(**kwargs)[int(order - 1)]
        elif order == 4:
            if dist._stats_has_moments:
                kwargs["moments"] = "k"
            k = dist._stats(**kwargs)[int(order - 1)]
            return k if k is None else k + 3
        else:
            return None

    methods = {
        "_logpdf": "_logpdf_formula",
        "_pdf": "_pdf_formula",
        "_logpmf": "_logpmf_formula",
        "_pmf": "_pmf_formula",
        "_logcdf": "_logcdf_formula",
        "_cdf": "_cdf_formula",
        "_logsf": "_logccdf_formula",
        "_sf": "_ccdf_formula",
        "_ppf": "_icdf_formula",
        "_isf": "_iccdf_formula",
        "_entropy": "_entropy_formula",
        "_median": "_median_formula",
    }
    skip_override = {"norminvgauss": {"_sf", "_isf"}}
    for old_method, new_method in methods.items():
        if dist.name in skip_override and old_method in skip_override[dist.name]:
            continue
        method = getattr(dist.__class__, old_method, None)
        super_method = getattr(old_class, old_method, None)
        if method is not super_method:
            setattr(CustomDistribution, new_method, getattr(dist, old_method))
    if _overrides("_munp"):
        CustomDistribution._moment_raw_formula = _moment_raw_formula
    if _overrides("_rvs"):
        CustomDistribution._sample_formula = _sample_formula
    if _overrides("_stats"):
        CustomDistribution._moment_standardized_formula = _moment_standard_formula
        if not _overrides("_munp"):
            CustomDistribution._moment_raw_formula = _moment_raw_formula_1
            CustomDistribution._moment_central_formula = _moment_central_formula
    CustomDistribution.__doc__ = (
        f"{repr_str}, a distribution of one variable.{_generate_domain_support(CustomDistribution)}"
    )
    return CustomDistribution


def _get_domain_info(info):
    domain_info = {"endpoints": info} if isinstance(info, tuple) else info
    typical = domain_info.pop("typical", None)
    return domain_info, typical


def _make_distribution_custom(dist):
    dist_parameters = dist.parameters if isinstance(dist.parameters, tuple) else (dist.parameters,)
    parameterizations = []
    for parameterization in dist_parameters:
        parameters = []
        for name, info in parameterization.items():
            domain_info, typical = _get_domain_info(info)
            domain = _RealInterval(**domain_info)
            param = _RealParameter(name, domain=domain, typical=typical)
            parameters.append(param)
        if parameters:
            parameterizations.append(_Parameterization(*parameters))
    domain_info, typical = _get_domain_info(dist.support)
    _x_support = _RealInterval(**domain_info)
    _x_param = _RealParameter("x", domain=_x_support, typical=typical)
    repr_str = dist.__class__.__name__

    class CustomDistribution(ContinuousDistribution):
        _parameterizations = parameterizations
        _variable = _x_param

        def __repr__(self):
            s = super().__repr__()
            return s.replace("CustomDistribution", repr_str)

        def __str__(self):
            s = super().__str__()
            return s.replace("CustomDistribution", repr_str)

    methods = {
        "sample",
        "logentropy",
        "entropy",
        "median",
        "mode",
        "logpdf",
        "pdf",
        "logcdf2",
        "logcdf",
        "cdf2",
        "cdf",
        "logccdf2",
        "logccdf",
        "ccdf2",
        "ccdf",
        "ilogcdf",
        "icdf",
        "ilogccdf",
        "iccdf",
        "lmoment",
    }
    for method in methods:
        if hasattr(dist, method):
            new_method = f"_{method}_formula"
            setattr(CustomDistribution, new_method, getattr(dist, method))
    if hasattr(dist, "moment"):

        def _moment_raw_formula(self, order, **kwargs):
            return dist.moment(order, kind="raw", **kwargs)

        def _moment_central_formula(self, order, **kwargs):
            return dist.moment(order, kind="central", **kwargs)

        def _moment_standardized_formula(self, order, **kwargs):
            return dist.moment(order, kind="standardized", **kwargs)

        CustomDistribution._moment_raw_formula = _moment_raw_formula
        CustomDistribution._moment_central_formula = _moment_central_formula
        CustomDistribution._moment_standardized_formula = _moment_standardized_formula
    if hasattr(dist, "process_parameters"):
        CustomDistribution._process_parameters = dist.process_parameters
    CustomDistribution.__doc__ = (
        f"{repr_str}, a distribution of one variable.{_generate_domain_support(CustomDistribution)}"
    )
    return CustomDistribution


def _shift_scale_distribution_function_2arg(func):
    def wrapped(self, x, y, *args, loc, scale, sign, **kwargs):
        item = func.__name__
        f = getattr(self._dist, item)
        xt = self._transform(x, loc, scale)
        yt = self._transform(y, loc, scale)
        fxy = f(xt, yt, *args, **kwargs)
        fyx = f(yt, xt, *args, **kwargs)
        return _nm.real_if_close(_nm.where(sign, fxy, fyx))[()]

    return wrapped


def _shift_scale_distribution_function(func):
    citem = {
        "_logcdf_dispatch": "_logccdf_dispatch",
        "_cdf_dispatch": "_ccdf_dispatch",
        "_logccdf_dispatch": "_logcdf_dispatch",
        "_ccdf_dispatch": "_cdf_dispatch",
    }

    def wrapped(self, x, *args, loc, scale, sign, **kwargs):
        item = func.__name__
        f = getattr(self._dist, item)
        cf = getattr(self._dist, citem[item])
        xt = self._transform(x, loc, scale)
        fx = f(xt, *args, **kwargs)
        cfx = cf(xt, *args, **kwargs)
        return _nm.where(sign, fx, cfx)[()]

    return wrapped


def _shift_scale_inverse_function(func):
    citem = {
        "_ilogcdf_dispatch": "_ilogccdf_dispatch",
        "_icdf_dispatch": "_iccdf_dispatch",
        "_ilogccdf_dispatch": "_ilogcdf_dispatch",
        "_iccdf_dispatch": "_icdf_dispatch",
    }

    def wrapped(self, p, *args, loc, scale, sign, **kwargs):
        item = func.__name__
        f = getattr(self._dist, item)
        cf = getattr(self._dist, citem[item])
        fx = self._itransform(f(p, *args, **kwargs), loc, scale)
        cfx = self._itransform(cf(p, *args, **kwargs), loc, scale)
        return _nm.where(sign, fx, cfx)[()]

    return wrapped


class TransformedDistribution(ContinuousDistribution):
    """A function of another random variable."""

    def __init__(self, X, /, *args, **kwargs):
        if not isinstance(X, ContinuousDistribution):
            message = "Transformations are currently only supported for continuous RVs."
            raise NotImplementedError(message)
        self._copy_parameterization()
        self._variable = X._variable
        self._dist = X
        if X._parameterization:
            dist_parameters = X._parameterization.parameters
            set_params = set(dist_parameters)
            if not self._parameterizations:
                self._parameterizations.append(_Parameterization())
            for parameterization in self._parameterizations:
                if set_params.intersection(parameterization.parameters):
                    message = (
                        f"One or more of the parameters of {X} has "
                        "the same name as a parameter of "
                        f"{self.__class__.__name__}. Name collisions "
                        "create ambiguities and are not supported."
                    )
                    raise ValueError(message)
                parameterization.parameters.update(dist_parameters)
        super().__init__(*args, **kwargs)

    def _overrides(self, method_name):
        return self._dist._overrides(method_name) or super()._overrides(method_name)

    def reset_cache(self):
        super().reset_cache()

    def _update_parameters(self, *, validation_policy=None, **params):
        parameters = {}
        parameters.update(self._dist._original_parameters)
        parameters.update(params)
        super()._update_parameters(validation_policy=validation_policy, **parameters)

    def _process_parameters(self, **params):
        return self._dist._process_parameters(**params)

    def __repr__(self):
        raise NotImplementedError()

    def __str__(self):
        raise NotImplementedError()


class TruncatedDistribution(TransformedDistribution):
    """A random variable on condition that it lies between ``lb`` and ``ub``."""

    _lb_domain = _RealInterval(endpoints=(-inf, "ub"), inclusive=(True, False))
    _lb_param = _RealParameter("lb", symbol=r"b_l", domain=_lb_domain, typical=(0.1, 0.2))
    _ub_domain = _RealInterval(endpoints=("lb", inf), inclusive=(False, True))
    _ub_param = _RealParameter("ub", symbol=r"b_u", domain=_ub_domain, typical=(0.8, 0.9))
    _parameterizations = [
        _Parameterization(_lb_param, _ub_param),
        _Parameterization(_lb_param),
        _Parameterization(_ub_param),
    ]

    def __init__(self, X, /, *args, lb=-_nm.inf, ub=_nm.inf, **kwargs):
        super().__init__(X, *args, lb=lb, ub=ub, **kwargs)

    def _process_parameters(self, lb=None, ub=None, **params):
        lb = lb if lb is not None else _nm.full_like(lb, -_nm.inf)[()]
        ub = ub if ub is not None else _nm.full_like(ub, _nm.inf)[()]
        parameters = self._dist._process_parameters(**params)
        a, b = self._support(lb=lb, ub=ub, **parameters)
        logmass = self._dist._logcdf2_dispatch(a, b, **parameters)
        parameters.update({"lb": lb, "ub": ub, "_a": a, "_b": b, "logmass": logmass})
        return parameters

    def _support(self, lb, ub, **params):
        a, b = self._dist._support(**params)
        return _nm.maximum(a, lb), _nm.minimum(b, ub)

    def _overrides(self, method_name):
        return False

    def _logpdf_dispatch(self, x, *args, lb, ub, _a, _b, logmass, **params):
        logpdf = self._dist._logpdf_dispatch(x, *args, **params)
        return logpdf - logmass

    def _logcdf_dispatch(self, x, *args, lb, ub, _a, _b, logmass, **params):
        logcdf = self._dist._logcdf2_dispatch(_a, x, *args, **params)
        return logcdf - logmass

    def _logccdf_dispatch(self, x, *args, lb, ub, _a, _b, logmass, **params):
        logccdf = self._dist._logcdf2_dispatch(x, _b, *args, **params)
        return logccdf - logmass

    def _logcdf2_dispatch(self, x, y, *args, lb, ub, _a, _b, logmass, **params):
        logcdf2 = self._dist._logcdf2_dispatch(x, y, *args, **params)
        return logcdf2 - logmass

    def _ilogcdf_dispatch(self, logp, *args, lb, ub, _a, _b, logmass, **params):
        log_Fa = self._dist._logcdf_dispatch(_a, *args, **params)
        logp_adjusted = _nm.logaddexp(log_Fa, logp + logmass)
        return self._dist._ilogcdf_dispatch(logp_adjusted, *args, **params)

    def _ilogccdf_dispatch(self, logp, *args, lb, ub, _a, _b, logmass, **params):
        log_cFb = self._dist._logccdf_dispatch(_b, *args, **params)
        logp_adjusted = _nm.logaddexp(log_cFb, logp + logmass)
        return self._dist._ilogccdf_dispatch(logp_adjusted, *args, **params)

    def _icdf_dispatch(self, p, *args, lb, ub, _a, _b, logmass, **params):
        Fa = self._dist._cdf_dispatch(_a, *args, **params)
        p_adjusted = Fa + p * _nm.exp(logmass)
        return self._dist._icdf_dispatch(p_adjusted, *args, **params)

    def _iccdf_dispatch(self, p, *args, lb, ub, _a, _b, logmass, **params):
        cFb = self._dist._ccdf_dispatch(_b, *args, **params)
        p_adjusted = cFb + p * _nm.exp(logmass)
        return self._dist._iccdf_dispatch(p_adjusted, *args, **params)

    def __repr__(self):
        with _nm.printoptions(threshold=10):
            return f"truncate({self._dist!r}, lb={self.lb!r}, ub={self.ub!r})"

    def __str__(self):
        with _nm.printoptions(threshold=10):
            return f"truncate({self._dist!s}, lb={self.lb!s}, ub={self.ub!s})"


def truncate(X, lb=-_nm.inf, ub=_nm.inf):
    """``X`` on condition that it lies between ``lb`` and ``ub``."""

    return TruncatedDistribution(X, lb=lb, ub=ub)


class ShiftedScaledDistribution(TransformedDistribution):
    """``loc + scale * X``."""

    _loc_domain = _RealInterval(endpoints=(-inf, inf), inclusive=(True, True))
    _loc_param = _RealParameter("loc", symbol=r"\mu", domain=_loc_domain, typical=(1, 2))
    _scale_domain = _RealInterval(endpoints=(-inf, inf), inclusive=(True, True))
    _scale_param = _RealParameter("scale", symbol=r"\sigma", domain=_scale_domain, typical=(0.1, 10))
    _parameterizations = [
        _Parameterization(_loc_param, _scale_param),
        _Parameterization(_loc_param),
        _Parameterization(_scale_param),
    ]

    def _process_parameters(self, loc=None, scale=None, **params):
        loc = loc if loc is not None else _nm.zeros_like(scale)[()]
        scale = scale if scale is not None else _nm.ones_like(loc)[()]
        sign = scale > 0
        parameters = self._dist._process_parameters(**params)
        parameters.update({"loc": loc, "scale": scale, "sign": sign})
        return parameters

    def _transform(self, x, loc, scale, **kwargs):
        return (x - loc) / scale

    def _itransform(self, x, loc, scale, **kwargs):
        return x * scale + loc

    def _support(self, loc, scale, sign, **params):
        a, b = self._dist._support(**params)
        a, b = self._itransform(a, loc, scale), self._itransform(b, loc, scale)
        return _nm.where(sign, a, b)[()], _nm.where(sign, b, a)[()]

    def __repr__(self):
        with _nm.printoptions(threshold=10):
            result = f"{self.scale!r}*{self._dist!r}"
            if not self.loc.ndim and self.loc < 0:
                result += f" - {-self.loc!r}"
            elif _nm.any(self.loc != 0) or not _nm.can_cast(self.loc.dtype, self.scale.dtype):
                result += f" + {self.loc!r}"
        return result

    def __str__(self):
        with _nm.printoptions(threshold=10):
            result = f"{self.scale!s}*{self._dist!s}"
            if not self.loc.ndim and self.loc < 0:
                result += f" - {-self.loc!s}"
            elif _nm.any(self.loc != 0) or not _nm.can_cast(self.loc.dtype, self.scale.dtype):
                result += f" + {self.loc!s}"
        return result

    def _entropy_dispatch(self, *args, loc, scale, sign, **params):
        return self._dist._entropy_dispatch(*args, **params) + _nm.log(_nm.abs(scale))

    def _logentropy_dispatch(self, *args, loc, scale, sign, **params):
        lH0 = self._dist._logentropy_dispatch(*args, **params)
        lls = _nm.log(_nm.log(_nm.abs(scale)) + 0j)
        return special.logsumexp(_nm.broadcast_arrays(lH0, lls), axis=0)

    def _median_dispatch(self, *, method, loc, scale, sign, **params):
        raw = self._dist._median_dispatch(method=method, **params)
        return self._itransform(raw, loc, scale)

    def _mode_dispatch(self, *, method, loc, scale, sign, **params):
        raw = self._dist._mode_dispatch(method=method, **params)
        return self._itransform(raw, loc, scale)

    def _logpdf_dispatch(self, x, *args, loc, scale, sign, **params):
        x = self._transform(x, loc, scale)
        logpdf = self._dist._logpdf_dispatch(x, *args, **params)
        return logpdf - _nm.log(_nm.abs(scale))

    def _pdf_dispatch(self, x, *args, loc, scale, sign, **params):
        x = self._transform(x, loc, scale)
        pdf = self._dist._pdf_dispatch(x, *args, **params)
        return pdf / _nm.abs(scale)

    def _logpmf_dispatch(self, x, *args, loc, scale, sign, **params):
        x = self._transform(x, loc, scale)
        logpmf = self._dist._logpmf_dispatch(x, *args, **params)
        return logpmf - _nm.log(_nm.abs(scale))

    def _pmf_dispatch(self, x, *args, loc, scale, sign, **params):
        x = self._transform(x, loc, scale)
        pmf = self._dist._pmf_dispatch(x, *args, **params)
        return pmf / _nm.abs(scale)

    def _logpxf_dispatch(self, x, *args, loc, scale, sign, **params):
        x = self._transform(x, loc, scale)
        logpxf = self._dist._logpxf_dispatch(x, *args, **params)
        return logpxf - _nm.log(_nm.abs(scale))

    def _pxf_dispatch(self, x, *args, loc, scale, sign, **params):
        x = self._transform(x, loc, scale)
        pxf = self._dist._pxf_dispatch(x, *args, **params)
        return pxf / _nm.abs(scale)

    @_shift_scale_distribution_function
    def _logcdf_dispatch(self, x, *, method=None, **params):
        pass

    @_shift_scale_distribution_function
    def _cdf_dispatch(self, x, *, method=None, **params):
        pass

    @_shift_scale_distribution_function
    def _logccdf_dispatch(self, x, *, method=None, **params):
        pass

    @_shift_scale_distribution_function
    def _ccdf_dispatch(self, x, *, method=None, **params):
        pass

    @_shift_scale_distribution_function_2arg
    def _logcdf2_dispatch(self, x, y, *, method=None, **params):
        pass

    @_shift_scale_distribution_function_2arg
    def _cdf2_dispatch(self, x, y, *, method=None, **params):
        pass

    @_shift_scale_distribution_function_2arg
    def _logccdf2_dispatch(self, x, y, *, method=None, **params):
        pass

    @_shift_scale_distribution_function_2arg
    def _ccdf2_dispatch(self, x, y, *, method=None, **params):
        pass

    @_shift_scale_inverse_function
    def _ilogcdf_dispatch(self, x, *, method=None, **params):
        pass

    @_shift_scale_inverse_function
    def _icdf_dispatch(self, x, *, method=None, **params):
        pass

    @_shift_scale_inverse_function
    def _ilogccdf_dispatch(self, x, *, method=None, **params):
        pass

    @_shift_scale_inverse_function
    def _iccdf_dispatch(self, x, *, method=None, **params):
        pass

    def _moment_standardized_dispatch(self, order, *, loc, scale, sign, methods, **params):
        res = self._dist._moment_standardized_dispatch(order, methods=methods, **params)
        return None if res is None else res * _nm.sign(scale) ** order

    def _moment_central_dispatch(self, order, *, loc, scale, sign, methods, **params):
        res = self._dist._moment_central_dispatch(order, methods=methods, **params)
        return None if res is None else res * scale**order

    def _moment_raw_dispatch(self, order, *, loc, scale, sign, methods, **params):
        raw_moments = []
        methods_highest_order = methods
        for i in range(int(order) + 1):
            methods = self._moment_methods if i < order else methods_highest_order
            raw = self._dist._moment_raw_dispatch(i, methods=methods, **params)
            if raw is None:
                return None
            moment_i = raw * scale**i
            raw_moments.append(moment_i)
        return self._moment_transform_center(order, raw_moments, loc, self._zero)

    def _lmoment_dispatch(self, order, *, loc, scale, sign, methods, **params):
        res = self._dist._lmoment_dispatch(order, methods=methods, **params)
        if res is None:  # if a specific method is requested but not available
            return None
        res = res * _nm.abs(scale) * _nm.sign(scale) ** order
        return res + loc if order == 1 else res

    def _sample_dispatch(self, full_shape, *, rng, loc, scale, sign, method, **params):
        rvs = self._dist._sample_dispatch(full_shape, method=method, rng=rng, **params)
        return self._itransform(rvs, loc=loc, scale=scale, sign=sign, **params)

    def __add__(self, loc):
        return ShiftedScaledDistribution(self._dist, loc=self.loc + loc, scale=self.scale)

    def __sub__(self, loc):
        return ShiftedScaledDistribution(self._dist, loc=self.loc - loc, scale=self.scale)

    def __mul__(self, scale):
        return ShiftedScaledDistribution(self._dist, loc=self.loc * scale, scale=self.scale * scale)

    def __truediv__(self, scale):
        return ShiftedScaledDistribution(self._dist, loc=self.loc / scale, scale=self.scale / scale)


class OrderStatisticDistribution(TransformedDistribution):
    """The ``r``-th smallest of ``n`` independent values of ``X``."""

    _r_domain = _IntegerInterval(endpoints=(1, "n"), inclusive=(True, True))
    _r_param = _RealParameter("r", domain=_r_domain, typical=(1, 2))
    _n_domain = _IntegerInterval(endpoints=(1, _nm.inf), inclusive=(True, True))
    _n_param = _RealParameter("n", domain=_n_domain, typical=(1, 4))
    _r_domain.define_parameters(_n_param)
    _parameterizations = [_Parameterization(_r_param, _n_param)]

    def __init__(self, dist, /, *args, r, n, **kwargs):
        super().__init__(dist, *args, r=r, n=n, **kwargs)

    def _support(self, *args, r, n, **kwargs):
        return self._dist._support(*args, **kwargs)

    def _process_parameters(self, r=None, n=None, **params):
        parameters = self._dist._process_parameters(**params)
        parameters.update({"r": r, "n": n})
        return parameters

    def _overrides(self, method_name):
        return method_name in {
            "_logpdf_formula",
            "_pdf_formula",
            "_cdf_formula",
            "_ccdf_formula",
            "_icdf_formula",
            "_iccdf_formula",
        }

    def _logpdf_formula(self, x, r, n, **kwargs):
        log_factor = special.betaln(r, n - r + 1)
        log_fX = self._dist._logpdf_dispatch(x, **kwargs)
        log_FX = self._dist._logcdf_dispatch(x.real, **kwargs)
        log_cFX = self._dist._logccdf_dispatch(x.real, **kwargs)
        rm1_log_FX = _nm.where((r - 1 == 0) & _nm.isneginf(log_FX), 0, (r - 1) * log_FX)
        nmr_log_cFX = _nm.where((n - r == 0) & _nm.isneginf(log_cFX), 0, (n - r) * log_cFX)
        return log_fX + rm1_log_FX + nmr_log_cFX - log_factor

    def _pdf_formula(self, x, r, n, **kwargs):
        factor = special.beta(r, n - r + 1)
        fX = self._dist._pdf_dispatch(x, **kwargs)
        FX = self._dist._cdf_dispatch(x, **kwargs)
        cFX = self._dist._ccdf_dispatch(x, **kwargs)
        return fX * FX ** (r - 1) * cFX ** (n - r) / factor

    def _cdf_formula(self, x, r, n, **kwargs):
        x_ = self._dist._cdf_dispatch(x, **kwargs)
        return special.betainc(r, n - r + 1, x_)

    def _ccdf_formula(self, x, r, n, **kwargs):
        x_ = self._dist._cdf_dispatch(x, **kwargs)
        return special.betaincc(r, n - r + 1, x_)

    def _icdf_formula(self, p, r, n, **kwargs):
        p_ = special.betaincinv(r, n - r + 1, p)
        return self._dist._icdf_dispatch(p_, **kwargs)

    def _iccdf_formula(self, p, r, n, **kwargs):
        p_ = special.betainccinv(r, n - r + 1, p)
        return self._dist._icdf_dispatch(p_, **kwargs)

    def __repr__(self):
        with _nm.printoptions(threshold=10):
            return f"order_statistic({self._dist!r}, r={self.r!r}, n={self.n!r})"

    def __str__(self):
        with _nm.printoptions(threshold=10):
            return f"order_statistic({self._dist!s}, r={self.r!s}, n={self.n!s})"


def order_statistic(X, /, *, r, n):
    """The ``r``-th smallest of ``n`` independent values of the random variable ``X``."""

    r, n = _nm.asarray(r), _nm.asarray(n)
    if _nm.any((r != _nm.floor(r)) | (r < 0)) or _nm.any((n != _nm.floor(n)) | (n < 0)):
        message = "`r` and `n` must contain only positive integers."
        raise ValueError(message)
    return OrderStatisticDistribution(X, r=r, n=n)


class Mixture(ABC):
    """A random variable that takes the value of one of ``components``, each chosen with the probability of
    its weight."""

    def _input_validation(self, components, weights):
        if len(components) == 0:
            message = "`components` must contain at least one random variable."
            raise ValueError(message)
        for var in components:
            if not isinstance(var, ContinuousDistribution):
                message = "Each element of `components` must be an instance of `ContinuousDistribution`."
                raise ValueError(message)  # noqa: TRY004
            if var._shape != ():
                message = "All elements of `components` must have scalar shapes."
                raise ValueError(message)
        if weights is None:
            return components, weights
        weights = _nm.asarray(weights)
        if weights.shape != (len(components),):
            message = "`components` and `weights` must have the same length."
            raise ValueError(message)
        if not _nm.issubdtype(weights.dtype, _nm.inexact):
            message = "`weights` must have floating point dtype."
            raise ValueError(message)
        if not _nm.isclose(_nm.sum(weights), 1.0):
            message = "`weights` must sum to 1.0."
            raise ValueError(message)
        if not _nm.all(weights >= 0):
            message = "All `weights` must be non-negative."
            raise ValueError(message)
        return components, weights

    def __init__(self, components, *, weights=None):
        components, weights = self._input_validation(components, weights)
        n = len(components)
        dtype = _nm.result_type(*(var._dtype for var in components))
        self._shape = _nm.broadcast_shapes(*(var._shape for var in components))
        self._dtype, self._components = dtype, components
        self._weights = _nm.full(n, 1 / n, dtype=dtype) if weights is None else weights
        self.validation_policy = None

    @property
    def components(self):
        return list(self._components)

    @property
    def weights(self):
        return self._weights.copy()

    def _full(self, val, *args):
        args = [_nm.asarray(arg) for arg in args]
        dtype = _nm.result_type(self._dtype, *(arg.dtype for arg in args))
        shape = _nm.broadcast_shapes(self._shape, *(arg.shape for arg in args))
        return _nm.full(shape, val, dtype=dtype)

    def _sum(self, fun, *args):
        out = self._full(0, *args)
        for var, weight in zip(self._components, self._weights):
            out += getattr(var, fun)(*args) * weight
        return out[()]

    def _logsum(self, fun, *args):
        out = self._full(-_nm.inf, *args)
        for var, log_weight in zip(self._components, _nm.log(self._weights)):
            _nm.logaddexp(out, getattr(var, fun)(*args) + log_weight, out=out)
        return out[()]

    def support(self):
        """The ends of the support."""

        a = self._full(_nm.inf)
        b = self._full(-_nm.inf)
        for var in self._components:
            a = _nm.minimum(a, var.support()[0])
            b = _nm.maximum(b, var.support()[1])
        return a, b

    def _raise_if_method(self, method):
        if method is not None:
            raise NotImplementedError("`method` not implemented for this distribution.")

    def logentropy(self, *, method=None):
        """The logarithm of the differential entropy, a complex number where the entropy is negative."""

        self._raise_if_method(method)

        def log_integrand(x):
            return self.logpdf(x.real) + _nm.log(self.logpdf(x.real) + 0j)

        res = _tanhsinh(log_integrand, *self.support(), log=True).integral
        return _log_real_standardize(res + _nm.pi * 1j)

    def entropy(self, *, method=None):
        """The entropy: the mean of ``-log(pdf(X))``, or of ``-log(pmf(X))``."""

        self._raise_if_method(method)
        return _tanhsinh(lambda x: -self.pdf(x) * self.logpdf(x), *self.support()).integral

    def mode(self, *, method=None):
        """The point where the density or the probability is greatest."""

        self._raise_if_method(method)
        a, b = self.support()

        def f(x):
            return -self.pdf(x)

        res = elementwise.bracket_minimum(f, 1.0, xmin=a, xmax=b)
        res = elementwise.find_minimum(f, res.bracket)
        return res.x

    def median(self, *, method=None):
        """The median."""

        self._raise_if_method(method)
        return self.icdf(0.5)

    def mean(self, *, method=None):
        """The mean."""

        self._raise_if_method(method)
        return self._sum("mean")

    def variance(self, *, method=None):
        """The variance."""

        self._raise_if_method(method)
        return self._moment_central(2)

    def standard_deviation(self, *, method=None):
        """The square root of the variance."""

        self._raise_if_method(method)
        return self.variance() ** 0.5

    def skewness(self, *, method=None):
        """The standardized third central moment."""

        self._raise_if_method(method)
        return self._moment_standardized(3)

    def kurtosis(self, *, method=None):
        """The standardized fourth central moment; with ``convention='excess'``, less 3."""

        self._raise_if_method(method)
        return self._moment_standardized(4)

    def moment(self, order=1, kind="raw", *, method=None):
        """The moment of an order: ``kind`` is ``'raw'``, ``'central'`` or ``'standardized'``."""

        self._raise_if_method(method)
        kinds = {"raw": self._moment_raw, "central": self._moment_central, "standardized": self._moment_standardized}
        order = ContinuousDistribution._validate_order(self, order)
        kind = ContinuousDistribution._validate_kind(self, kind, kinds)
        moment_kind = kinds[kind]
        return moment_kind(order)

    def _moment_raw(self, order):
        out = self._full(0)
        for var, weight in zip(self._components, self._weights):
            out += var.moment(order, kind="raw") * weight
        return out[()]

    def _moment_central(self, order):
        order = int(order)
        out = self._full(0)
        for var, weight in zip(self._components, self._weights):
            moment_as = [var.moment(order, kind="central") for order in range(order + 1)]
            a, b = var.mean(), self.mean()
            moment = var._moment_transform_center(order, moment_as, a, b)
            out += moment * weight
        return out[()]

    def lmoment(self, order=1, *, standardize=True, method=None):
        """The L-moment of an order, or with ``standardize`` its ratio to the second one."""

        message = "L-moments are not currently available for mixture distributions."
        raise NotImplementedError(message)

    def _moment_standardized(self, order):
        return self._moment_central(order) / self.standard_deviation() ** order

    def pdf(self, x, /, *, method=None):
        """The density at ``x``."""

        self._raise_if_method(method)
        return self._sum("pdf", x)

    def logpdf(self, x, /, *, method=None):
        """The logarithm of the density at ``x``."""

        self._raise_if_method(method)
        return self._logsum("logpdf", x)

    def pmf(self, x, /, *, method=None):
        """The probability of ``x``."""

        self._raise_if_method(method)
        return self._sum("pmf", x)

    def logpmf(self, x, /, *, method=None):
        """The logarithm of the probability of ``x``."""

        self._raise_if_method(method)
        return self._logsum("logpmf", x)

    def cdf(self, x, y=None, /, *, method=None):
        """The probability of a value at most ``x``, or between ``x`` and ``y``."""

        self._raise_if_method(method)
        args = (x,) if y is None else (x, y)
        return self._sum("cdf", *args)

    def logcdf(self, x, y=None, /, *, method=None):
        """The logarithm of the probability of a value at most ``x``, or between ``x`` and ``y``."""

        self._raise_if_method(method)
        args = (x,) if y is None else (x, y)
        return self._logsum("logcdf", *args)

    def ccdf(self, x, y=None, /, *, method=None):
        """The probability of a value above ``x``, or outside of ``x`` to ``y``."""

        self._raise_if_method(method)
        args = (x,) if y is None else (x, y)
        return self._sum("ccdf", *args)

    def logccdf(self, x, y=None, /, *, method=None):
        """The logarithm of ``ccdf``."""

        self._raise_if_method(method)
        args = (x,) if y is None else (x, y)
        return self._logsum("logccdf", *args)

    def _invert(self, fun, p):
        xmin, xmax = self.support()
        fun = getattr(self, fun)
        f = lambda x, p: fun(x) - p
        xl0, xr0 = _guess_bracket(xmin, xmax)
        res = elementwise.bracket_root(f, xl0=xl0, xr0=xr0, xmin=xmin, xmax=xmax, args=(p,))
        return elementwise.find_root(f, res.bracket, args=(p,)).x

    def icdf(self, p, /, *, method=None):
        """The ``x`` with ``cdf(x) == p``."""

        self._raise_if_method(method)
        return self._invert("cdf", p)

    def iccdf(self, p, /, *, method=None):
        """The ``x`` with ``ccdf(x) == p``."""

        self._raise_if_method(method)
        return self._invert("ccdf", p)

    def ilogcdf(self, p, /, *, method=None):
        """The ``x`` with ``logcdf(x) == logp``."""

        self._raise_if_method(method)
        return self._invert("logcdf", p)

    def ilogccdf(self, p, /, *, method=None):
        """The ``x`` with ``logccdf(x) == logp``."""

        self._raise_if_method(method)
        return self._invert("logccdf", p)

    def sample(self, shape=(), *, rng=None, method=None):
        """Random values of the given shape, followed by that of the parameters. ``rng`` may be an engine of
        ``stats.qmc``."""

        self._raise_if_method(method)
        rng = default_rng(rng)
        size = _nm.prod(_nm.atleast_1d(shape))
        ns = rng.multinomial(size, self._weights)
        x = [var.sample(shape=n, rng=rng) for n, var in zip(ns, self._components)]
        x = _nm.reshape(rng.permuted(_nm.concatenate(x)), shape)
        return x[()]

    def __repr__(self):
        result = "Mixture(\n"
        result += "    [\n"
        with _nm.printoptions(threshold=10):
            for component in self.components:
                result += f"        {component!r},\n"
            result += "    ],\n"
            result += f"    weights={self.weights!r},\n"
        result += ")"
        return result

    def __str__(self):
        result = "Mixture(\n"
        result += "    [\n"
        with _nm.printoptions(threshold=10):
            for component in self.components:
                result += f"        {component!s},\n"
            result += "    ],\n"
            result += f"    weights={self.weights!s},\n"
        result += ")"
        return result


class MonotonicTransformedDistribution(TransformedDistribution):
    """A strictly monotonic function of a continuous random variable."""

    def __init__(
        self, X, /, *args, g, h, dh, logdh=None, increasing=True, repr_pattern=None, str_pattern=None, **kwargs
    ):
        super().__init__(X, *args, **kwargs)
        self._g = g
        self._h = h
        self._dh = dh
        self._logdh = logdh if logdh is not None else lambda u: _nm.log(dh(u))
        if increasing:
            self._xdf = self._dist._cdf_dispatch
            self._cxdf = self._dist._ccdf_dispatch
            self._ixdf = self._dist._icdf_dispatch
            self._icxdf = self._dist._iccdf_dispatch
            self._logxdf = self._dist._logcdf_dispatch
            self._logcxdf = self._dist._logccdf_dispatch
            self._ilogxdf = self._dist._ilogcdf_dispatch
            self._ilogcxdf = self._dist._ilogccdf_dispatch
        else:
            self._xdf = self._dist._ccdf_dispatch
            self._cxdf = self._dist._cdf_dispatch
            self._ixdf = self._dist._iccdf_dispatch
            self._icxdf = self._dist._icdf_dispatch
            self._logxdf = self._dist._logccdf_dispatch
            self._logcxdf = self._dist._logcdf_dispatch
            self._ilogxdf = self._dist._ilogccdf_dispatch
            self._ilogcxdf = self._dist._ilogcdf_dispatch
        self._increasing = increasing
        self._repr_pattern = repr_pattern or f"{g.__name__}(***)"
        self._str_pattern = str_pattern or self._repr_pattern

    def __repr__(self):
        with _nm.printoptions(threshold=10):
            return self._repr_pattern.replace("***", repr(self._dist))

    def __str__(self):
        with _nm.printoptions(threshold=10):
            return self._str_pattern.replace("***", str(self._dist))

    def _overrides(self, method_name):
        return False

    def _support(self, **params):
        a, b = self._dist._support(**params)
        b = _nm.where(b == 0, _nm.asarray("-0", dtype=b.dtype), b)
        with _nm.errstate(divide="ignore"):
            if self._increasing:
                return self._g(a), self._g(b)
            else:
                return self._g(b), self._g(a)

    def _logpdf_dispatch(self, x, *args, **params):
        return self._dist._logpdf_dispatch(self._h(x), *args, **params) + self._logdh(x)

    def _pdf_dispatch(self, x, *args, **params):
        return self._dist._pdf_dispatch(self._h(x), *args, **params) * self._dh(x)

    def _logcdf_dispatch(self, x, *args, **params):
        return self._logxdf(self._h(x), *args, **params)

    def _cdf_dispatch(self, x, *args, **params):
        return self._xdf(self._h(x), *args, **params)

    def _logccdf_dispatch(self, x, *args, **params):
        return self._logcxdf(self._h(x), *args, **params)

    def _ccdf_dispatch(self, x, *args, **params):
        return self._cxdf(self._h(x), *args, **params)

    def _ilogcdf_dispatch(self, p, *args, **params):
        return self._g(self._ilogxdf(p, *args, **params))

    def _icdf_dispatch(self, p, *args, **params):
        return self._g(self._ixdf(p, *args, **params))

    def _ilogccdf_dispatch(self, p, *args, **params):
        return self._g(self._ilogcxdf(p, *args, **params))

    def _iccdf_dispatch(self, p, *args, **params):
        return self._g(self._icxdf(p, *args, **params))

    def _sample_dispatch(self, full_shape, *, method, rng, **params):
        rvs = self._dist._sample_dispatch(full_shape, method=method, rng=rng, **params)
        return self._g(rvs)


class FoldedDistribution(TransformedDistribution):
    """The absolute value of a continuous random variable."""

    def __init__(self, X, /, *args, **kwargs):
        super().__init__(X, *args, **kwargs)
        self._variable.domain.inclusive = (True, self._variable.domain.inclusive[1])

    def _overrides(self, method_name):
        return False

    def _support(self, **params):
        a, b = self._dist._support(**params)
        a_, b_ = _nm.abs(a), _nm.abs(b)
        a_, b_ = _nm.minimum(a_, b_), _nm.maximum(a_, b_)
        i = (a < 0) & (b > 0)
        a_ = _nm.asarray(a_)
        a_[i] = 0
        return a_[()], b_[()]

    def _logpdf_dispatch(self, x, *args, method=None, **params):
        x = _nm.abs(x)
        right = self._dist._logpdf_dispatch(x, *args, method=method, **params)
        left = self._dist._logpdf_dispatch(-x, *args, method=method, **params)
        left = _nm.asarray(left)
        right = _nm.asarray(right)
        a, b = self._dist._support(**params)
        left[-x < a] = -_nm.inf
        right[x > b] = -_nm.inf
        logpdfs = _nm.stack([left, right])
        return special.logsumexp(logpdfs, axis=0)

    def _pdf_dispatch(self, x, *args, method=None, **params):
        x = _nm.abs(x)
        right = self._dist._pdf_dispatch(x, *args, method=method, **params)
        left = self._dist._pdf_dispatch(-x, *args, method=method, **params)
        left = _nm.asarray(left)
        right = _nm.asarray(right)
        a, b = self._dist._support(**params)
        left[-x < a] = 0
        right[x > b] = 0
        return left + right

    def _logcdf_dispatch(self, x, *args, method=None, **params):
        x = _nm.abs(x)
        a, b = self._dist._support(**params)
        xl = _nm.maximum(-x, a)
        xr = _nm.minimum(x, b)
        return self._dist._logcdf2_dispatch(xl, xr, *args, method=method, **params).real

    def _cdf_dispatch(self, x, *args, method=None, **params):
        x = _nm.abs(x)
        a, b = self._dist._support(**params)
        xl = _nm.maximum(-x, a)
        xr = _nm.minimum(x, b)
        return self._dist._cdf2_dispatch(xl, xr, *args, **params)

    def _logccdf_dispatch(self, x, *args, method=None, **params):
        x = _nm.abs(x)
        a, b = self._dist._support(**params)
        xl = _nm.maximum(-x, a)
        xr = _nm.minimum(x, b)
        return self._dist._logccdf2_dispatch(xl, xr, *args, method=method, **params).real

    def _ccdf_dispatch(self, x, *args, method=None, **params):
        x = _nm.abs(x)
        a, b = self._dist._support(**params)
        xl = _nm.maximum(-x, a)
        xr = _nm.minimum(x, b)
        return self._dist._ccdf2_dispatch(xl, xr, *args, method=method, **params)

    def _sample_dispatch(self, full_shape, *, method, rng, **params):
        rvs = self._dist._sample_dispatch(full_shape, method=method, rng=rng, **params)
        return _nm.abs(rvs)

    def __repr__(self):
        with _nm.printoptions(threshold=10):
            return f"abs({self._dist!r})"

    def __str__(self):
        with _nm.printoptions(threshold=10):
            return f"abs({self._dist!s})"


def abs(X, /):
    """The absolute value of the random variable ``X``."""

    return FoldedDistribution(X)


def exp(X, /):
    """The exponential of the random variable ``X``."""

    return MonotonicTransformedDistribution(X, g=_nm.exp, h=_nm.log, dh=lambda u: 1 / u, logdh=lambda u: -_nm.log(u))


def log(X, /):
    """The logarithm of the random variable ``X``, which must not be negative."""

    if _nm.any(X.support()[0] < 0):
        message = "The logarithm of a random variable is only implemented when the support is non-negative."
        raise NotImplementedError(message)
    return MonotonicTransformedDistribution(X, g=_nm.log, h=_nm.exp, dh=_nm.exp, logdh=lambda u: u)
