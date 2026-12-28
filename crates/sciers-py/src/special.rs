//! `sciers._sciers._special`: what `sciers/special.py` calls.

use std::cell::Cell;

use numers::{Array, Complex, DType, Error, Item};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyFloat, PyInt, PyTuple};
use sciers::special::{self, BesselZeros, Family, Function, MAX_ARGS};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Out<'py> = PyResult<Bound<'py, PyAny>>;
type Pair<'py> = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>;

fn pair<'py>(py: Python<'py>, r: numers::Result<(Array, Array)>) -> Pair<'py> {
    let (a, b) = r.map_err(|e| to_py(py, e))?;
    Ok((to_python(py, a)?, to_python(py, b)?))
}

/// The function of that name, of every element of arrays that are broadcast together: an array,
/// or a tuple of them if it has several results.
#[pyfunction]
fn call<'py>(py: Python<'py>, name: &str, args: Vec<Arg>) -> Out<'py> {
    let args: Vec<&Array> = args.iter().map(|a| &a.0).collect();
    let r = py.detach(|| {
        let f = match args.iter().any(|a| a.dtype().is_complex()) {
            true => Function::named_complex(name),
            false => Function::named(name),
        };
        match f {
            Some(f) => f.call_all(&args),
            None => Err(Error::Value(format!("there is no function {name}"))),
        }
    });
    let mut out = r.map_err(|e| to_py(py, e))?;
    if out.len() == 1 {
        return to_python(py, out.remove(0));
    }
    let out = out.into_iter().map(|a| to_python(py, a));
    Ok(PyTuple::new(py, out.collect::<PyResult<Vec<_>>>()?)?.into_any())
}

/// A function of `scipy.special` for the arguments that need no care.
#[pyclass(frozen)]
struct Quick {
    real: Function,
    complex: Option<Function>,
    /// How many of the first arguments are real.
    order: usize,
}

/// The types `numers.Array` and `numers.float64`, and 1 as `numers.float32` and `numers.float64`.
fn numers(py: Python<'_>) -> PyResult<&[Py<PyAny>; 4]> {
    static NUMERS: PyOnceLock<[Py<PyAny>; 4]> = PyOnceLock::new();
    NUMERS.get_or_try_init(py, || {
        let numers = py.import("numers")?;
        let (array, double) = (numers.getattr("Array")?, numers.getattr("float64")?);
        let ones = (
            numers.getattr("float32")?.call1((1.0,))?,
            double.call1((1.0,))?,
        );
        Ok([array, double, ones.0, ones.1].map(Bound::unbind))
    })
}

/// Whether an object is a `numers.Array`, and no subclass.
pub fn is_array(a: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(a.get_type().is(&numers(a.py())?[0]))
}

/// The number that a `numers.float64` (which the second value tells), a float or a small int is.
pub fn number(a: &Bound<'_, PyAny>) -> PyResult<Option<(f64, bool)>> {
    let double = a.get_type().is(&numers(a.py())?[1]);
    let plain = a.is_exact_instance_of::<PyFloat>()
        || a.is_exact_instance_of::<PyInt>() && a.extract::<i32>().is_ok();
    (double || plain)
        .then(|| Ok((a.extract::<f64>()?, double)))
        .transpose()
}

/// `x` as a `numers.float64`. A product with 1 is made in half the time that the type takes.
pub fn double<'py>(py: Python<'py>, x: f64) -> Out<'py> {
    numers(py)?[3].bind(py).mul(x)
}

/// An array, or the scalar that is in one without axes.
fn give(py: Python<'_>, a: Array) -> Out<'_> {
    match (a.ndim(), a.as_slice::<f64>(), a.as_slice::<f32>()) {
        (0, Some(x), _) => double(py, x[0]),
        (0, _, Some(x)) => numers(py)?[2].bind(py).mul(x[0]),
        (0, ..) => to_python(py, a)?.get_item(PyTuple::empty(py)),
        _ => to_python(py, a),
    }
}

#[pymethods]
impl Quick {
    /// The function of this name. `complex` says that it takes complex numbers.
    #[new]
    fn new(name: &str, complex: bool, order: usize) -> PyResult<Self> {
        let missing = || PyValueError::new_err(format!("there is no function {name}"));
        let complex = complex.then(|| Function::named_complex(name)).flatten();
        Ok(Quick {
            real: Function::named(name).ok_or_else(missing)?,
            complex,
            order,
        })
    }

    /// The results for plain arrays, floats and small integers, else `None`: masked arrays and other
    /// subclasses, lists, scalars of numers other than `float64`, and what is an error.
    fn call<'py>(&self, args: &Bound<'py, PyTuple>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = args.py();
        if args.len() != self.real.arity() || args.is_empty() {
            return Ok(None);
        }
        // The numbers among the arguments. Those of Python do not count for the precision.
        let mut numbers = [None; MAX_ARGS];
        let mut double = false;
        for (to, a) in numbers.iter_mut().zip(args.iter_borrowed()) {
            if let Some((x, is_double)) = number(&a)? {
                double |= is_double;
                *to = Some(x);
            }
        }
        if numbers[..args.len()].iter().all(|x| x.is_some()) {
            let x = numbers.map(|x| x.unwrap_or(0.0));
            if let Some(y) = self.real.number(&x[..args.len()]) {
                return self::double(py, y).map(Some);
            }
        }
        let (mut single, mut complex) = (false, false);
        let mut arrays = Vec::with_capacity(args.len());
        for (i, a) in args.iter_borrowed().enumerate() {
            let a = match numbers[i] {
                Some(x) => Array::from_vec(vec![x], &[]).map_err(|e| to_py(py, e))?,
                None if is_array(&a)? => a.extract::<Arg>()?.0,
                None => return Ok(None),
            };
            match a.dtype() {
                _ if numbers[i].is_some() => {}
                DType::F16 | DType::F32 => single = true,
                DType::F64 | DType::I64 | DType::I32 => double = true,
                DType::C64 if i >= self.order => (complex, single) = (true, true),
                DType::C128 if i >= self.order => (complex, double) = (true, true),
                _ => return Ok(None),
            }
            arrays.push(a);
        }
        if single && !double {
            for (a, x) in arrays.iter_mut().zip(numbers) {
                let Some(x) = x else { continue };
                if x.is_finite() && (x as f32).is_infinite() {
                    return Ok(None);
                }
                *a = Array::from_vec(vec![x as f32], &[]).map_err(|e| to_py(py, e))?;
            }
        }
        let f = match (complex, &self.complex) {
            (false, _) => &self.real,
            (true, Some(f)) => f,
            (true, None) => return Ok(None),
        };
        let mut args = [&arrays[0]; MAX_ARGS];
        for (to, a) in args.iter_mut().zip(&arrays) {
            *to = a;
        }
        let args = &args[..arrays.len()];
        // Letting other threads run costs as much as a few elements do.
        let r = match arrays.iter().all(|a| a.len() < 100) {
            true => f.call_all(args),
            false => py.detach(|| f.call_all(args)),
        };
        // The other way words the errors.
        let Ok(mut out) = r else { return Ok(None) };
        Ok(Some(match out.len() {
            1 => give(py, out.remove(0))?,
            _ => {
                let out = out
                    .into_iter()
                    .map(|a| give(py, a))
                    .collect::<PyResult<Vec<_>>>()?;
                PyTuple::new(py, out)?.into_any()
            }
        }))
    }
}

thread_local! {
    /// Whether errors of special functions show in this thread, which only Python looks for.
    static REPORTS: Cell<bool> = const { Cell::new(false) };
}

/// Tells whether errors show in this thread.
#[pyfunction]
fn report(on: bool) {
    REPORTS.set(on);
}

/// A function of every element: at once for what [`Quick`] takes, by the function `slow` of Python for
/// all else. It has the attributes that Python gives it, such as `__doc__`.
#[pyclass(frozen, dict, weakref, module = "sciers.special")]
struct Elementwise {
    name: String,
    quick: Quick,
    slow: Py<PyAny>,
}

#[pymethods]
impl Elementwise {
    #[new]
    fn new(name: &str, complex: bool, order: usize, slow: Py<PyAny>) -> PyResult<Self> {
        Ok(Elementwise {
            name: name.to_owned(),
            quick: Quick::new(name, complex, order)?,
            slow,
        })
    }

    #[pyo3(signature = (*args, **kwargs))]
    fn __call__<'py>(
        &self,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> Out<'py> {
        if kwargs.is_none()
            && !REPORTS.get()
            && let Some(y) = self.quick.call(args)?
        {
            return Ok(y);
        }
        self.slow.bind(args.py()).call(args, kwargs)
    }

    fn __repr__(&self) -> String {
        format!("<elementwise function '{}'>", self.name)
    }

    /// Pickled by name, as functions are.
    fn __reduce__(&self) -> &str {
        &self.name
    }
}

/// The kinds of errors that SciPy reports for these values, as names and words.
#[pyfunction]
fn errors(
    py: Python<'_>,
    name: &str,
    args: Vec<Arg>,
    result: Arg,
) -> PyResult<Vec<(&'static str, &'static str)>> {
    let args: Vec<&Array> = args.iter().map(|a| &a.0).collect();
    let r = py.detach(|| special::errors(name, &args, &result.0));
    let found = r.map_err(|e| to_py(py, e))?;
    Ok(found.into_iter().map(|e| (e.name(), e.message())).collect())
}

/// The numbers of Bernoulli, or of Euler.
#[pyfunction]
fn numbers(py: Python<'_>, n: usize, euler: bool) -> Out<'_> {
    let f = if euler {
        special::euler
    } else {
        special::bernoulli
    };
    let values = py.detach(|| f(n));
    let len = values.len();
    to_python(
        py,
        Array::from_vec(values, &[len]).map_err(|e| to_py(py, e))?,
    )
}

#[pyfunction]
fn lambertw(py: Python<'_>, z: Arg, k: Arg) -> Out<'_> {
    let r = py.detach(|| special::lambertw(&z.0, &k.0));
    to_python(py, r.map_err(|e| to_py(py, e))?)
}

#[pyfunction]
fn logsumexp(py: Python<'_>, a: Arg, axes: Option<Vec<isize>>, b: Option<Arg>) -> Pair<'_> {
    let r = py.detach(|| special::logsumexp(&a.0, axes.as_deref(), b.as_ref().map(|b| &b.0)));
    pair(py, r)
}

#[pyfunction]
fn softmax(py: Python<'_>, x: Arg, axes: Option<Vec<isize>>, log: bool) -> Out<'_> {
    let f = if log {
        special::log_softmax
    } else {
        special::softmax
    };
    let r = py.detach(|| f(&x.0, axes.as_deref()));
    to_python(py, r.map_err(|e| to_py(py, e))?)
}

/// The points and weights of Gauss's quadrature on a family, and the integral of its weight.
#[pyfunction]
fn gauss_points<'py>(
    py: Python<'py>,
    family: &str,
    n: usize,
    a: f64,
    b: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, f64)> {
    let family = match family {
        "legendre" => Family::Legendre,
        "chebyt" => Family::ChebyshevT,
        "chebyu" => Family::ChebyshevU,
        "jacobi" => Family::Jacobi(a, b),
        "laguerre" => Family::Laguerre(a),
        "hermite" => Family::Hermite,
        _ => Family::HermiteNorm,
    };
    let r = py.detach(|| special::gauss_points(family, n));
    let (x, w, total) = r.map_err(|e| to_py(py, e))?;
    Ok((to_python(py, x)?, to_python(py, w)?, total))
}

/// The functions of Legendre of the second kind, and their derivatives.
#[pyfunction]
fn lqmn(py: Python<'_>, m: usize, n: usize, z: Arg) -> Pair<'_> {
    let r = py.detach(|| special::lqmn(m, n, &z.0));
    pair(py, r)
}

/// `D_0(z)` to `D_{+-n}(z)` and their derivatives.
#[pyfunction]
fn pbdn(py: Python<'_>, n: i64, re: f64, im: f64) -> Pair<'_> {
    let r = py.detach(|| special::pbdn_arrays(n, re, im));
    pair(py, r)
}

/// The Fourier coefficients of a Mathieu function.
#[pyfunction]
fn mathieu_coef(py: Python<'_>, even: bool, m: usize, q: f64, count: usize) -> Out<'_> {
    let mut c = py.detach(|| special::mathieu_coef(even, m, q));
    let past = if c.is_empty() { f64::NAN } else { 0.0 };
    c.resize(count, past);
    array(py, c)
}

/// The characteristic values of spheroidal functions of the degrees `m` to `n`.
#[pyfunction]
fn spheroidal_cv_seq(py: Python<'_>, prolate: bool, m: f64, n: f64, c: f64) -> Out<'_> {
    let mut v = py.detach(|| special::spheroidal_cv_seq(prolate, m, n, c));
    v.resize((n - m) as usize + 1, f64::NAN);
    array(py, v)
}

fn array<T: Item>(py: Python<'_>, values: Vec<T>) -> Out<'_> {
    let len = values.len();
    let array = Array::from_vec(values, &[len]).map_err(|e| to_py(py, e))?;
    to_python(py, array)
}

/// The first `n` positive zeros of `J_v`, `Y_v` or a derivative, or of a Kelvin function.
#[pyfunction]
fn real_zeros<'py>(py: Python<'py>, kind: &str, v: f64, n: usize) -> Out<'py> {
    let of_order = |which| py.detach(|| special::bessel_zeros(which, v, n));
    let kelvin = |f| py.detach(|| special::kelvin_zeros(f, n));
    let values = match kind {
        "j" => of_order(BesselZeros::J),
        "jp" => of_order(BesselZeros::Jp),
        "y" => of_order(BesselZeros::Y),
        "yp" => of_order(BesselZeros::Yp),
        "ber" => kelvin(special::ber),
        "bei" => kelvin(special::bei),
        "ker" => kelvin(special::ker),
        "kei" => kelvin(special::kei),
        "berp" => kelvin(special::berp),
        "beip" => kelvin(special::beip),
        "kerp" => kelvin(special::kerp),
        _ => kelvin(special::keip),
    };
    array(py, values)
}

/// The first `n` complex zeros of `Y_0`, `Y_1`, `Y_1'`, `erf`, or a Fresnel integral.
#[pyfunction]
fn complex_zeros<'py>(py: Python<'py>, kind: &str, n: usize) -> Out<'py> {
    let values = py.detach(|| match kind {
        "y0" => special::complex_y_zeros(0, n),
        "y1" => special::complex_y_zeros(1, n),
        "y1p" => special::complex_y_zeros(2, n),
        "erf" => special::erf_zeros(n),
        "fresnels" => special::fresnel_zeros(false, n),
        _ => special::fresnel_zeros(true, n),
    });
    let values = values.into_iter().map(|z| Complex { re: z.re, im: z.im });
    array(py, values.collect())
}

/// The zeros of `Ai`, `Ai'`, `Bi` or `Bi'`, and the derivative or function there.
#[pyfunction]
fn airy_zeros(py: Python<'_>, kind: usize, n: usize) -> Pair<'_> {
    let (zeros, values) = py.detach(|| special::airy_zeros(kind, n));
    Ok((array(py, zeros)?, array(py, values)?))
}

/// The first zeros of all `J_n` and `J_n'`: the zeros, orders, numbers and kinds.
#[pyfunction]
fn jnjnp_zeros(py: Python<'_>, count: usize) -> PyResult<Bound<'_, PyTuple>> {
    let found = py.detach(|| special::jnjnp_zeros(count));
    let zeros = array(py, found.iter().map(|f| f.0).collect())?;
    let orders = array(py, found.iter().map(|f| f.1 as i32).collect())?;
    let numbers = array(py, found.iter().map(|f| f.2 as i32).collect())?;
    let kinds = array(py, found.iter().map(|f| f.3 as i32).collect())?;
    PyTuple::new(py, [zeros, orders, numbers, kinds])
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_special")?;
    m.add_class::<Quick>()?;
    m.add_class::<Elementwise>()?;
    m.add_function(wrap_pyfunction!(report, &m)?)?;
    m.add_function(wrap_pyfunction!(call, &m)?)?;
    m.add_function(wrap_pyfunction!(real_zeros, &m)?)?;
    m.add_function(wrap_pyfunction!(complex_zeros, &m)?)?;
    m.add_function(wrap_pyfunction!(airy_zeros, &m)?)?;
    m.add_function(wrap_pyfunction!(jnjnp_zeros, &m)?)?;
    m.add_function(wrap_pyfunction!(lambertw, &m)?)?;
    m.add_function(wrap_pyfunction!(errors, &m)?)?;
    m.add_function(wrap_pyfunction!(numbers, &m)?)?;
    m.add_function(wrap_pyfunction!(logsumexp, &m)?)?;
    m.add_function(wrap_pyfunction!(softmax, &m)?)?;
    m.add_function(wrap_pyfunction!(gauss_points, &m)?)?;
    m.add_function(wrap_pyfunction!(lqmn, &m)?)?;
    m.add_function(wrap_pyfunction!(pbdn, &m)?)?;
    m.add_function(wrap_pyfunction!(spheroidal_cv_seq, &m)?)?;
    m.add_function(wrap_pyfunction!(mathieu_coef, &m)?)?;
    Ok(m)
}
